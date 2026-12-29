use nalgebra::{Matrix3, SMatrix, SVector};
use rayon::prelude::*;

use crate::{
    Control, Result, RgbImage,
    alignment::{AlignmentResult, Plane, Registration, gaussian, matrix_array, project},
    raw::RawFrame,
};

use super::{
    Grid,
    fusion::{Motion, Pose, median, motion_weight},
    model::{Model, blur_rgb},
};

pub(super) fn refine(
    image: &RgbImage,
    model: &Model,
    frames: &[RawFrame],
    poses: &mut [Pose],
    alignment: &mut AlignmentResult,
    motion: Option<&Motion>,
    mode: Registration,
    control: &Control,
) -> Result<Matrix3<f64>> {
    let blurred = blur_rgb(image.pixels.as_flattened(), model.grid, &model.kernel, false);
    let planes = std::array::from_fn(|c| Plane {
        width: model.grid.width,
        height: model.grid.height,
        values: blurred.iter().skip(c).step_by(3).copied().collect(),
    });
    let refined = frames.par_iter().zip(poses.par_iter()).enumerate().map(|(i, (frame, pose))| {
        let fitter = Fit {
            frame,
            planes: &planes,
            grid: model.grid,
            frame_index: i,
            motion,
            sigma: model.noise.sigma,
            mode,
        };
        if pose.used { fitter.solve(pose, control) } else { Ok(pose.clone()) }
    }).collect::<Result<Vec<_>>>()?;
    let reference = alignment.reference_index;
    let anchor = &refined[reference];
    for (i, ((pose, fitted), description)) in poses.iter_mut().zip(&refined).zip(&mut alignment.frames).enumerate() {
        if !pose.used { continue; }
        pose.to_moving = fitted.to_moving * anchor.to_reference;
        pose.to_moving /= pose.to_moving[(2, 2)];
        pose.to_reference = pose.to_moving.try_inverse().unwrap_or_else(Matrix3::identity);
        pose.gain = fitted.gain / anchor.gain;
        pose.offset = fitted.offset - pose.gain * anchor.offset;
        if i == reference {
            pose.to_moving = Matrix3::identity();
            pose.to_reference = Matrix3::identity();
        }
        let x = (frames[i].roi.width - 1) as f64 * 0.5;
        let y = (frames[i].roi.height - 1) as f64 * 0.5;
        let (u, v) = project(&pose.to_moving, x, y);
        description.shift = [u - x, v - y];
        description.matrix = matrix_array(pose.to_moving);
    }
    Ok(anchor.to_reference)
}

struct Fit<'a> {
    frame: &'a RawFrame,
    planes: &'a [Plane; 3],
    grid: Grid,
    frame_index: usize,
    motion: Option<&'a Motion>,
    sigma: f32,
    mode: Registration,
}

impl Fit<'_> {
    fn solve(&self, starting: &Pose, control: &Control) -> Result<Pose> {
        let mut pose = starting.clone();
        let (w, h) = (self.frame.roi.width as usize, self.frame.roi.height as usize);
        if w < 8 || h < 8 || self.frame.cfa.is_rgb() {
            return Ok(pose);
        }
        let scale = w.max(h) as f64 / 2.0;
        let (cx, cy) = ((w - 1) as f64 / 2.0, (h - 1) as f64 / 2.0);
        let norm = Matrix3::new(1.0 / scale, 0.0, -cx / scale, 0.0, 1.0 / scale, -cy / scale, 0.0, 0.0, 1.0);
        let denorm = Matrix3::new(scale, 0.0, cx, 0.0, scale, cy, 0.0, 0.0, 1.0);
        let active: &[usize] = if self.mode == Registration::Translation { &[2, 5, 8, 9] } else { &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] };
        for _ in 0..12 {
            control.check()?;
            let mut hessian = SMatrix::<f64, 10, 10>::zeros();
            let mut gradient = SVector::<f64, 10>::zeros();
            let old = self.visit(&pose, |u, v, predicted, dx, dy, weight, residual| {
                let (nx, ny) = ((u - cx) / scale, (v - cy) / scale);
                let (dx, dy) = (dx * scale * pose.gain as f64, dy * scale * pose.gain as f64);
                let coupled = nx * dx + ny * dy;
                let j = [nx * dx, ny * dx, dx, nx * dy, ny * dy, dy, -nx * coupled, -ny * coupled, predicted, 1.0];
                for (a, &i) in active.iter().enumerate() {
                    gradient[i] += weight * j[i] * residual;
                    for &k in &active[..=a] {
                        hessian[(i, k)] += weight * j[i] * j[k];
                    }
                }
            });
            for i in 0..10 {
                hessian[(i, i)] *= 1.005;
                hessian[(i, i)] += 1e-7;
                for j in 0..i { hessian[(j, i)] = hessian[(i, j)]; }
            }
            let Some(cholesky) = hessian.cholesky() else { break };
            let p = cholesky.solve(&-gradient);
            let motion = p.fixed_rows::<8>(0).norm() * scale;
            if !motion.is_finite() || (motion < 0.001 && p[8].abs() < 0.0001 && p[9].abs() < 0.0001) {
                break;
            }
            let mut accepted = false;
            for shrink in [1.0, 0.5, 0.25, 0.125] {
                let p = p * shrink * (0.2 / motion.max(0.2));
                let delta = Matrix3::new(1.0 + p[0], p[1], p[2], p[3], 1.0 + p[4], p[5], p[6], p[7], 1.0);
                let mut next = pose.clone();
                next.to_reference = denorm * delta * norm * pose.to_reference;
                if corner_shift(next.to_reference, starting.to_reference, w, h) > 0.85 {
                    continue;
                }
                next.gain = (pose.gain + p[8] as f32).clamp(0.65, 1.6);
                next.offset = (pose.offset + p[9] as f32).clamp(-0.075, 0.075);
                let error = self.visit(&next, |_, _, _, _, _, _, _| {});
                if error + 1e-10 < old {
                    if let Some(inverse) = next.to_reference.try_inverse() {
                        next.to_moving = inverse;
                        pose = next;
                        accepted = true;
                        break;
                    }
                }
            }
            if !accepted { break; }
        }
        Ok(pose)
    }

    fn visit(&self, pose: &Pose, mut f: impl FnMut(f64, f64, f64, f64, f64, f64, f64)) -> f64 {
        let (w, h) = (self.frame.roi.width as usize, self.frame.roi.height as usize);
        let stride = w.max(h).div_ceil(150) | 1;
        let mut total = 0.0;
        let mut count = 0.0;
        for y in (2..h - 2).step_by(stride) {
            for x in (2..w - 2).step_by(stride) {
                let i = y * w + x;
                if self.frame.saturation.get(i).copied().unwrap_or(false) { continue; }
                let c = self.frame.cfa.channel(x, y);
                let (u, v) = project(&pose.to_reference, x as f64, y as f64);
                let (hx, hy) = self.grid.to_hr(u, v);
                let Some((pred, dx, dy)) = self.planes[c].sample_gradient(hx, hy) else { continue };
                let scale = self.grid.ratio;
                let residual = pred * pose.gain as f64 + pose.offset as f64 - self.frame.measurement(i, c) as f64;
                let sigma = (self.sigma as f64).hypot(0.10 * scale * dx.hypot(dy));
                let robust = 1.0 / (1.0 + (residual / (3.0 * sigma)).powi(2)).sqrt();
                let weight = motion_weight(self.motion, self.frame_index, u, v) as f64;
                total += weight * ((1.0 + (residual / (3.0 * sigma)).powi(2)).sqrt() - 1.0);
                count += weight;
                f(u, v, pred, dx * scale, dy * scale, weight * robust / (sigma * sigma), residual);
            }
        }
        if count < 30.0 { f64::INFINITY } else { total / count }
    }
}

fn corner_shift(a: Matrix3<f64>, b: Matrix3<f64>, width: usize, height: usize) -> f64 {
    let (w, h) = ((width - 1) as f64, (height - 1) as f64);
    [(0.0, 0.0), (0.0, h), (w, 0.0), (w, h)].into_iter().map(|(x, y)| {
        let (ax, ay) = project(&a, x, y);
        let (bx, by) = project(&b, x, y);
        (ax - bx).hypot(ay - by)
    }).fold(0.0, f64::max)
}

pub(super) fn fine_weights(
    image: &RgbImage, model: &Model, poses: &[Pose], reference: usize, width: usize, height: usize, control: &Control,
) -> Result<Vec<Plane>> {
    let blur = blur_rgb(image.pixels.as_flattened(), model.grid, &model.kernel, false);
    let kernel = gaussian(1.5);
    let residuals = model.frame_ranges.par_iter().map(|range| {
        control.check()?;
        let mut error = vec![0.0f32; width * height];
        for &obs in &model.observations[range.clone()] {
            if obs.flags != 0 { continue; }
            let i = obs.source as usize;
            let prediction = obs.predict(&blur, model.grid.width * 3);
            let gx = (blur[obs.base as usize + 3] - blur[obs.base as usize]) as f64;
            let gy = (blur[obs.base as usize + model.grid.width * 3] - blur[obs.base as usize]) as f64;
            let noise = model.noise.variance(prediction) + (0.1 * model.grid.ratio * gx.hypot(gy)).powi(2) as f32;
            error[i] = error[i].max((prediction - obs.value).powi(2) / noise);
        }
        let smooth = Plane { width, height, values: error.iter().map(|v| v.min(100.0)).collect() }.smooth(&kernel);
        Ok((error, smooth))
    }).collect::<Result<Vec<_>>>()?;
    let med = Plane {
        width,
        height,
        values: (0..width * height).into_par_iter().map_init(
            || Vec::with_capacity(poses.len()),
            |values, i| {
                values.clear();
                let (x, y) = ((i % width) as f64, (i / width) as f64);
                for (pose, (_, residual)) in poses.iter().zip(&residuals) {
                    if !pose.used { continue; }
                    let (u, v) = project(&pose.to_moving, x, y);
                    if let Some(v) = residual.sample(u, v) { values.push(v); }
                }
                median(values).max(1.0)
            }
        ).collect(),
    };
    Ok(residuals.into_par_iter().zip(poses).enumerate().map(|(index, ((raw, smooth), pose))| {
        let values = raw.into_par_iter().enumerate().map(|(i, raw)| {
            let (u, v) = project(&pose.to_reference, (i % width) as f64, (i / width) as f64);
            let typical = med.sample(u, v).unwrap_or(1.0);
            let weight = if raw > 36.0 * typical { 0.0 } else { ((9.0 - smooth.values[i] / typical) / 5.0).clamp(0.0, 1.0) };
            weight.max(if index == reference { 0.05 } else { 0.0 })
        }).collect();
        Plane { width, height, values }
    }).collect())
}

pub(super) fn rebase(image: &mut RgbImage, grid: Grid, matrix: Matrix3<f64>) {
    if (matrix - Matrix3::identity()).norm() < 1e-9 {
        return;
    }
    let planes: [Plane; 3] = std::array::from_fn(|c| Plane {
        width: grid.width, height: grid.height, values: image.pixels.iter().map(|p| p[c]).collect(),
    });
    image.pixels.par_iter_mut().enumerate().for_each(|(i, value)| {
        let (x, y) = grid.to_lr((i % grid.width) as f64, (i / grid.width) as f64);
        let (u, v) = project(&matrix, x, y);
        let (u, v) = grid.to_hr(u, v);
        let u = u.clamp(0.0, (grid.width - 1) as f64);
        let v = v.clamp(0.0, (grid.height - 1) as f64);
        *value = std::array::from_fn(|c| planes[c].sample(u, v).unwrap_or(value[c]));
    });
}
