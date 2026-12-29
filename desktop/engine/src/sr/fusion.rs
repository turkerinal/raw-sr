use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::{
    Control, Result, RgbImage,
    alignment::{AlignmentResult, Plane, gaussian, matrix_from, project},
};

use super::{Grid, RobustFusion};

#[derive(Clone)]
pub(super) struct Pose {
    pub to_moving: Matrix3<f64>,
    pub to_reference: Matrix3<f64>,
    pub gain: f32,
    pub offset: f32,
    pub weight: f32,
    pub used: bool,
}

pub(super) struct Motion {
    pub weights: Vec<Plane>,
    pub solo: Plane,
}

pub(super) fn median(values: &mut [f32]) -> f32 {
    percentile(values, 0.5)
}

fn percentile(values: &mut [f32], fraction: f32) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let i = fraction * (values.len() - 1) as f32;
    let index = i as usize;
    let (_, value, rest) = values.select_nth_unstable_by(index, f32::total_cmp);
    let above = if i.fract() == 0.0 { *value } else { rest.iter().copied().min_by(f32::total_cmp).unwrap_or(*value) };
    *value + i.fract() * (above - *value)
}

fn reflect101(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = len as isize - 1;
    let mut i = idx;
    while i < 0 || i > last {
        if i < 0 {
            i = -i;
        }
        if i > last {
            i = 2 * last - i;
        }
    }
    i as usize
}

fn gaussian_kernel_sized(ksize: usize, sigma: f64) -> Vec<f32> {
    let radius = (ksize / 2) as isize;
    let weights: Vec<_> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp() as f64)
        .collect();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().map(|w| (w / sum) as f32).collect()
}

fn gaussian_blur_plane_reflect(plane: &Plane, sigma: f64) -> Plane {
    let ksize = (((sigma * 6.0).round() as usize) | 1).max(3);
    let kernel = gaussian_kernel_sized(ksize, sigma);
    let radius = (ksize / 2) as isize;
    let (w, h) = (plane.width, plane.height);
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let xx = reflect101(x as isize + k as isize - radius, w);
                sum += weight * plane.values[row + xx];
            }
            tmp[row + x] = sum;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let yy = reflect101(y as isize + k as isize - radius, h);
                sum += weight * tmp[yy * w + x];
            }
            out[y * w + x] = sum;
        }
    }
    Plane { width: w, height: h, values: out }
}

fn noise_variance_plane(plane: &Plane) -> f64 {
    let blur = gaussian_blur_plane_reflect(plane, 1.5);
    let mut hp: Vec<f32> = plane.values.iter().zip(&blur.values).map(|(a, b)| a - b).collect();
    let med = median(&mut hp);
    hp.iter_mut().for_each(|v| *v = (*v - med).abs());
    let sigma = 1.4826 * f64::from(median(&mut hp));
    sigma * sigma
}

fn hf_sharpness_plane(plane: &Plane) -> f64 {
    let blur = gaussian_blur_plane_reflect(plane, 1.0);
    let (w, h) = (plane.width, plane.height);
    let n = (w * h).max(1) as f64;
    let (mut sum, mut sq) = (0.0f64, 0.0f64);
    for y in 0..h {
        let ym = reflect101(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = reflect101(y as isize + 1, h) * w;
        for x in 0..w {
            let xm = reflect101(x as isize - 1, w);
            let xp = reflect101(x as isize + 1, w);
            let p = &blur.values;
            let lap = f64::from(p[y0 + xm] + p[y0 + xp] + p[ym + x] + p[yp + x] - 4.0 * p[y0 + x]);
            sum += lap;
            sq += lap * lap;
        }
    }
    let mean = sum / n;
    (sq / n - mean * mean).max(0.0) + 1e-6
}

pub(super) fn poses(alignment: &AlignmentResult, planes: &[Plane], control: &Control) -> Result<(Vec<Pose>, Vec<f64>)> {
    let qualities = planes.par_iter().map(|plane| {
        control.check()?;
        Ok((noise_variance_plane(plane), hf_sharpness_plane(plane)))
    }).collect::<Result<Vec<_>>>()?;
    let mut noise: Vec<f32> = qualities.iter().zip(&alignment.frames)
        .filter_map(|(q, f)| f.used.then_some(q.0 as f32)).collect();
    let floor = f64::from(percentile(&mut noise, 0.25));
    let mut raw_weights: Vec<f64> = qualities.iter().zip(&alignment.frames).map(|((nv, lap), frame)| {
        if !frame.used {
            return 0.0;
        }
        let var = if floor > 0.0 { nv.max(floor) } else { *nv };
        if var <= 1e-12 { *lap } else { *lap / var }
    }).collect();
    let mut kept: Vec<f32> = raw_weights.iter().zip(&alignment.frames)
        .filter_map(|(&w, f)| f.used.then_some(w as f32)).collect();
    let w_med = f64::from(median(&mut kept));
    if w_med > 0.0 {
        for (w, frame) in raw_weights.iter_mut().zip(&alignment.frames) {
            if frame.used {
                *w = w.clamp(w_med / 4.0, w_med * 4.0);
            }
        }
    }
    let wsum: f64 = raw_weights.iter().zip(&alignment.frames)
        .filter_map(|(&w, f)| f.used.then_some(w)).sum();
    let used_count = alignment.frames.iter().filter(|f| f.used).count().max(1);
    let norm_all: Vec<f64> = raw_weights.iter().zip(&alignment.frames).map(|(&w, f)| {
        if !f.used {
            0.0
        } else if wsum > 0.0 {
            w / wsum
        } else {
            1.0 / used_count as f64
        }
    }).collect();
    let kept_weights: Vec<f64> = norm_all.iter().zip(&alignment.frames)
        .filter_map(|(&w, f)| f.used.then_some(w)).collect();
    let poses = alignment.frames.iter().zip(norm_all).map(|(frame, weight)| {
        let to_moving = matrix_from(frame.matrix);
        Pose {
            to_moving,
            to_reference: to_moving.try_inverse().unwrap_or_else(Matrix3::identity),
            gain: 1.0,
            offset: 0.0,
            weight: weight as f32,
            used: frame.used,
        }
    }).collect();
    Ok((poses, kept_weights))
}

pub(super) fn motion(
    greens: &[Plane],
    poses: &[Pose],
    reference: usize,
    mode: RobustFusion,
    residuals: &[f64],
    control: &Control,
) -> Result<Option<Motion>> {
    let used: Vec<_> = poses.iter().enumerate().filter_map(|(i, p)| p.used.then_some(i)).collect();
    if mode == RobustFusion::Off || used.len() < 2 {
        return Ok(None);
    }
    let kernel = gaussian(0.85);
    let half = greens[reference].half();
    let mut stack = used.par_iter().map(|&i| {
        control.check()?;
        let plane = greens[i].half().smooth(&kernel);
        let h = &poses[i].to_moving;
        let values = (0..half.values.len()).into_par_iter().map(|j| {
            let (x, y) = ((j % half.width) as f64, (j / half.width) as f64);
            let (u, v) = project(h, 2.0 * x + 0.5, 2.0 * y + 0.5);
            plane.sample(0.5 * u - 0.25, 0.5 * v - 0.25).unwrap_or(f32::NAN)
        }).collect::<Vec<_>>();
        Ok(values)
    }).collect::<Result<Vec<_>>>()?;
    let all_seen: Vec<_> = (0..half.values.len())
        .map(|i| stack.iter().all(|frame| frame[i].is_finite())).collect();
    let ref_slot = used.iter().position(|&i| i == reference).expect("reference is used");
    let mut levels: Vec<_> = stack.iter().map(|values| {
        let mut common: Vec<_> = values.iter().zip(&all_seen).filter_map(|(&v, &ok)| ok.then_some(v)).collect();
        median(&mut common)
    }).collect();
    let ref_level = levels[ref_slot];
    for (values, level) in stack.iter_mut().zip(&mut levels) {
        let gain = if ref_level > 1e-5 { (ref_level / level.max(1e-5)).clamp(0.67, 1.5) } else { 1.0 };
        values.par_iter_mut().for_each(|v| *v *= gain);
    }
    let center: Vec<f32> = (0..half.values.len()).into_par_iter().map_init(
        || Vec::with_capacity(stack.len()),
        |scratch, i| {
            scratch.clear();
            scratch.extend(stack.iter().filter_map(|frame| frame[i].is_finite().then_some(frame[i])));
            median(scratch)
        },
    ).collect();
    if mode == RobustFusion::Auto && !ghost_gate(&stack, &center, &all_seen, &half, residuals) {
        return Ok(None);
    }
    control.check()?;
    let noise = green_noise(&greens[reference]);
    let med_plane = Plane { values: center, ..half.clone() };
    let ref_plane = Plane { values: stack[ref_slot].clone(), ..half.clone() };
    let against_median = agreement(&stack, &med_plane, &ref_plane, noise);
    let against_reference = agreement(&stack, &ref_plane, &ref_plane, noise);
    let (w, h) = (half.width, half.height);
    let no_majority: Vec<bool> = (0..half.values.len()).map(|i| {
        let voters = stack.iter().filter(|f| f[i].is_finite()).count();
        let votes = against_median.iter().zip(&stack)
            .filter(|(_, f)| f[i].is_finite()).map(|(w, _)| w[i]).sum::<f32>();
        voters < 3 || votes < 0.6 * voters as f32
    }).collect();
    let solo = Plane { width: w, height: h, values: dilate(&no_majority, w, h, 2).into_iter().map(|v| if v { 1.0 } else { 0.0 }).collect() };
    let mut weights = vec![Plane { width: w, height: h, values: vec![0.0; w * h] }; poses.len()];
    for (slot, &index) in used.iter().enumerate() {
        let values = (0..w * h).into_par_iter().map(|i| {
            if solo.values[i] > 0.0 {
                if index == reference { 1.0 } else { against_reference[slot][i] }
            } else { against_median[slot][i].max(if index == reference { 0.05 } else { 0.0 }) }
        }).collect();
        weights[index] = Plane { width: w, height: h, values }.smooth(&[0.2, 0.6, 0.2]);
    }
    Ok(Some(Motion { weights, solo }))
}

fn ghost_gate(stack: &[Vec<f32>], center: &[f32], seen: &[bool], plane: &Plane, residuals: &[f64]) -> bool {
    let count = seen.iter().filter(|&&v| v).count();
    if count < 30 || count as f32 / (seen.len() as f32) < 0.60 {
        return false;
    }
    let mut center_seen: Vec<_> = center.iter().zip(seen).filter_map(|(&v, &ok)| ok.then_some(v)).collect();
    let contrast = (percentile(&mut center_seen, 0.95) - percentile(&mut center_seen, 0.05)).max(1e-5);
    let peak: Vec<_> = center.iter().enumerate().map(|(i, &level)| {
        stack.iter().filter(|f| f[i].is_finite()).map(|f| (f[i] - level).abs()).fold(0.0, f32::max)
    }).collect();
    let mut deviations: Vec<_> = stack.iter().flat_map(|frame| frame.iter().enumerate()
        .filter(|(i, _)| seen[*i] && i % 5 == 0)
        .map(|(i, v)| (*v - center[i]).abs())).collect();
    let scale = (1.4826 * median(&mut deviations)).max(1e-3 * contrast);
    let mut tail_values: Vec<_> = peak.iter().zip(seen).filter_map(|(&v, &ok)| ok.then_some(v)).collect();
    let tail = percentile(&mut tail_values, 0.995);
    let high: Vec<_> = peak.iter().zip(seen).map(|(&v, &ok)| ok && v > 8.0 * scale).collect();
    let (_, compact, _) = population(&high, plane.width, plane.height);
    if tail >= 60.0 * scale && compact >= 0.6 {
        return true;
    }
    let window = ((plane.width.min(plane.height) / 12) | 1).clamp(3, 11);
    let box_kernel = vec![1.0 / window as f32; window];
    let field = Plane { values: peak, ..plane.clone() }.smooth(&box_kernel);
    let mut observed: Vec<_> = field.values.iter().zip(seen).filter_map(|(&v, &ok)| ok.then_some(v)).collect();
    let floor = percentile(&mut observed, 0.1);
    let flags: Vec<_> = field.values.iter().zip(seen).map(|(&v, &ok)| ok && v > (3.0 * floor).max(0.003 * contrast)).collect();
    let (share, compact, extent) = population(&flags, plane.width, plane.height);
    if share >= 0.02 && compact >= 0.85 && (extent >= 0.55 || (stack.len() > 2 && share >= 0.25)) {
        return true;
    }
    let spread = center.iter().enumerate().filter(|(i, _)| seen[*i]).map(|(i, &v)| {
        (stack.iter().map(|frame| (frame[i] - v).powi(2)).sum::<f32>() / stack.len() as f32).sqrt()
    }).sum::<f32>() / (count as f32 * contrast);
    if (spread >= 0.040 && share >= 0.02 && compact >= 0.35 && extent >= 0.55)
        || (spread >= 0.100 && share >= 0.02)
        || (stack.len() == 2 && 2.0 * spread >= 0.10 && share >= 0.10)
    {
        return true;
    }
    let mut residuals: Vec<_> = residuals.iter().copied().filter(|r| r.is_finite() && *r < 32.0).map(|r| r as f32).collect();
    residuals.len() >= 2 && median(&mut residuals) > 2.0
}

fn population(flags: &[bool], width: usize, height: usize) -> (f32, f32, f32) {
    let count = flags.iter().filter(|&&v| v).count();
    if count == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut seen = vec![false; flags.len()];
    let mut queue = Vec::new();
    let (mut largest, mut extent) = (0, 0.0);
    for (i, &present) in flags.iter().enumerate() {
        if !present || seen[i] {
            continue;
        }
        queue.clear();
        queue.push(i);
        seen[i] = true;
        let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
        let mut head = 0;
        while head < queue.len() {
            let j = queue[head];
            head += 1;
            let (x, y) = (j % width, j / width);
            left = left.min(x);
            top = top.min(y);
            right = right.max(x);
            bottom = bottom.max(y);
            for yy in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let k = yy * width + xx;
                    if flags[k] && !seen[k] {
                        seen[k] = true;
                        queue.push(k);
                    }
                }
            }
        }
        if head > largest {
            largest = head;
            extent = head as f32 / ((right - left + 1) * (bottom - top + 1)) as f32;
        }
    }
    (count as f32 / flags.len() as f32, largest as f32 / count as f32, extent)
}

fn dilate(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    (0..mask.len()).into_par_iter().map(|i| {
        let (x, y) = (i % width, i / width);
        (y.saturating_sub(radius)..=(y + radius).min(height - 1)).any(|yy|
            (x.saturating_sub(radius)..=(x + radius).min(width - 1)).any(|xx| mask[yy * width + xx])
        )
    }).collect()
}

pub(super) fn green_noise(green: &Plane) -> f32 {
    let mut samples = Vec::new();
    let (w, h) = (green.width, green.height);
    let step = w.max(h).div_ceil(220);
    let v = &green.values;
    for y in (1..h.saturating_sub(1)).step_by(step) {
        for x in (1..w.saturating_sub(1)).step_by(step) {
            let i = y * w + x;
            let filter = |j| v[j - 1] - 2.0 * v[j] + v[j + 1];
            samples.push((filter(i - w) - 2.0 * filter(i) + filter(i + w)).abs());
        }
    }
    (median(&mut samples) / (6.0 * 0.67449)).clamp(0.001, 0.035)
}

fn agreement(stack: &[Vec<f32>], center: &Plane, reference: &Plane, noise: f32) -> Vec<Vec<f32>> {
    let (w, h) = (center.width, center.height);
    let variances: Vec<_> = (0..center.values.len()).into_par_iter().map(|i| {
        let (x, y) = (i % w, i / w);
        let dx = center.values[y * w + (x + 1).min(w - 1)] - center.values[y * w + x.saturating_sub(1)];
        let dy = center.values[(y + 1).min(h - 1) * w + x] - center.values[y.saturating_sub(1) * w + x];
        (noise * 0.65).powi(2) + 0.0036 * (dx * dx + dy * dy) + (0.025 * center.values[i]).powi(2) + 1e-7
    }).collect();
    stack.par_iter().map(|frame| {
        let error = frame.iter().enumerate().map(|(i, &v)| {
            let value = if v.is_finite() { v } else { reference.values[i] };
            ((value - center.values[i]).powi(2) / variances[i]).min(100.0)
        }).collect::<Vec<_>>();
        let blurred = Plane { values: error, ..center.clone() }.smooth(&[1.0 / 3.0; 3]);
        blurred.values.into_iter().map(|r| ((25.0 - r) / 16.0).clamp(0.0, 1.0)).collect()
    }).collect()
}

pub(super) fn motion_weight(motion: Option<&Motion>, frame: usize, x: f64, y: f64) -> f32 {
    motion.map_or(1.0, |motion| {
        let p = &motion.weights[frame];
        p.sample((0.5 * x - 0.25).clamp(0.0, (p.width - 1) as f64), (0.5 * y - 0.25).clamp(0.0, (p.height - 1) as f64)).unwrap_or(0.0)
    })
}

pub(super) fn upsample(reference: &RgbImage, grid: Grid, to_source: Matrix3<f64>) -> RgbImage {
    let pixels = (0..grid.pixels()).into_par_iter().map(|i| {
        let p = grid.to_lr((i % grid.width) as f64, (i / grid.width) as f64);
        let (x, y) = project(&to_source, p.0, p.1);
        cubic_rgb(reference, x, y)
    }).collect();
    RgbImage { width: grid.width, height: grid.height, pixels }
}

fn cubic_rgb(image: &RgbImage, x: f64, y: f64) -> [f32; 3] {
    let (left, top) = (x.floor() as isize, y.floor() as isize);
    let kernel = |d: f64| {
        let a = -0.75;
        let d = d.abs();
        if d < 1.0 { (a + 2.0) * d.powi(3) - (a + 3.0) * d * d + 1.0 }
        else if d < 2.0 { a * d.powi(3) - 5.0 * a * d * d + 8.0 * a * d - 4.0 * a }
        else { 0.0 }
    };
    let mut result = [0.0; 3];
    for sy in top - 1..=top + 2 {
        let wy = kernel(y - sy as f64);
        for sx in left - 1..=left + 2 {
            let index = sy.clamp(0, image.height as isize - 1) as usize * image.width
                + sx.clamp(0, image.width as isize - 1) as usize;
            let weight = (wy * kernel(x - sx as f64)) as f32;
            for (out, v) in result.iter_mut().zip(image.pixels[index]) {
                *out += weight * v;
            }
        }
    }
    result.map(|v| v.max(0.0))
}

pub(super) fn drizzle(
    frames: &[Option<RgbImage>],
    poses: &[Pose],
    grid: Grid,
    baseline: Option<&RgbImage>,
    motion: Option<&Motion>,
    control: &Control,
) -> Result<(RgbImage, Vec<f32>, f64)> {
    let subsamples = (grid.ratio.ceil() as usize).clamp(2, 3);
    let offsets: Vec<_> = (0..subsamples).map(|i| 0.5 * ((i as f64 + 0.5) / subsamples as f64 - 0.5)).collect();
    let mut pixels = match baseline {
        Some(base) => base.pixels.clone(),
        None => vec![[0.0; 3]; grid.pixels()],
    };
    let mut cov_map = vec![0.0f32; grid.pixels()];
    let band = 24;
    let total = pixels.par_chunks_mut(band * grid.width)
        .zip(cov_map.par_chunks_mut(band * grid.width))
        .enumerate()
        .map(|(b, (pixels, weights))| {
            control.check()?;
            let top = b * band;
            let bottom = top + pixels.len() / grid.width;
            let mut sum = vec![[0.0f32; 3]; pixels.len()];
            for (i, (frame, pose)) in frames.iter().zip(poses).enumerate() {
                let Some(frame) = frame else { continue };
                let mut low_x = f64::INFINITY;
                let mut low_y = f64::INFINITY;
                let mut high_x = f64::NEG_INFINITY;
                let mut high_y = f64::NEG_INFINITY;
                for y in [top as f64 - 1.0, bottom as f64] {
                    for x in [-1.0, grid.width as f64] {
                        let (x, y) = grid.to_lr(x, y);
                        let (u, v) = project(&pose.to_moving, x, y);
                        low_x = low_x.min(u);
                        low_y = low_y.min(v);
                        high_x = high_x.max(u);
                        high_y = high_y.max(v);
                    }
                }
                let first_x = ((low_x - 0.25).floor() as isize).clamp(0, frame.width as isize) as usize;
                let first_y = ((low_y - 0.25).floor() as isize).clamp(0, frame.height as isize) as usize;
                let last_x = ((high_x + 0.25).ceil() as isize + 1).clamp(0, frame.width as isize) as usize;
                let last_y = ((high_y + 0.25).ceil() as isize + 1).clamp(0, frame.height as isize) as usize;
                for y in first_y..last_y {
                    for x in first_x..last_x {
                        let (u, v) = project(&pose.to_reference, x as f64, y as f64);
                        let weight = pose.weight * motion_weight(motion, i, u, v) / (subsamples * subsamples) as f32;
                        if weight < 1e-8 { continue; }
                        let value = frame.pixels[y * frame.width + x].map(|v| (v - pose.offset) / pose.gain);
                        for &dy in &offsets {
                            for &dx in &offsets {
                                let (u, v) = project(&pose.to_reference, x as f64 + dx, y as f64 + dy);
                                let (u, v) = grid.to_hr(u, v);
                                let (left, above) = (u.floor() as isize, v.floor() as isize);
                                let (fx, fy) = ((u - left as f64) as f32, (v - above as f64) as f32);
                                for (yy, wy) in [(above, 1.0 - fy), (above + 1, fy)] {
                                    if yy < top as isize || yy >= bottom as isize { continue; }
                                    for (xx, wx) in [(left, 1.0 - fx), (left + 1, fx)] {
                                        if xx < 0 || xx >= grid.width as isize { continue; }
                                        let j = (yy as usize - top) * grid.width + xx as usize;
                                        let w = wx * wy * weight;
                                        weights[j] += w;
                                        for (out, v) in sum[j].iter_mut().zip(value) {
                                            *out += w * v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let mut covered = 0;
            for (j, pixel) in pixels.iter_mut().enumerate() {
                if weights[j] >= 1e-6 {
                    if baseline.is_some() {
                        let t = (weights[j] * grid.ratio as f32 * 4.0).min(1.0);
                        *pixel = std::array::from_fn(|c| (1.0 - t) * pixel[c] + t * sum[j][c] / weights[j]);
                    } else {
                        let denom = weights[j].max(1e-8);
                        *pixel = std::array::from_fn(|c| sum[j][c] / denom);
                    }
                    covered += 1;
                } else if baseline.is_none() {
                    *pixel = [0.0; 3];
                }
            }
            Ok::<_, crate::EngineError>(covered)
        }).try_reduce(|| 0, |a, b| Ok(a + b))?;
    let coverage = total as f64 / grid.pixels() as f64;
    Ok((RgbImage { width: grid.width, height: grid.height, pixels }, cov_map, coverage))
}

fn gaussian_blur_rgb_replicate(image: &RgbImage, ksize: usize, sigma: f64) -> RgbImage {
    let kernel = gaussian_kernel_sized(ksize, sigma);
    let radius = (ksize / 2) as isize;
    let (w, h) = (image.width, image.height);
    let mut tmp = vec![[0.0f32; 3]; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src_row = &image.pixels[y * w..(y + 1) * w];
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (k, &weight) in kernel.iter().enumerate() {
                let xx = (x as isize + k as isize - radius).clamp(0, w as isize - 1) as usize;
                for c in 0..3 {
                    acc[c] += weight * src_row[xx][c];
                }
            }
            row[x] = acc;
        }
    });
    let mut out = vec![[0.0f32; 3]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (k, &weight) in kernel.iter().enumerate() {
                let yy = (y as isize + k as isize - radius).clamp(0, h as isize - 1) as usize;
                let p = tmp[yy * w + x];
                for c in 0..3 {
                    acc[c] += weight * p[c];
                }
            }
            row[x] = acc;
        }
    });
    RgbImage { width: w, height: h, pixels: out }
}

fn sample_rgb_constant(pixels: &[[f32; 3]], w: usize, h: usize, u: f64, v: f64) -> [f32; 3] {
    let x0 = u.floor() as isize;
    let y0 = v.floor() as isize;
    let fx = (u - x0 as f64) as f32;
    let fy = (v - y0 as f64) as f32;
    let get = |x: isize, y: isize| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            pixels[y as usize * w + x as usize]
        } else {
            [0.0; 3]
        }
    };
    let a = get(x0, y0);
    let b = get(x0 + 1, y0);
    let c = get(x0, y0 + 1);
    let d = get(x0 + 1, y0 + 1);
    std::array::from_fn(|ch| {
        let top = a[ch] + fx * (b[ch] - a[ch]);
        let bot = c[ch] + fx * (d[ch] - c[ch]);
        top + fy * (bot - top)
    })
}

fn sample_ones_constant(w: usize, h: usize, u: f64, v: f64) -> f32 {
    let x0 = u.floor() as isize;
    let y0 = v.floor() as isize;
    let fx = (u - x0 as f64) as f32;
    let fy = (v - y0 as f64) as f32;
    let get = |x: isize, y: isize| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h { 1.0f32 } else { 0.0f32 }
    };
    let a = get(x0, y0);
    let b = get(x0 + 1, y0);
    let c = get(x0, y0 + 1);
    let d = get(x0 + 1, y0 + 1);
    let top = a + fx * (b - a);
    let bot = c + fx * (d - c);
    top + fy * (bot - top)
}

fn vst_burst_noise_sigma(greens: &[Plane], poses: &[Pose], residual_mads: &[f64]) -> f64 {
    let used: Vec<_> = greens.iter().zip(poses).filter(|(_, p)| p.used).collect();
    if used.len() < 2 {
        return 0.0;
    }
    let wsum: f64 = used.iter().map(|(_, p)| f64::from(p.weight)).sum();
    let n_eff = if wsum > 0.0 {
        let sum_sq: f64 = used.iter().map(|(_, p)| (f64::from(p.weight) / wsum).powi(2)).sum();
        1.0 / sum_sq.max(1e-9)
    } else {
        used.len() as f64
    };
    if n_eff <= 1.05 {
        return 0.0;
    }
    let mut nvs = Vec::with_capacity(used.len());
    let mut stds = Vec::with_capacity(used.len());
    for (g, _) in used {
        let vals: Vec<f32> = g.values.iter().map(|&v| (v.max(0.0) + 1e-4).sqrt()).collect();
        let mean = vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len().max(1) as f64;
        let var = vals.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / vals.len().max(1) as f64;
        stds.push(var.sqrt() as f32);
        let p = Plane { width: g.width, height: g.height, values: vals };
        nvs.push(noise_variance_plane(&p) as f32);
    }
    let frame_sigma = f64::from(median(&mut nvs)).max(0.0).sqrt();
    let frame_std = f64::from(median(&mut stds));
    if frame_std <= 1e-8 || frame_sigma >= 0.5 * frame_std {
        return 0.0;
    }
    let spatial = frame_sigma / n_eff.sqrt();
    if !residual_mads.is_empty() {
        let mut mads: Vec<f32> = residual_mads.iter().map(|&v| v as f32).collect();
        let med_mad = f64::from(median(&mut mads));
        let temporal = (med_mad / 0.67448975) / (n_eff - 1.0).max(1.0).sqrt();
        return spatial.min(temporal);
    }
    spatial
}

fn vst_bilateral_prox(hr: &mut RgbImage, ratio: f64, sigma_vst: f64) {
    let ratio_scale = (ratio / 2.0).max(1.0).powf(0.75);
    let sigma_c = 2.5 * ratio_scale * sigma_vst;
    let sigma_s = 0.75 * ratio;
    if sigma_c <= 1e-7 || sigma_s <= 1e-6 {
        return;
    }
    let d = ((2.0 * sigma_s).ceil() as usize * 2 + 1).clamp(3, 11);
    let r = (d / 2) as isize;
    let (w, h) = (hr.width, hr.height);
    let y_img: Vec<[f32; 3]> = hr.pixels.par_iter()
        .map(|p| p.map(|v| (v.max(0.0) + 1e-4).sqrt()))
        .collect();
    let inv_2s2 = -0.5 / (sigma_s * sigma_s);
    let inv_2c2 = -0.5 / (sigma_c * sigma_c);
    let mut spatial = Vec::with_capacity(d * d);
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f64;
            if d2 <= (r * r) as f64 {
                spatial.push((dx, dy, (d2 * inv_2s2).exp()));
            }
        }
    }
    let out: Vec<[f32; 3]> = (0..w * h).into_par_iter().map(|idx| {
        let (x, y) = ((idx % w) as isize, (idx / w) as isize);
        let center = y_img[idx];
        let mut acc = [0.0f64; 3];
        let mut wsum = 0.0f64;
        for &(dx, dy, sw) in &spatial {
            let xx = (x + dx).clamp(0, w as isize - 1) as usize;
            let yy = (y + dy).clamp(0, h as isize - 1) as usize;
            let nb = y_img[yy * w + xx];
            let dc = f64::from((nb[0] - center[0]).abs() + (nb[1] - center[1]).abs() + (nb[2] - center[2]).abs());
            let wt = sw * (dc * dc * inv_2c2).exp();
            wsum += wt;
            for c in 0..3 {
                acc[c] += wt * f64::from(nb[c]);
            }
        }
        std::array::from_fn(|c| {
            let v = (acc[c] / wsum) as f32;
            (v * v - 1e-4).clamp(0.0, 1.0)
        })
    }).collect();
    hr.pixels = out;
}

pub(super) fn ibp(
    mut hr: RgbImage,
    frames: &[Option<RgbImage>],
    greens: &[Plane],
    poses: &[Pose],
    coverage: &[f32],
    grid: Grid,
    iterations: usize,
    control: &Control,
) -> Result<RgbImage> {
    if iterations == 0 {
        return Ok(hr);
    }
    let forward_sigma = 0.289 * grid.ratio;
    let fs_k = ((3.0 * forward_sigma).ceil() as usize) | 1;
    let reg_sigma = 0.5_f64;
    let reg_k = ((3.0 * reg_sigma).ceil() as usize) | 1;
    let mut last_vst_mads = Vec::new();
    for it in 0..iterations {
        control.check()?;
        let hr_fwd = gaussian_blur_rgb_replicate(&hr, fs_k, forward_sigma);
        let mut corr = vec![[0.0f32; 3]; grid.pixels()];
        let mut norm = vec![0.0f32; grid.pixels()];
        let collect_vst = it + 1 == iterations;
        if collect_vst {
            last_vst_mads.clear();
        }
        for (frame, pose) in frames.iter().zip(poses) {
            let Some(frame) = frame else { continue };
            let (w, h) = (frame.width, frame.height);
            let mut sim = vec![[0.0f32; 3]; w * h];
            sim.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
                for x in 0..w {
                    let (u, v) = project(&pose.to_reference, x as f64, y as f64);
                    let (hx, hy) = grid.to_hr(u, v);
                    row[x] = sample_rgb_constant(&hr_fwd.pixels, grid.width, grid.height, hx, hy);
                }
            });
            if collect_vst {
                let mut dvs: Vec<f32> = frame.pixels.iter().zip(&sim)
                    .filter_map(|(obs, s)| {
                        (s[1] > 1e-6).then(|| {
                            ((obs[1].max(0.0) + 1e-4).sqrt() - (s[1].max(0.0) + 1e-4).sqrt()).abs()
                        })
                    })
                    .collect();
                if !dvs.is_empty() {
                    last_vst_mads.push(f64::from(median(&mut dvs)));
                }
            }
            let residual: Vec<[f32; 3]> = frame.pixels.par_iter().zip(&sim)
                .map(|(obs, s)| std::array::from_fn(|c| obs[c] - s[c]))
                .collect();
            let wt = pose.weight;
            corr.par_chunks_mut(grid.width).zip(norm.par_chunks_mut(grid.width)).enumerate()
                .for_each(|(hy, (c_row, n_row))| {
                    for hx in 0..grid.width {
                        let (rx, ry) = grid.to_lr(hx as f64, hy as f64);
                        let (mx, my) = project(&pose.to_moving, rx, ry);
                        let m = sample_ones_constant(w, h, mx, my);
                        let wgt = m * wt;
                        n_row[hx] += wgt;
                        if wgt > 0.0 {
                            let up = sample_rgb_constant(&residual, w, h, mx, my);
                            for c in 0..3 {
                                c_row[hx][c] += up[c] * wgt;
                            }
                        }
                    }
                });
        }
        corr.par_iter_mut().zip(&norm).for_each(|(c, &n)| {
            let denom = n.max(1e-6);
            for ch in c.iter_mut() {
                *ch /= denom;
            }
        });
        let corr_img = RgbImage { width: grid.width, height: grid.height, pixels: corr };
        let corr_img = gaussian_blur_rgb_replicate(&corr_img, fs_k, forward_sigma);
        let corr_img = gaussian_blur_rgb_replicate(&corr_img, reg_k, reg_sigma);
        hr.pixels.par_iter_mut().zip(&corr_img.pixels).zip(coverage).for_each(|((p, c), &cov)| {
            if cov < 1e-6 {
                *p = [0.0; 3];
            } else {
                for ch in 0..3 {
                    let step = c[ch].clamp(-0.1, 0.1);
                    p[ch] = (p[ch] + 0.5 * step).clamp(0.0, 1.0);
                }
            }
        });
    }
    let sigma_vst = vst_burst_noise_sigma(greens, poses, &last_vst_mads);
    if sigma_vst > 0.0 {
        vst_bilateral_prox(&mut hr, grid.ratio, sigma_vst);
        hr.pixels.par_iter_mut().zip(coverage).for_each(|(p, &cov)| {
            if cov < 1e-6 {
                *p = [0.0; 3];
            }
        });
    }
    Ok(hr)
}
