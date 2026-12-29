use nalgebra::{Matrix3, SMatrix, SVector};
use rayon::prelude::*;
use rustfft::{FftNum, FftPlanner, num_complex::{Complex, Complex32, Complex64}};

use crate::{Control, EngineError, Result, Stage, raw::RawFrame};

mod robust;
mod closure;
pub(crate) mod colour;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Registration {
    Translation,
    #[default]
    Homography,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AlignmentOptions {
    pub mode: Registration,
    pub reference_index: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct FrameAlignment {
    pub matrix: [[f64; 3]; 3],
    pub shift: [f64; 2],
    pub zncc: f64,
    pub residual: f64,
    pub overlap: f64,
    pub used: bool,
}

#[derive(Clone, Debug)]
pub struct AlignmentResult {
    pub reference_index: usize,
    pub frames: Vec<FrameAlignment>,
}

#[derive(Clone)]
pub(crate) struct Plane {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f32>,
}

impl Plane {
    pub fn sample_gradient(&self, x: f64, y: f64) -> Option<(f64, f64, f64)> {
        if !(0.0..=(self.width - 1) as f64).contains(&x)
            || !(0.0..=(self.height - 1) as f64).contains(&y)
        {
            return None;
        }
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let a = self.values[y0 * self.width + x0] as f64;
        let b = self.values[y0 * self.width + x1] as f64;
        let c = self.values[y1 * self.width + x0] as f64;
        let d = self.values[y1 * self.width + x1] as f64;
        let dx = x - x0 as f64;
        let dy = y - y0 as f64;
        let top = a + dx * (b - a);
        let bottom = c + dx * (d - c);
        Some((top + dy * (bottom - top), (1.0 - dy) * (b - a) + dy * (d - c), bottom - top))
    }

    pub fn sample(&self, x: f64, y: f64) -> Option<f32> {
        self.sample_gradient(x, y).map(|(value, _, _)| value as f32)
    }

    pub fn smooth(&self, kernel: &[f32]) -> Self {
        let radius = kernel.len() as isize / 2;
        let pass = |source: &[f32], horizontal| {
            (0..source.len()).into_par_iter().map(|i| {
                let (x, y) = (i % self.width, i / self.width);
                kernel.iter().enumerate().map(|(j, weight)| {
                    let offset = j as isize - radius;
                    let (xx, yy) = if horizontal {
                        ((x as isize + offset).clamp(0, self.width as isize - 1) as usize, y)
                    } else {
                        (x, (y as isize + offset).clamp(0, self.height as isize - 1) as usize)
                    };
                    weight * source[yy * self.width + xx]
                }).sum()
            }).collect::<Vec<_>>()
        };
        Self { width: self.width, height: self.height, values: pass(&pass(&self.values, true), false) }
    }

    pub fn half(&self) -> Self {
        let width = (self.width / 2).max(1);
        let height = (self.height / 2).max(1);
        let kernel = [0.125, 0.375, 0.375, 0.125];
        let values = (0..width * height).into_par_iter().map(|i| {
            let (x, y) = (2 * (i % width), 2 * (i / width));
            let mut value = 0.0;
            for (dy, wy) in kernel.into_iter().enumerate() {
                for (dx, wx) in kernel.into_iter().enumerate() {
                    let xx = (x + dx).saturating_sub(1).min(self.width - 1);
                    let yy = (y + dy).saturating_sub(1).min(self.height - 1);
                    value += wx * wy * self.values[yy * self.width + xx];
                }
            }
            value
        }).collect();
        Self { width, height, values }
    }

    fn laplacian_energy(&self) -> f64 {
        let mut energy = 0.0;
        let (w, h) = (self.width, self.height);
        let stride = w.max(h).div_ceil(500);
        let mut count = 0;
        for y in (1..h.saturating_sub(1)).step_by(stride) {
            for x in (1..w.saturating_sub(1)).step_by(stride) {
                let i = y * w + x;
                let p = &self.values;
                energy += f64::from(p[i - 1] + p[i + 1] + p[i - w] + p[i + w] - 4.0 * p[i]).powi(2);
                count += 1;
            }
        }
        energy / count.max(1) as f64
    }
}

pub(crate) fn gaussian(sigma: f64) -> Vec<f32> {
    if sigma < 0.01 {
        return vec![1.0];
    }
    let radius = (3.0 * sigma).ceil() as isize;
    let mut weights: Vec<_> = (-radius..=radius)
        .map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp() as f32)
        .collect();
    let sum: f32 = weights.iter().sum();
    weights.iter_mut().for_each(|weight| *weight /= sum);
    weights
}

pub(crate) fn green(frame: &RawFrame) -> Result<Plane> {
    frame.validate()?;
    let (width, height) = (frame.roi.width as usize, frame.roi.height as usize);
    let values = if frame.cfa.is_bayer() {
        frame.linear_rgb()?.pixels.into_iter().map(|p| p[1]).collect()
    } else {
        frame.camera_rgb()?.pixels.into_iter().map(|p| p[1]).collect()
    };
    Ok(Plane { width, height, values })
}

pub fn register(frames: &[RawFrame], options: &AlignmentOptions, control: &Control) -> Result<AlignmentResult> {
    control.report(Stage::Align, 0.0)?;
    let planes = frames.par_iter().map(|frame| {
        control.check()?;
        green(frame)
    }).collect::<Result<Vec<_>>>()?;
    register_planes_mode(&planes, options, true, true, Some(frames), control)
}

#[cfg(test)]
fn register_planes(planes: &[Plane], options: &AlignmentOptions, control: &Control) -> Result<AlignmentResult> {
    register_planes_mode(planes, options, true, true, None, control)
}

pub(crate) fn register_planes_mode(
    planes: &[Plane],
    options: &AlignmentOptions,
    edge_weighted: bool,
    prefer_affine: bool,
    raw_frames: Option<&[RawFrame]>,
    control: &Control,
) -> Result<AlignmentResult> {
    let first = planes.first().ok_or_else(|| EngineError::Invalid("no frames were supplied".into()))?;
    if planes.iter().any(|p| (p.width, p.height) != (first.width, first.height)) {
        return Err(EngineError::Invalid("alignment requires equally sized frames".into()));
    }
    if options.reference_index.is_some_and(|i| i >= planes.len()) {
        return Err(EngineError::Invalid("reference index is outside the burst".into()));
    }
    let reference_index = options.reference_index.unwrap_or_else(|| choose_reference(planes));
    let reference = &planes[reference_index];
    let ref_mask = if options.mode == Registration::Homography && edge_weighted {
        gradient_mask(reference)
    } else {
        None
    };
    let coarse_reference = if options.mode == Registration::Homography && planes.len() > 1 {
        let kernel = gaussian(4.0);
        let coarse = reference.smooth(&kernel);
        (centered_energy(&coarse) < 0.45 * centered_energy(reference)).then_some((coarse, kernel))
    } else {
        None
    };
    control.report(Stage::Align, 0.2)?;
    let mut frames = planes.par_iter().enumerate().map(|(i, moving)| -> Result<_> {
        control.check()?;
        if i == reference_index {
            return Ok(FrameAlignment {
                matrix: matrix_array(Matrix3::identity()),
                shift: [0.0; 2],
                zncc: 1.0,
                residual: 0.0,
                overlap: 1.0,
                used: true,
            });
        }
        let seed = estimate_translation(reference, moving);
        let mut matrix = match options.mode {
            Registration::Translation => translation(-seed.0, -seed.1),
            Registration::Homography => {
                estimate_homography(
                    reference,
                    moving,
                    seed,
                    edge_weighted,
                    prefer_affine,
                    ref_mask.as_deref(),
                    control,
                )?
            }
        };
        if let Some((coarse, kernel)) = &coarse_reference {
            let coarse_moving = moving.smooth(kernel);
            if let Some(proposal) = recover_small_translation(
                reference, moving, coarse, &coarse_moving, &matrix, control,
            )? {
                matrix = proposal;
            }
        }
        Ok(assess_pose(reference, moving, &matrix))
    }).collect::<Result<Vec<_>>>()?;
    if coarse_reference.is_some() && let Some(raw_frames) = raw_frames {
        closure::check_burst(planes, raw_frames, reference_index, &mut frames, control)?;
    }
    control.report(Stage::Align, 1.0)?;
    Ok(AlignmentResult { reference_index, frames })
}

fn assess_pose(reference: &Plane, moving: &Plane, matrix: &Matrix3<f64>) -> FrameAlignment {
    let (aligned, valid) = render_in_ref_frame(reference, moving, matrix);
    let zncc = alignment_score(reference, &aligned, &valid, None);
    let residual = alignment_residual_px(reference, &aligned, &valid);
    let overlap = valid.iter().filter(|&&v| v > 0.99).count() as f64 / valid.len().max(1) as f64;
    let (cx, cy) = ((reference.width - 1) as f64 / 2.0, (reference.height - 1) as f64 / 2.0);
    let (u, v) = project(matrix, cx, cy);
    FrameAlignment {
        matrix: matrix_array(*matrix), shift: [u - cx, v - cy], zncc, residual, overlap,
        used: zncc >= 0.2 && overlap >= 0.25,
    }
}

fn centered_energy(plane: &Plane) -> f64 {
    let average = plane.values.iter().map(|&v| f64::from(v)).sum::<f64>() / plane.values.len() as f64;
    plane.values.iter().map(|&v| (f64::from(v) - average).powi(2)).sum()
}

fn recover_small_translation(
    reference: &Plane,
    moving: &Plane,
    coarse_reference: &Plane,
    coarse_moving: &Plane,
    current: &Matrix3<f64>,
    control: &Control,
) -> Result<Option<Matrix3<f64>>> {
    let coarse_score = |pose: &Matrix3<f64>| interior_score(coarse_reference, coarse_moving, pose);
    let full_score = |pose: &Matrix3<f64>| interior_score(reference, moving, pose);
    let combined = |pose: &Matrix3<f64>| 4.0 * coarse_score(pose) + full_score(pose);
    let mut best = (0.0, 0.0, combined(&Matrix3::identity()));
    for (step, radius) in [(0.5, 4), (0.125, 2), (0.03125, 2)] {
        control.check()?;
        let center = best;
        for y in -radius..=radius {
            for x in -radius..=radius {
                let u = center.0 + f64::from(x) * step;
                let v = center.1 + f64::from(y) * step;
                let value = combined(&translation(u, v));
                if value > best.2 {
                    best = (u, v, value);
                }
            }
        }
    }
    let proposal = translation(best.0, best.1);
    let previous_full = full_score(current);
    let previous_coarse = coarse_score(current);
    let proposed_full = full_score(&proposal);
    let proposed_coarse = coarse_score(&proposal);
    let supported = best.0.abs().max(best.1.abs()) < 2.0
        && proposed_coarse > 0.65
        && proposed_coarse > previous_coarse - 0.01
        && best.2 > 4.0 * previous_coarse + previous_full + 0.02
        && proposed_full > 0.35
        && (previous_full < 0.25 || (proposed_full > 0.8 && proposed_full > previous_full + 0.1));
    Ok(supported.then_some(proposal))
}

fn interior_score(reference: &Plane, moving: &Plane, pose: &Matrix3<f64>) -> f64 {
    let margin = 4;
    let stride = (reference.width.max(reference.height) / 128).max(1);
    let mut count = 0.0;
    let mut valid = 0.0;
    let (mut sum_ref, mut sum_mov, mut square_ref, mut square_mov, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for y in (margin..reference.height.saturating_sub(margin)).step_by(stride) {
        for x in (margin..reference.width.saturating_sub(margin)).step_by(stride) {
            count += 1.0;
            let (u, v) = project(pose, x as f64, y as f64);
            let Some((q, _, _)) = moving.sample_gradient(u, v) else { continue };
            let p = f64::from(reference.values[y * reference.width + x]);
            valid += 1.0;
            sum_ref += p;
            sum_mov += q;
            square_ref += p * p;
            square_mov += q * q;
            cross += p * q;
        }
    }
    if valid < 16.0 || valid < 0.5 * count {
        return -1.0;
    }
    let variance_ref = (square_ref - sum_ref * sum_ref / valid).max(0.0);
    let variance_mov = (square_mov - sum_mov * sum_mov / valid).max(0.0);
    let denom = (variance_ref * variance_mov).sqrt();
    if denom <= 1e-12 { -1.0 } else { (cross - sum_ref * sum_mov / valid) / denom }
}

fn choose_reference(planes: &[Plane]) -> usize {
    let mid = planes.len() / 2;
    let positions: Vec<_> = planes.par_iter().enumerate().map(|(i, plane)| {
        if i == mid {
            return (0.0, 0.0, 1.0);
        }
        let (dx, dy) = estimate_translation(&planes[mid], plane);
        let pose = translation(-dx, -dy);
        let (aligned, valid) = render_in_ref_frame(&planes[mid], plane, &pose);
        let z = alignment_score(&planes[mid], &aligned, &valid, None);
        (-dx, -dy, z)
    }).collect();
    let n = positions.len() as f64;
    let center = positions.iter().fold([0.0; 2], |acc, p| [acc[0] + p.0 / n, acc[1] + p.1 / n]);
    let distance: Vec<_> = positions.iter()
        .map(|p| (p.0 - center[0]).hypot(p.1 - center[1]))
        .collect();
    let mut sorted = distance.clone();
    sorted.sort_unstable_by(f64::total_cmp);
    let scale = (0.75 * sorted[sorted.len() / 2]).max(0.25);
    let merit = |i: usize| {
        if positions[i].2 < 0.2 {
            return -1.0;
        }
        let detail = planes[i].laplacian_energy();
        detail * (-0.5 * (distance[i] / scale).powi(2)).exp()
    };
    (0..planes.len()).map(|i| (i, merit(i))).max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i).unwrap_or(mid)
}

pub(crate) fn matrix_array(matrix: Matrix3<f64>) -> [[f64; 3]; 3] {
    std::array::from_fn(|row| std::array::from_fn(|col| matrix[(row, col)]))
}

pub(crate) fn matrix_from(rows: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|row, col| rows[row][col])
}

pub(crate) fn project(matrix: &Matrix3<f64>, x: f64, y: f64) -> (f64, f64) {
    let den = matrix[(2, 0)] * x + matrix[(2, 1)] * y + matrix[(2, 2)];
    ((matrix[(0, 0)] * x + matrix[(0, 1)] * y + matrix[(0, 2)]) / den,
     (matrix[(1, 0)] * x + matrix[(1, 1)] * y + matrix[(1, 2)]) / den)
}

fn translation(dx: f64, dy: f64) -> Matrix3<f64> {
    Matrix3::new(1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0)
}

fn normalize_homography(m: Matrix3<f64>) -> Matrix3<f64> {
    if m[(2, 2)].abs() < 1e-12 {
        Matrix3::identity()
    } else {
        m / m[(2, 2)]
    }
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

fn optimal_dft_size(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut x = m;
        while x % 2 == 0 { x /= 2; }
        while x % 3 == 0 { x /= 3; }
        while x % 5 == 0 { x /= 5; }
        if x == 1 {
            return m;
        }
        m += 1;
    }
}

pub(crate) fn fft2<T: FftNum + Default>(values: &mut [Complex<T>], width: usize, height: usize, inverse: bool) {
    let mut planner = FftPlanner::new();
    let plan = |planner: &mut FftPlanner<T>, n| {
        if inverse { planner.plan_fft_inverse(n) } else { planner.plan_fft_forward(n) }
    };
    let horizontal = plan(&mut planner, width);
    let mut scratch = vec![Complex::default(); horizontal.get_inplace_scratch_len()];
    values.chunks_exact_mut(width).for_each(|row| horizontal.process_with_scratch(row, &mut scratch));
    let vertical = plan(&mut planner, height);
    scratch.resize(vertical.get_inplace_scratch_len(), Complex::default());
    let mut column = vec![Complex::default(); height];
    for x in 0..width {
        for y in 0..height {
            column[y] = values[y * width + x];
        }
        vertical.process_with_scratch(&mut column, &mut scratch);
        for y in 0..height {
            values[y * width + x] = column[y];
        }
    }
}

fn hanning_1d(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let denom = (n - 1) as f64;
    (0..n).map(|i| {
        0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / denom).cos())
    }).collect()
}

fn phase_correlate(src1: &Plane, src2: &Plane) -> (f64, f64, f64) {
    let (w, h) = (src1.width, src1.height);
    let (nw, nh) = (optimal_dft_size(w), optimal_dft_size(h));
    let wx = hanning_1d(w);
    let wy = hanning_1d(h);
    let mut a = vec![Complex32::default(); nw * nh];
    let mut b = vec![Complex32::default(); nw * nh];
    for y in 0..h {
        let wy_y = wy[y];
        for x in 0..w {
            let win = ((wy_y * wx[x]) as f32).sqrt();
            a[y * nw + x].re = src1.values[y * w + x] * win;
            b[y * nw + x].re = src2.values[y * w + x] * win;
        }
    }
    fft2(&mut a, nw, nh, false);
    fft2(&mut b, nw, nh, false);
    let mut cross: Vec<_> = b.iter().zip(&a).map(|(&f2, &f1)| {
        let p = f2 * f1.conj();
        let pm = (p.re * p.re + p.im * p.im).sqrt();
        (p * pm) / (pm * pm + f32::EPSILON)
    }).collect();
    fft2(&mut cross, nw, nh, true);
    let scale = 1.0 / (nw * nh) as f32;
    let hw = nw / 2;
    let hh = nh / 2;
    let mut corr = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let sy = (y + hh) % nh;
        for x in 0..nw {
            let sx = (x + hw) % nw;
            corr[sy * nw + sx] = cross[y * nw + x].re * scale;
        }
    }
    let peak = corr.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap_or(0);
    let (px, py) = (peak % nw, peak / nw);
    let x0 = px.saturating_sub(2);
    let x1 = (px + 2).min(nw - 1);
    let y0 = py.saturating_sub(2);
    let y1 = (py + 2).min(nh - 1);
    let (mut m00, mut m10, mut m01) = (0.0f64, 0.0f64, 0.0f64);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let v = corr[y * nw + x] as f64;
            m00 += v;
            m10 += v * x as f64;
            m01 += v * y as f64;
        }
    }
    let (cx, cy) = if m00.abs() > 1e-12 {
        (m10 / m00, m01 / m00)
    } else {
        (px as f64, py as f64)
    };
    (cx - nw as f64 / 2.0, cy - nh as f64 / 2.0, m00)
}

fn translation_by_template(reference: &Plane, moving: &Plane) -> (f64, f64, f64) {
    let (w, h) = (reference.width, reference.height);
    let th = ((h as f64 * 0.5).round() as usize).min(h.saturating_sub(1)).max(8);
    let tw = ((w as f64 * 0.5).round() as usize).min(w.saturating_sub(1)).max(8);
    if th < 8 || tw < 8 || th >= h || tw >= w {
        return (0.0, 0.0, 0.0);
    }
    let ty0 = (h - th) / 2;
    let tx0 = (w - tw) / 2;
    let n = (tw * th) as f64;
    let (rw, rh) = (w - tw + 1, h - th + 1);
    let template_row = |y: usize| {
        let start = (ty0 + y) * w + tx0;
        &reference.values[start..start + tw]
    };
    let t_mean = (0..th).flat_map(template_row).map(|&v| f64::from(v)).sum::<f64>() / n;
    let t_var = (0..th).flat_map(template_row).map(|&v| (f64::from(v) - t_mean).powi(2)).sum::<f64>();
    if (t_var / n).sqrt() < 1e-6 {
        return (0.0, 0.0, 0.0);
    }
    let centre = moving.values.iter().map(|&v| f64::from(v)).sum::<f64>() / moving.values.len() as f64;
    let mut spectrum: Vec<_> = moving.values.iter().map(|&v| Complex64::new(f64::from(v) - centre, 0.0)).collect();
    let mut sums = vec![[0.0f64; 2]; (w + 1) * (h + 1)];
    for y in 0..h {
        let mut row = [0.0; 2];
        for x in 0..w {
            let v = spectrum[y * w + x].re;
            row[0] += v;
            row[1] += v * v;
            let above = sums[y * (w + 1) + x + 1];
            sums[(y + 1) * (w + 1) + x + 1] = [above[0] + row[0], above[1] + row[1]];
        }
    }
    let mut template = vec![Complex64::default(); w * h];
    for y in 0..th {
        for (out, &v) in template[y * w..][..tw].iter_mut().zip(template_row(y)) {
            out.re = f64::from(v) - t_mean;
        }
    }
    fft2(&mut spectrum, w, h, false);
    fft2(&mut template, w, h, false);
    spectrum.iter_mut().zip(&template).for_each(|(m, t)| *m *= t.conj());
    fft2(&mut spectrum, w, h, true);
    let total = sums[sums.len() - 1][1];
    let mut res = vec![0.0f64; rw * rh];
    let mut best = f64::NEG_INFINITY;
    let (mut px, mut py) = (0usize, 0usize);
    for oy in 0..rh {
        for ox in 0..rw {
            let [sum, square] = [0, 1].map(|k| {
                let at = |x: usize, y: usize| sums[y * (w + 1) + x][k];
                at(ox + tw, oy + th) - at(ox, oy + th) - at(ox + tw, oy) + at(ox, oy)
            });
            let m_var = (square - sum * sum / n).max(0.0);
            let denom = if m_var > 1e-12 * total { (t_var * m_var).sqrt() } else { 0.0 };
            let val = if denom > 1e-12 { spectrum[oy * w + ox].re / (w * h) as f64 / denom } else { 0.0 };
            res[oy * rw + ox] = val;
            if val > best {
                best = val;
                px = ox;
                py = oy;
            }
        }
    }
    if !best.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let para = |vm1: f64, v0: f64, vp1: f64| {
        let den = vm1 - 2.0 * v0 + vp1;
        if den.abs() < 1e-9 { 0.0 } else { 0.5 * (vm1 - vp1) / den }
    };
    let sx = if px > 0 && px + 1 < rw {
        para(res[py * rw + px - 1], res[py * rw + px], res[py * rw + px + 1])
    } else {
        0.0
    };
    let sy = if py > 0 && py + 1 < rh {
        para(res[(py - 1) * rw + px], res[py * rw + px], res[(py + 1) * rw + px])
    } else {
        0.0
    };
    (-((px as f64 + sx) - tx0 as f64), -((py as f64 + sy) - ty0 as f64), best)
}

fn estimate_translation(reference: &Plane, moving: &Plane) -> (f64, f64) {
    let (dx, dy, resp) = phase_correlate(reference, moving);
    if resp >= 0.1 {
        return (-dx, -dy);
    }
    let (tdx, tdy, peak) = translation_by_template(reference, moving);
    if peak >= 0.05 {
        return (tdx, tdy);
    }
    (0.0, 0.0)
}

fn gaussian_blur_5x5(plane: &Plane) -> Plane {
    let kernel = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];
    let (w, h) = (plane.width, plane.height);
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0f32;
            for (k, &weight) in kernel.iter().enumerate() {
                let xx = reflect101(x as isize + k as isize - 2, w);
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
                let yy = reflect101(y as isize + k as isize - 2, h);
                sum += weight * tmp[yy * w + x];
            }
            out[y * w + x] = sum;
        }
    }
    Plane { width: w, height: h, values: out }
}

fn sobel_3x3(plane: &Plane) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (plane.width, plane.height);
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = reflect101(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = reflect101(y as isize + 1, h) * w;
        for x in 0..w {
            let xm = reflect101(x as isize - 1, w);
            let xp = reflect101(x as isize + 1, w);
            let p = &plane.values;
            gx[y0 + x] = (p[ym + xp] + 2.0 * p[y0 + xp] + p[yp + xp])
                - (p[ym + xm] + 2.0 * p[y0 + xm] + p[yp + xm]);
            gy[y0 + x] = (p[yp + xm] + 2.0 * p[yp + x] + p[yp + xp])
                - (p[ym + xm] + 2.0 * p[ym + x] + p[ym + xp]);
        }
    }
    (gx, gy)
}

fn grad_k1(plane: &Plane) -> (Plane, Plane) {
    let (w, h) = (plane.width, plane.height);
    let mut gx = vec![0.0f32; w * h];
    let mut gy = vec![0.0f32; w * h];
    for y in 0..h {
        let ym = reflect101(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp = reflect101(y as isize + 1, h) * w;
        for x in 0..w {
            let xm = reflect101(x as isize - 1, w);
            let xp = reflect101(x as isize + 1, w);
            gx[y0 + x] = 0.5 * (plane.values[y0 + xp] - plane.values[y0 + xm]);
            gy[y0 + x] = 0.5 * (plane.values[yp + x] - plane.values[ym + x]);
        }
    }
    (
        Plane { width: w, height: h, values: gx },
        Plane { width: w, height: h, values: gy },
    )
}

fn gradient_mask(plane: &Plane) -> Option<Vec<u8>> {
    let (w, h) = (plane.width, plane.height);
    let (gx, gy) = sobel_3x3(plane);
    let mut mag = vec![0.0f32; w * h];
    let mut peak = 0.0f32;
    for i in 0..w * h {
        let m = gx[i].hypot(gy[i]);
        mag[i] = m;
        if m > peak {
            peak = m;
        }
    }
    if peak <= 1e-12 {
        return None;
    }
    let thresh = 0.12 * peak;
    let mut mask = vec![0u8; w * h];
    let mut count = 0usize;
    let (mut ex, mut ey) = (0.0f64, 0.0f64);
    for i in 0..w * h {
        if mag[i] >= thresh {
            mask[i] = 1;
            count += 1;
            ex += gx[i].abs() as f64;
            ey += gy[i].abs() as f64;
        }
    }
    if (count as f64 / (w * h).max(1) as f64) < 0.02 {
        return None;
    }
    if ex.min(ey) < 0.15 * ex.max(ey) {
        return None;
    }
    let mut dilated = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut hit = 0u8;
            'outer: for yy in y0..=y1 {
                for xx in x0..=x1 {
                    if mask[yy * w + xx] != 0 {
                        hit = 255;
                        break 'outer;
                    }
                }
            }
            dilated[y * w + x] = hit;
        }
    }
    Some(dilated)
}

fn sample_bilinear_constant(values: &[f32], w: usize, h: usize, u: f64, v: f64) -> f32 {
    let x0 = u.floor() as isize;
    let y0 = v.floor() as isize;
    let fx = (u - x0 as f64) as f32;
    let fy = (v - y0 as f64) as f32;
    let get = |x: isize, y: isize| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h {
            values[y as usize * w + x as usize]
        } else {
            0.0
        }
    };
    let a = get(x0, y0);
    let b = get(x0 + 1, y0);
    let c = get(x0, y0 + 1);
    let d = get(x0 + 1, y0 + 1);
    let top = a + fx * (b - a);
    let bot = c + fx * (d - c);
    top + fy * (bot - top)
}

fn sample_valid_constant(w: usize, h: usize, u: f64, v: f64) -> f32 {
    let x0 = u.floor() as isize;
    let y0 = v.floor() as isize;
    let fx = (u - x0 as f64) as f32;
    let fy = (v - y0 as f64) as f32;
    let get = |x: isize, y: isize| {
        if x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h { 1.0 } else { 0.0 }
    };
    let a = get(x0, y0);
    let b = get(x0 + 1, y0);
    let c = get(x0, y0 + 1);
    let d = get(x0 + 1, y0 + 1);
    let top = a + fx * (b - a);
    let bot = c + fx * (d - c);
    top + fy * (bot - top)
}

pub(crate) fn render_in_ref_frame(reference: &Plane, moving: &Plane, w_mat: &Matrix3<f64>) -> (Vec<f32>, Vec<f32>) {
    let (w, h) = (reference.width, reference.height);
    let m = normalize_homography(*w_mat);
    let mut aligned = vec![0.0f32; w * h];
    let mut valid = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = project(&m, x as f64, y as f64);
            let idx = y * w + x;
            aligned[idx] = sample_bilinear_constant(&moving.values, moving.width, moving.height, u, v);
            valid[idx] = sample_valid_constant(moving.width, moving.height, u, v);
        }
    }
    (aligned, valid)
}

pub(crate) fn alignment_score(reference: &Plane, aligned: &[f32], valid: &[f32], mask: Option<&[u8]>) -> f64 {
    let n_total = reference.values.len();
    let min_count = 100usize.max((0.05 * n_total as f64) as usize);
    let (mut sum_a, mut sum_b, mut count) = (0.0f64, 0.0f64, 0usize);
    for i in 0..n_total {
        if valid[i] > 0.99 && mask.is_none_or(|m| m[i] > 0) {
            sum_a += reference.values[i] as f64;
            sum_b += aligned[i] as f64;
            count += 1;
        }
    }
    if count < min_count {
        return -1.0;
    }
    let mean_a = sum_a / count as f64;
    let mean_b = sum_b / count as f64;
    let (mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..n_total {
        if valid[i] > 0.99 && mask.is_none_or(|m| m[i] > 0) {
            let a = reference.values[i] as f64 - mean_a;
            let b = aligned[i] as f64 - mean_b;
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
    }
    ab / ((aa * bb).sqrt() + 1e-12)
}

pub(crate) fn alignment_residual_px(reference: &Plane, aligned: &[f32], valid: &[f32]) -> f64 {
    let (w, h) = (reference.width, reference.height);
    let n_total = w * h;
    let min_count = 100usize.max((0.1 * n_total as f64) as usize);
    let (mut sum_a, mut sum_b, mut count) = (0.0f64, 0.0f64, 0usize);
    for i in 0..n_total {
        if valid[i] > 0.99 {
            sum_a += reference.values[i] as f64;
            sum_b += aligned[i] as f64;
            count += 1;
        }
    }
    if count < min_count {
        return (h as f64).hypot(w as f64);
    }
    let mean_a = (sum_a / count as f64) as f32;
    let mean_b = (sum_b / count as f64) as f32;
    let mut a = vec![0.0f32; n_total];
    let mut b = vec![0.0f32; n_total];
    for i in 0..n_total {
        if valid[i] > 0.99 {
            a[i] = reference.values[i] - mean_a;
            b[i] = aligned[i] - mean_b;
        }
    }
    let pa = Plane { width: w, height: h, values: a };
    let pb = Plane { width: w, height: h, values: b };
    let (dx, dy) = estimate_translation(&pa, &pb);
    dx.hypot(dy)
}

fn resize_area_plane(plane: &Plane, scale: f64) -> Plane {
    let nw = ((plane.width as f64 * scale).round() as usize).max(1);
    let nh = ((plane.height as f64 * scale).round() as usize).max(1);
    let sx = plane.width as f64 / nw as f64;
    let sy = plane.height as f64 / nh as f64;
    let mut out = vec![0.0f32; nw * nh];
    for y in 0..nh {
        let y0 = y as f64 * sy;
        let y1 = y0 + sy;
        let iy0 = y0.floor() as usize;
        let iy1 = (y1.ceil() as usize).min(plane.height);
        for x in 0..nw {
            let x0 = x as f64 * sx;
            let x1 = x0 + sx;
            let ix0 = x0.floor() as usize;
            let ix1 = (x1.ceil() as usize).min(plane.width);
            let mut sum = 0.0f64;
            for yy in iy0..iy1 {
                let wy = y1.min(yy as f64 + 1.0) - y0.max(yy as f64);
                for xx in ix0..ix1 {
                    let wx = x1.min(xx as f64 + 1.0) - x0.max(xx as f64);
                    sum += wx * wy * plane.values[yy * plane.width + xx] as f64;
                }
            }
            out[y * nw + x] = (sum / (sx * sy)) as f32;
        }
    }
    Plane { width: nw, height: nh, values: out }
}

fn resize_nearest_mask(mask: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh];
    for y in 0..nh {
        let sy = ((y as f64 * h as f64) / nh as f64).floor() as usize;
        let sy = sy.min(h - 1);
        for x in 0..nw {
            let sx = ((x as f64 * w as f64) / nw as f64).floor() as usize;
            let sx = sx.min(w - 1);
            out[y * nw + x] = mask[sy * w + sx];
        }
    }
    out
}

fn warp_nearest_mask(mask: &[u8], w: usize, h: usize, m: &Matrix3<f64>) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let (u, v) = project(m, x as f64, y as f64);
            let ix = u.round() as isize;
            let iy = v.round() as isize;
            if ix >= 0 && iy >= 0 && (ix as usize) < w && (iy as usize) < h {
                out[y * w + x] = mask[iy as usize * w + ix as usize];
            }
        }
    }
    out
}

fn ecc_solve(
    template: &Plane,
    input: &Plane,
    mut w_mat: Matrix3<f64>,
    is_homography: bool,
    mask: Option<&[u8]>,
    iters: usize,
    eps: f64,
    control: &Control,
) -> Result<Option<Matrix3<f64>>> {
    let t = gaussian_blur_5x5(template);
    let im = gaussian_blur_5x5(input);
    let (mut gx, mut gy) = grad_k1(&im);
    let (w, h) = (t.width, t.height);
    let prepared_mask = mask.map(|mask| {
        let plane = Plane {
            width: w,
            height: h,
            values: mask.iter().map(|&v| if v == 0 { 0.0 } else { 1.0 }).collect(),
        };
        let blurred = gaussian_blur_5x5(&plane);
        let prepared: Vec<u8> = blurred.values.iter().map(|&v| u8::from(v > 0.95)).collect();
        for i in 0..prepared.len() {
            if prepared[i] == 0 {
                gx.values[i] = 0.0;
                gy.values[i] = 0.0;
            }
        }
        prepared
    });
    let dim = if is_homography { 8 } else { 6 };
    let mut last_rho = -1.0f64;

    for it in 0..iters {
        control.check()?;
        let mut valid_idx = Vec::with_capacity(w * h);
        let mut warped = Vec::with_capacity(w * h);
        let mut wgx = Vec::with_capacity(w * h);
        let mut wgy = Vec::with_capacity(w * h);
        let (mut sum_t, mut sum_w) = (0.0f64, 0.0f64);

        for y in 0..h {
            for x in 0..w {
                let (u, v) = project(&w_mat, x as f64, y as f64);
                let ix = u.round() as isize;
                let iy = v.round() as isize;
                let valid = ix >= 0 && iy >= 0 && (ix as usize) < w && (iy as usize) < h
                    && prepared_mask.as_ref().is_none_or(|msk| msk[iy as usize * w + ix as usize] != 0);
                let val = sample_bilinear_constant(&im.values, w, h, u, v) as f64;
                let dx = sample_bilinear_constant(&gx.values, w, h, u, v) as f64;
                let dy = sample_bilinear_constant(&gy.values, w, h, u, v) as f64;
                let tv = t.values[y * w + x] as f64;
                valid_idx.push((x, y, tv, valid));
                warped.push(val);
                wgx.push(dx);
                wgy.push(dy);
                if valid {
                    sum_t += tv;
                    sum_w += val;
                }
            }
        }
        let n = valid_idx.iter().filter(|v| v.3).count();
        if n < 12 {
            return Ok(None);
        }
        let mean_t = sum_t / n as f64;
        let mean_w = sum_w / n as f64;
        let (mut t_norm2, mut w_norm2, mut dot_tw) = (0.0f64, 0.0f64, 0.0f64);
        let mut hessian = SMatrix::<f64, 8, 8>::zeros();
        let mut jt_w = SVector::<f64, 8>::zeros();
        let mut jt_t = SVector::<f64, 8>::zeros();

        for k in 0..valid_idx.len() {
            let (x, y, tv, valid) = valid_idx[k];
            let tz = if valid { tv - mean_t } else { 0.0 };
            let wz = if valid { warped[k] - mean_w } else { warped[k] };
            if valid {
                t_norm2 += tz * tz;
                w_norm2 += wz * wz;
                dot_tw += tz * wz;
            }

            let xf = x as f64;
            let yf = y as f64;
            let dx = wgx[k];
            let dy = wgy[k];
            let mut j = SVector::<f64, 8>::zeros();
            if is_homography {
                let denom = w_mat[(2, 0)] * xf + w_mat[(2, 1)] * yf + 1.0;
                if denom.abs() < 1e-12 {
                    continue;
                }
                let u = (w_mat[(0, 0)] * xf + w_mat[(0, 1)] * yf + w_mat[(0, 2)]) / denom;
                let v = (w_mat[(1, 0)] * xf + w_mat[(1, 1)] * yf + w_mat[(1, 2)]) / denom;
                let inv_d = 1.0 / denom;
                let c = -(dx * u + dy * v) * inv_d;
                j[0] = dx * xf * inv_d;
                j[1] = dx * yf * inv_d;
                j[2] = dx * inv_d;
                j[3] = dy * xf * inv_d;
                j[4] = dy * yf * inv_d;
                j[5] = dy * inv_d;
                j[6] = c * xf;
                j[7] = c * yf;
            } else {
                j[0] = dx * xf;
                j[1] = dx * yf;
                j[2] = dx;
                j[3] = dy * xf;
                j[4] = dy * yf;
                j[5] = dy;
            }
            for a in 0..dim {
                let ja = j[a];
                jt_w[a] += ja * wz;
                jt_t[a] += ja * tz;
                for b in 0..=a {
                    hessian[(a, b)] += ja * j[b];
                }
            }
        }
        if t_norm2 < 1e-24 || w_norm2 < 1e-24 {
            return Ok(None);
        }
        let rho = dot_tw / (t_norm2 * w_norm2).sqrt();
        let converged = it > 0 && (rho - last_rho).abs() < eps;
        last_rho = rho;

        for a in 0..dim {
            for b in 0..a {
                hessian[(b, a)] = hessian[(a, b)];
            }
        }
        if !is_homography {
            hessian[(6, 6)] = 1.0;
            hessian[(7, 7)] = 1.0;
        }
        let lu = hessian.lu();
        let (Some(h_inv_w), Some(h_inv_t)) = (lu.solve(&jt_w), lu.solve(&jt_t)) else {
            return Ok(None);
        };
        let num = w_norm2 - jt_w.dot(&h_inv_w);
        let den = dot_tw - jt_t.dot(&h_inv_w);
        if den <= 1e-12 {
            return Ok(None);
        }
        let lam = num / den;
        if !lam.is_finite() || lam <= 0.0 {
            return Ok(None);
        }
        let dp = h_inv_t * lam - h_inv_w;
        if dp.iter().any(|v| !v.is_finite()) {
            return Ok(None);
        }
        w_mat[(0, 0)] += dp[0];
        w_mat[(0, 1)] += dp[1];
        w_mat[(0, 2)] += dp[2];
        w_mat[(1, 0)] += dp[3];
        w_mat[(1, 1)] += dp[4];
        w_mat[(1, 2)] += dp[5];
        if is_homography {
            w_mat[(2, 0)] += dp[6];
            w_mat[(2, 1)] += dp[7];
        }
        if converged {
            break;
        }
    }
    Ok(Some(normalize_homography(w_mat)))
}

fn ecc_warp(
    reference: &Plane,
    moving: &Plane,
    init: Matrix3<f64>,
    is_homography: bool,
    scale: f64,
    mask: Option<&[u8]>,
    iters: usize,
    eps: f64,
    control: &Control,
) -> Result<Option<Matrix3<f64>>> {
    let scaled = (scale - 1.0).abs() > 1e-9;
    let (r_buf, m_buf, mask_buf);
    let (r, m, working_mask, start) = if scaled {
        r_buf = resize_area_plane(reference, scale);
        m_buf = resize_area_plane(moving, scale);
        mask_buf = mask.map(|msk| resize_nearest_mask(msk, moving.width, moving.height, m_buf.width, m_buf.height));
        let s = Matrix3::new(scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 1.0);
        let sin = Matrix3::new(1.0 / scale, 0.0, 0.0, 0.0, 1.0 / scale, 0.0, 0.0, 0.0, 1.0);
        let mut st = normalize_homography(s * normalize_homography(init) * sin);
        if !is_homography {
            st[(2, 0)] = 0.0;
            st[(2, 1)] = 0.0;
            st[(2, 2)] = 1.0;
        }
        (&r_buf, &m_buf, mask_buf.as_deref(), st)
    } else {
        let mut st = normalize_homography(init);
        if !is_homography {
            st[(2, 0)] = 0.0;
            st[(2, 1)] = 0.0;
            st[(2, 2)] = 1.0;
        }
        (reference, moving, mask, st)
    };
    let solved = ecc_solve(r, m, start, is_homography, working_mask, iters, eps, control)?;
    Ok(solved.map(|w| {
        if scaled {
            let s = Matrix3::new(scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, 1.0);
            let sin = Matrix3::new(1.0 / scale, 0.0, 0.0, 0.0, 1.0 / scale, 0.0, 0.0, 0.0, 1.0);
            normalize_homography(sin * w * s)
        } else {
            normalize_homography(w)
        }
    }))
}

fn corner_perspective_px(w_mat: &Matrix3<f64>, width: usize, height: usize) -> f64 {
    let w = normalize_homography(*w_mat);
    let mut a = w;
    a[(2, 0)] = 0.0;
    a[(2, 1)] = 0.0;
    let corners = [
        (0.0, 0.0),
        ((width - 1) as f64, 0.0),
        (0.0, (height - 1) as f64),
        ((width - 1) as f64, (height - 1) as f64),
    ];
    corners.into_iter().map(|(x, y)| {
        let (ax, ay) = project(&a, x, y);
        let (wx, wy) = project(&w, x, y);
        (ax - wx).hypot(ay - wy)
    }).fold(0.0f64, f64::max)
}

fn estimate_homography(
    reference: &Plane,
    moving: &Plane,
    seed: (f64, f64),
    edge_weighted: bool,
    prefer_affine: bool,
    ref_mask: Option<&[u8]>,
    control: &Control,
) -> Result<Matrix3<f64>> {
    let (dx, dy) = (-seed.0, -seed.1);
    let w_t = translation(dx, dy);
    let mut mask = if edge_weighted { gradient_mask(moving) } else { None };
    if let (Some(m), Some(rm)) = (mask.as_mut(), ref_mask) {
        let shifted = warp_nearest_mask(rm, moving.width, moving.height, &w_t);
        for (dst, src) in m.iter_mut().zip(shifted) {
            *dst |= src;
        }
    }
    let mask_ref = mask.as_deref();
    let score = |w: &Matrix3<f64>| {
        let (aligned, valid) = render_in_ref_frame(reference, moving, w);
        alignment_score(reference, &aligned, &valid, mask_ref)
    };
    let (iters, eps, low) = (100usize, 1e-6, 0.5);
    let mut best = w_t;
    let mut best_score = score(&w_t);

    let mut a_cands = Vec::new();
    if let Some(a_low) = ecc_warp(reference, moving, w_t, false, low, mask_ref, iters, eps, control)? {
        let a_ref = ecc_warp(reference, moving, a_low, false, 1.0, mask_ref, iters, eps, control)?;
        a_cands.push(a_ref.unwrap_or(a_low));
    }
    if let Some(a_full) = ecc_warp(reference, moving, w_t, false, 1.0, mask_ref, iters, eps, control)? {
        a_cands.push(a_full);
    }
    let a = a_cands.into_iter().map(|c| { let s = score(&c); (c, s) })
        .max_by(|x, y| x.1.total_cmp(&y.1));

    let warm_homography = reference.width.min(reference.height) >= 1024;
    let mut h_cands = Vec::new();
    if warm_homography {
        if let Some((a_mat, a_score)) = a {
            if a_score > best_score {
                best = a_mat;
                best_score = a_score;
            }
        }
        let init_h = a.map(|(m, _)| m).unwrap_or(w_t);
        let h_warm = ecc_warp(reference, moving, init_h, true, 1.0, mask_ref, iters, eps, control)?;
        let need_fallback = match h_warm {
            Some(hw) => {
                h_cands.push(hw);
                score(&hw) < best_score - 0.05
            }
            None => true,
        };
        if need_fallback {
            if let Some(h_full) = ecc_warp(reference, moving, w_t, true, 1.0, mask_ref, iters, eps, control)? {
                h_cands.push(h_full);
            }
        }
    } else {
        if let Some(h_low) = ecc_warp(reference, moving, w_t, true, low, mask_ref, iters, eps, control)? {
            if score(&h_low) > best_score - 0.05 {
                let h_ref = ecc_warp(reference, moving, h_low, true, 1.0, mask_ref, iters, eps, control)?;
                h_cands.push(h_ref.unwrap_or(h_low));
            }
        }
        if let Some(h_full) = ecc_warp(reference, moving, w_t, true, 1.0, mask_ref, iters, eps, control)? {
            h_cands.push(h_full);
        }
    }
    let h = h_cands.into_iter().map(|c| { let s = score(&c); (c, s) })
        .max_by(|x, y| x.1.total_cmp(&y.1));

    for cand in [a, h].into_iter().flatten() {
        if cand.1 > best_score {
            best = cand.0;
            best_score = cand.1;
        }
    }
    let preferred = match (a, h) {
        (Some((a_mat, a_score)), Some((h_mat, h_score))) if prefer_affine => {
            let dev = corner_perspective_px(&h_mat, reference.width, reference.height);
            if dev > 0.5 && (h_score - a_score) > 0.002 {
                (h_mat, h_score)
            } else {
                (a_mat, a_score)
            }
        }
        (_, Some(hm)) => hm,
        (Some(am), None) => am,
        (None, None) => (w_t, score(&w_t)),
    };
    let chosen = if preferred.1 < best_score { best } else { preferred.0 };
    Ok(normalize_homography(chosen))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_pose_recovers_from_wrong_period_without_replacing_a_good_pose() {
        let make = |dx: f64, dy: f64| Plane {
            width: 68,
            height: 64,
            values: (0..64).flat_map(|y| (0..68).map(move |x| {
                let x = x as f64 + dx;
                let y = y as f64 + dy;
                let envelope = (-(x - 22.0).powi(2) / 55.0 - (y - 36.0).powi(2) / 61.0).exp();
                (0.4 + 0.16*(1.5*x + 0.29*y).cos()
                    + 0.11*(0.31*x - 1.34*y).sin() + 0.08*envelope) as f32
            })).collect(),
        };
        let a = make(0.0, 0.0);
        let b = make(0.67, -0.36);
        let kernel = gaussian(4.0);
        let coarse_a = a.smooth(&kernel);
        let coarse_b = b.smooth(&kernel);
        let good = translation(-0.67, 0.36);
        let wrong = translation(-0.67 + 2.0 * std::f64::consts::PI / 1.5, 0.36);
        let control = Control::default();
        let recovery = |current| recover_small_translation(&a, &b, &coarse_a, &coarse_b, current, &control).unwrap();
        let recovered = recovery(&wrong).expect("local pose should beat the wrong period");
        assert!((recovered[(0, 2)] + 0.67).hypot(recovered[(1, 2)] - 0.36) < 0.2);
        assert!(recovery(&good).is_none());
    }

    #[test]
    fn masked_ecc_steps_match_opencv_5() {
        let make = |dx:f64,dy:f64| Plane { width:64, height:52, values:(0..52).flat_map(|y| (0..64).map(move |x| {
            let (x,y)=(x as f64+dx,y as f64+dy);
            (0.4+0.1*(x*0.22+y*0.13).sin()+0.07*(y*0.38-x*0.31).cos()+0.04*(x*0.7).sin()*(y*0.5).cos()) as f32
        })).collect() };
        let mask: Vec<u8> = (0..52).flat_map(|y| (0..64).map(move |x| if (5..47).contains(&y) && (6..58).contains(&x) { 255 } else { 0 })).collect();
        let m = ecc_solve(&make(0.0,0.0), &make(0.5,-0.3), translation(-0.4,0.2), true, Some(&mask), 1, 1e-6, &Control::default()).unwrap().unwrap();
        let expected = [
            [0.950680673122406, -0.0014566966565325856, 0.10844948887825012],
            [-0.02095870114862919, 0.9752606153488159, 0.8441380858421326],
            [-0.0008102664723992348, -0.00011413477477617562, 1.0],
        ];
        for y in 0..3 {
            for x in 0..3 {
                assert!((m[(y,x)] - expected[y][x]).abs() < 5e-5, "{}", m[(y,x)] - expected[y][x]);
            }
        }
        let m5 = ecc_solve(&make(0.0,0.0), &make(0.5,-0.3), translation(-0.4,0.2), true, Some(&mask), 5, 1e-6, &Control::default()).unwrap().unwrap();
        let expected5 = [
            [1.0283644199371338, -0.008868057280778885, -0.9100545644760132],
            [0.018665067851543427, 1.0030661821365356, -0.1981896162033081],
            [0.00027444647275842726, -0.00006817042594775558, 1.0],
        ];
        for y in 0..3 {
            for x in 0..3 {
                assert!((m5[(y,x)] - expected5[y][x]).abs() < 5e-4, "{}", m5[(y,x)] - expected5[y][x]);
            }
        }
    }

    #[test]
    fn first_ecc_homography_step_matches_opencv_5() {
        let make = |dx:f64,dy:f64| Plane { width:64, height:52, values:(0..52).flat_map(|y| (0..64).map(move |x| {
            let (x,y)=(x as f64+dx,y as f64+dy);
            (0.4+0.1*(x*0.22+y*0.13).sin()+0.07*(y*0.38-x*0.31).cos()+0.04*(x*0.7).sin()*(y*0.5).cos()) as f32
        })).collect() };
        let a=make(0.0,0.0);
        let b=make(0.5,-0.3);
        let m=ecc_solve(&a,&b,translation(-0.4,0.2),true,None,1,1e-6,&Control::default()).unwrap().unwrap();
        let expected = [
            [1.0016978979110718, -0.006511894520372152, -0.4628627896308899],
            [0.002126118866726756, 0.9955859184265137, 0.2666788399219513],
            [0.00007866710802773014, -0.0001923191884998232, 1.0],
        ];
        for y in 0..3 {
            for x in 0..3 {
                assert!((m[(y,x)] - expected[y][x]).abs() < 5e-6);
            }
        }
        let edge = ecc_solve(&a,&b,translation(-0.75,0.7),true,None,1,1e-6,&Control::default()).unwrap().unwrap();
        let expected_edge = [
            [1.000838279724121, 0.002484312979504466, -0.5133429765701294],
            [-0.00028703708085231483, 1.003390908241272, 0.283098965883255],
            [0.0000005558460998145165, 0.0000836338585941121, 1.0],
        ];
        for y in 0..3 {
            for x in 0..3 {
                assert!((edge[(y,x)] - expected_edge[y][x]).abs() < 5e-6);
            }
        }
    }

    #[test]
    fn hanning_window_matches_opencv_float_construction() {
        let x = hanning_1d(6);
        let y = hanning_1d(7);
        assert_eq!(((x[1] * y[1]) as f32).sqrt(), 0.29389262199401855f32);
        assert_eq!(((x[2] * y[2]) as f32).sqrt(), 0.8236390948295593f32);
        assert_eq!(((x[2] * y[3]) as f32).sqrt(), 0.9510564804077148f32);
    }

    #[test]
    fn bilinear_sampling_matches_opencv_5_fractional_positions() {
        let values = (0..36).map(|i| (i*i) as f32).collect::<Vec<_>>();
        assert!((sample_bilinear_constant(&values, 6, 6, 3.174, 2.421) - 322.20905).abs() < 1e-4);
        assert!((sample_bilinear_constant(&values, 6, 6, 0.174, 0.421) - 16.209047).abs() < 1e-4);
    }

    #[test]
    fn homography_on_large_textured_translation() {
        let (width, height) = (192, 160);
        let scene = |x: f64, y: f64| {
            (0.45 + 0.11 * (x * 0.27 + y * 0.11).sin()
                + 0.08 * (y * 0.33 - x * 0.17).cos()
                + 0.06 * (x * 0.71).sin() * (y * 0.49).cos()
                + 0.15 * (-((x - 68.0).powi(2) + (y - 79.0).powi(2)) / 300.0).exp()) as f32
        };
        let make = |dx: f64, dy: f64| Plane {
            width, height,
            values: (0..height).flat_map(|y| (0..width).map(move |x| scene(x as f64 + dx, y as f64 + dy))).collect(),
        };
        let frames = [make(0.0, 0.0), make(0.7, -0.45)];
        let result = register_planes(&frames, &AlignmentOptions {
            mode: Registration::Homography, reference_index: Some(0),
        }, &Control::default()).unwrap();
        let matrix = matrix_from(result.frames[1].matrix);
        let (x, y) = (95.5, 79.5);
        let (u, v) = project(&matrix, x, y);
        let error = (u - x + 0.7).hypot(v - y - 0.45);
        eprintln!("large ROI center error {error:.6} px, ZNCC {:.6}", result.frames[1].zncc);
        assert!(error < 0.12);
        assert!(result.frames[1].zncc > 0.99);
    }

    #[test]
    fn template_search_matches_the_direct_sum() {
        for (seed, (w, h), shift) in [(3u32, (37, 29), (2, -3)), (7, (48, 40), (-5, 4)), (11, (33, 46), (0, 0))] {
            let scene = |x: isize, y: isize| {
                let mixed = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263) ^ seed;
                0.3 + 0.1 * (0.31 * x as f32).sin() + 0.02 * ((mixed ^ (mixed >> 13)).wrapping_mul(1_274_126_177) >> 16) as f32 / 65536.0
            };
            let plane = |dx: isize, dy: isize| Plane {
                width: w, height: h,
                values: (0..w * h).map(|i| scene((i % w) as isize + dx, (i / w) as isize + dy)).collect(),
            };
            let (reference, moving) = (plane(0, 0), plane(shift.0, shift.1));
            let (fast, direct) = (translation_by_template(&reference, &moving), translation_by_direct_search(&reference, &moving));
            for (a, b) in [(fast.0, direct.0), (fast.1, direct.1), (fast.2, direct.2)] {
                assert!((a - b).abs() < 1e-8, "{fast:?} {direct:?}");
            }
        }
    }

    fn translation_by_direct_search(reference: &Plane, moving: &Plane) -> (f64, f64, f64) {
        let (w, h) = (reference.width, reference.height);
        let th = ((h as f64 * 0.5).round() as usize).min(h.saturating_sub(1)).max(8);
        let tw = ((w as f64 * 0.5).round() as usize).min(w.saturating_sub(1)).max(8);
        if th < 8 || tw < 8 || th >= h || tw >= w {
            return (0.0, 0.0, 0.0);
        }
        let ty0 = (h - th) / 2;
        let tx0 = (w - tw) / 2;
        let n = (tw * th) as f64;
        let mut t_sum = 0.0;
        for y in 0..th {
            for x in 0..tw {
                t_sum += reference.values[(ty0 + y) * w + (tx0 + x)] as f64;
            }
        }
        let t_mean = t_sum / n;
        let mut t_var = 0.0;
        for y in 0..th {
            for x in 0..tw {
                let d = reference.values[(ty0 + y) * w + (tx0 + x)] as f64 - t_mean;
                t_var += d * d;
            }
        }
        if (t_var / n).sqrt() < 1e-6 {
            return (0.0, 0.0, 0.0);
        }
        let rw = w - tw + 1;
        let rh = h - th + 1;
        let mut res = vec![0.0f64; rw * rh];
        let mut best = f64::NEG_INFINITY;
        let (mut px, mut py) = (0usize, 0usize);
        for oy in 0..rh {
            for ox in 0..rw {
                let mut m_sum = 0.0;
                for y in 0..th {
                    for x in 0..tw {
                        m_sum += moving.values[(oy + y) * w + (ox + x)] as f64;
                    }
                }
                let m_mean = m_sum / n;
                let (mut num, mut m_var) = (0.0, 0.0);
                for y in 0..th {
                    for x in 0..tw {
                        let td = reference.values[(ty0 + y) * w + (tx0 + x)] as f64 - t_mean;
                        let md = moving.values[(oy + y) * w + (ox + x)] as f64 - m_mean;
                        num += td * md;
                        m_var += md * md;
                    }
                }
                let denom = (t_var * m_var).sqrt();
                let val = if denom > 1e-12 { num / denom } else { 0.0 };
                res[oy * rw + ox] = val;
                if val > best {
                    best = val;
                    px = ox;
                    py = oy;
                }
            }
        }
        if !best.is_finite() {
            return (0.0, 0.0, 0.0);
        }
        let para = |vm1: f64, v0: f64, vp1: f64| {
            let den = vm1 - 2.0 * v0 + vp1;
            if den.abs() < 1e-9 { 0.0 } else { 0.5 * (vm1 - vp1) / den }
        };
        let sx = if px > 0 && px + 1 < rw {
            para(res[py * rw + px - 1], res[py * rw + px], res[py * rw + px + 1])
        } else {
            0.0
        };
        let sy = if py > 0 && py + 1 < rh {
            para(res[(py - 1) * rw + px], res[py * rw + px], res[(py + 1) * rw + px])
        } else {
            0.0
        };
        (-((px as f64 + sx) - tx0 as f64), -((py as f64 + sy) - ty0 as f64), best)
    }
}
