use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::{
    Control, Result, RgbImage, Stage,
    alignment::{Plane, gaussian, project},
    raw::{RawFrame, transform_colour, luma},
};

use super::{Grid, Solver, fusion::{Motion, Pose, median, motion_weight}};

#[derive(Clone, Copy, Debug)]
pub(super) struct Noise {
    pub read: f32,
    pub shot: f32,
    pub sigma: f32,
}

impl Noise {
    pub fn variance(self, prediction: f32) -> f32 {
        (self.read + self.shot * prediction.clamp(0.0, 1.0))
            .clamp((0.75 * self.sigma).powi(2), (1.5 * self.sigma).powi(2))
    }
}

pub(super) fn noise(frame: &RawFrame, fallback: f32) -> Noise {
    let (w, h) = (frame.roi.width as usize, frame.roi.height as usize);
    let mut bins = [const { Vec::new() }; 12];
    let mut levels = [const { Vec::new() }; 12];
    if frame.cfa.is_bayer() && w >= 6 && h >= 6 {
        let step = w.max(h).div_ceil(240) | 1;
        for y in (0..h - 2).step_by(step) {
            for x in (0..w - 2).step_by(step) {
                let c = frame.cfa.channel(x, y);
                if c != 1 { continue; }
                let i = y * w + x;
                let a = frame.mosaic[i];
                let b = frame.mosaic[i + 2];
                let d = frame.mosaic[i + 2 * w];
                let e = frame.mosaic[i + 2 * w + 2];
                let level = (a + b + d + e) * 0.25;
                let bin = (level.clamp(0.0, 0.9999) * 12.0) as usize;
                bins[bin].push((a - b - d + e).abs());
                levels[bin].push(level);
            }
        }
    }
    let pairs: Vec<_> = bins.iter_mut().zip(&mut levels).filter_map(|(samples, levels)| {
        (samples.len() >= 24).then(|| (median(levels), (median(samples) / (2.0 * 0.67449)).powi(2)))
    }).collect();
    let fallback = fallback.clamp(0.001, 0.025);
    let average = |f: fn((f32, f32)) -> f32| pairs.iter().copied().map(f).sum::<f32>() / pairs.len().max(1) as f32;
    let level = average(|p| p.0);
    let variance = average(|p| p.1);
    let xx = pairs.iter().map(|p| (p.0 - level).powi(2)).sum::<f32>();
    let xy = pairs.iter().map(|p| (p.0 - level) * (p.1 - variance)).sum::<f32>();
    let shot = if xx > 0.0001 { (xy / xx).clamp(0.0, 0.02) } else { 0.0 };
    let read = if pairs.is_empty() { fallback * fallback }
        else { (variance - shot * level).clamp(fallback.powi(2) * 0.25, 0.0025) };
    let sigma = (read + shot * level).sqrt().clamp(0.001, 0.045);
    Noise { read, shot, sigma }
}

#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(super) struct Observation {
    pub base: u32,
    pub flags: u32,
    pub fx: f32,
    pub fy: f32,
    pub value: f32,
    pub weight: f32,
    pub threshold: f32,
    pub source: u32,
}

impl Observation {
    fn predict_rgb(self, blurred: &[f32], stride: usize, to_camera: &[[f32; 3]; 3]) -> f32 {
        let channel = self.base as usize % 3;
        (0..3).map(|c| to_camera[channel][c]
            * Observation { base: self.base - channel as u32 + c as u32, ..self }.predict(blurred, stride)).sum()
    }

    fn taps(self) -> [f32; 4] {
        [(1.0 - self.fx) * (1.0 - self.fy), self.fx * (1.0 - self.fy), (1.0 - self.fx) * self.fy, self.fx * self.fy]
    }

    pub fn predict(self, blurred: &[f32], stride: usize) -> f32 {
        let i = self.base as usize;
        let [w00, w10, w01, w11] = self.taps();
        w00 * blurred[i] + w10 * blurred[i + 3] + w01 * blurred[i + stride] + w11 * blurred[i + stride + 3]
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
#[cfg_attr(feature = "gpu", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub(super) struct Entry {
    pub sample: u32,
    pub weight: f32,
}

pub(super) struct Model {
    pub grid: Grid,
    pub observations: Vec<Observation>,
    pub frame_ranges: Vec<std::ops::Range<usize>>,
    pub row_offsets: Vec<u32>,
    pub entries: Vec<Entry>,
    pub kernel: Vec<f32>,
    pub inverse_diagonal: Vec<f32>,
    pub solver: Solver,
    pub noise: Noise,
    pub regularization: [f32; 4],
    pub white: [f32; 3],
    pub to_rgb: [[f32; 3]; 3],
    pub to_camera: [[f32; 3]; 3],
    effective_frames: f32,
}

pub(super) struct Samples<'a> {
    pub frames: &'a [RawFrame],
    pub rgb: &'a [Option<RgbImage>],
    pub poses: &'a [Pose],
    pub motion: Option<&'a Motion>,
    pub fine_weights: Option<&'a [Plane]>,
    pub reference: usize,
    pub origin: [usize; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    pub lens: f32,
    pub luma: f32,
    pub chroma: f32,
    pub checker: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self { lens: 0.32, luma: 0.055, chroma: 0.045, checker: 0.12 }
    }
}

fn kernel(grid: Grid, precise: bool, settings: Settings) -> Vec<f32> {
    gaussian(if precise {
        ((grid.ratio.powi(2) / 12.0 + (f64::from(settings.lens) * grid.ratio).powi(2)) - 1.0 / 6.0).max(0.01).sqrt()
    } else {
        0.289 * grid.ratio
    })
}

impl Model {
    pub fn build(
        grid: Grid,
        samples: Samples<'_>,
        solver: Solver,
        initial: &RgbImage,
        noise: Noise,
        settings: Settings,
        control: &Control,
    ) -> Result<Self> {
        let precise = solver == Solver::PreciseMap;
        let kernel = kernel(grid, precise, settings);
        let (to_rgb, to_camera) = if precise { colour_pair(samples.frames[samples.reference].metadata.camera_to_rgb) }
            else { (IDENTITY, IDENTITY) };
        let blurred = blur_rgb(initial.pixels.as_flattened(), grid, &kernel, false);
        let white = if precise { samples.frames[samples.reference].metadata.white_balance[..3].try_into().unwrap_or([1.0; 3]) }
            else { [1.0; 3] };
        let mut observations = Vec::new();
        let mut frame_ranges = Vec::with_capacity(samples.frames.len());
        let stride = grid.width * 3;
        for (index, (frame, pose)) in samples.frames.iter().zip(samples.poses).enumerate() {
            control.check()?;
            let start = observations.len();
            if pose.used && grid.width >= 2 && grid.height >= 2 {
                let w = frame.roi.width as usize;
                let h = frame.roi.height as usize;
                let source_rgb = !precise || frame.cfa.is_rgb();
                let mono = !source_rgb && frame.cfa.channels.len() == 1;
                let per_pixel = if source_rgb || mono { 3 } else { 1 };
                let rows: Vec<_> = (0..h).into_par_iter().map(|y| {
                    control.check()?;
                    let mut row = Vec::with_capacity(w * per_pixel);
                    for x in 0..w {
                        let source = y * w + x;
                        let (u, v) = project(&pose.to_reference, x as f64, y as f64);
                        let (hx, hy) = grid.to_hr(u, v);
                        let (hx, hy) = (hx - samples.origin[0] as f64, hy - samples.origin[1] as f64);
                        if !hx.is_finite() || !hy.is_finite() || hx < 0.0 || hy < 0.0
                            || hx >= (grid.width - 1) as f64 || hy >= (grid.height - 1) as f64
                        {
                            continue;
                        }
                        let ix = hx.floor() as usize;
                        let iy = hy.floor() as usize;
                        let robust = motion_weight(samples.motion, index, u, v);
                        let fine = samples.fine_weights.map_or(1.0, |weights| weights[index].values[source]);
                        let frame_weight = pose.weight * robust * fine;
                        let channels = if per_pixel == 1 {
                            let ch = frame.cfa.channel(x, y);
                            ch..ch + 1
                        } else { 0..3 };
                        for c in channels {
                            let (value, saturated) = if !precise {
                                let Some(image) = &samples.rgb[index] else { continue };
                                let value = image.pixels[source][c];
                                (value, value >= 0.995 * frame.metadata.white_balance[c])
                            } else {
                                let k = if frame.cfa.is_rgb() { source * 3 + c } else { source };
                                let site = if mono { 1 } else { c };
                                (frame.measurement(k, site), frame.saturation.get(k).copied().unwrap_or(false))
                            };
                            let mut obs = Observation {
                                base: (iy * stride + ix * 3 + c) as u32,
                                flags: u32::from(saturated),
                                fx: (hx - ix as f64) as f32,
                                fy: (hy - iy as f64) as f32,
                                value: (value - pose.offset) / pose.gain,
                                weight: frame_weight,
                                threshold: 0.0,
                                source: source as u32,
                            };
                            if precise {
                                let variance = noise.variance(obs.predict(&blurred, stride));
                                obs.weight *= noise.sigma.powi(2) / variance;
                                obs.threshold = 3.0 * variance.sqrt();
                            }
                            row.push(obs);
                        }
                    }
                    Ok(row)
                }).collect::<Result<Vec<_>>>()?;
                observations.extend(rows.into_iter().flatten());
            }
            frame_ranges.push(start..observations.len());
        }
        let (row_offsets, entries) = transpose(&observations, grid);
        control.check()?;
        let mut model = Self {
            grid, observations, frame_ranges, row_offsets, entries, kernel, inverse_diagonal: Vec::new(), solver, noise,
            regularization: [0.0; 4], white, to_rgb, to_camera,
            effective_frames: samples.poses.iter().map(|p| p.weight).sum::<f32>() / grid.ratio.powi(2) as f32,
        };
        model.configure(settings);
        Ok(model)
    }

    pub fn configure(&mut self, settings: Settings) {
        let precise = self.solver == Solver::PreciseMap;
        self.kernel = kernel(self.grid, precise, settings);
        let norm: Vec<_> = self.row_offsets.par_windows(2).map(|offsets| {
            self.entries[offsets[0] as usize..offsets[1] as usize].iter()
                .map(|entry| entry.weight * self.observations[entry.sample as usize].weight).sum::<f32>()
        }).collect();
        let (noise, n_eff) = (self.noise, self.effective_frames);
        let tau = (3.0 * noise.sigma).max(0.015);
        let eps = (0.5 * noise.sigma).max(0.0005);
        self.regularization = [settings.luma * 0.02f32.powf(0.2) * n_eff.max(0.25).sqrt() * noise.sigma,
            settings.chroma * n_eff, settings.checker * n_eff, tau];
        let curvature = if precise { prior_curvature(self.regularization, eps) } else { [0.0; 3] };
        self.inverse_diagonal = blur_rgb(&norm, self.grid, &self.kernel, true);
        let to_camera = self.to_camera;
        self.inverse_diagonal.par_chunks_mut(3).for_each(|pixel| {
            let data = data_curvature([pixel[0], pixel[1], pixel[2]], &to_camera);
            for c in 0..3 {
                pixel[c] = 1.0 / (data[c] + curvature[c]).max(if precise { 0.12 } else { 0.08 });
            }
        });
    }

    pub fn solve_camera(&self, mut image: RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage> {
        transform_colour(&mut image.pixels, self.to_rgb);
        let mut image = self.solve_cpu(image, bounds, iterations, control)?;
        transform_colour(&mut image.pixels, self.to_camera);
        Ok(image)
    }

    pub fn relaxation(&self) -> f32 {
        if self.solver == Solver::PreciseMap { 1.0 } else { 0.55 }
    }

    pub fn solve_cpu(&self, mut image: RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage> {
        let count = self.grid.pixels() * 3;
        let mut current = image.pixels.as_flattened().to_vec();
        let mut next = vec![0.0; count];
        let mut a = vec![0.0; count];
        let mut b = vec![0.0; count];
        let mut residuals = vec![0.0; self.observations.len()];
        let width = self.grid.width * 3;
        let is_map = self.solver == Solver::PreciseMap;
        let epsilon = (0.5 * self.noise.sigma).max(0.0005);
        let update = self.relaxation();
        let max_step = if is_map { 0.12 } else { 0.10 };
        for iteration in 0..iterations {
            control.report(Stage::Solve, iteration as f32 / iterations as f32)?;
            convolution(&current, &mut a, self.grid, &self.kernel, Axis::Horizontal, false);
            convolution(&a, &mut b, self.grid, &self.kernel, Axis::Vertical, false);
            residuals.par_iter_mut().zip(&self.observations).for_each(|(out, &obs)| {
                let mut residual = obs.predict_rgb(&b, width, &self.to_camera) - obs.value;
                if obs.flags != 0 {
                    residual = residual.min(0.0);
                }
                if is_map {
                    residual /= (1.0 + (residual / obs.threshold).powi(2)).sqrt();
                }
                *out = residual * obs.weight;
            });
            a.par_iter_mut().zip(self.row_offsets.par_windows(2)).for_each(|(out, offsets)| {
                *out = self.entries[offsets[0] as usize..offsets[1] as usize].iter()
                    .map(|entry| entry.weight * residuals[entry.sample as usize]).sum();
            });
            convolution(&a, &mut b, self.grid, &self.kernel, Axis::Vertical, true);
            convolution(&b, &mut a, self.grid, &self.kernel, Axis::Horizontal, true);
            next.par_chunks_mut(3).enumerate().for_each(|(i, out)| {
                let gradient = if is_map { prior(&current, &bounds.anchor, i, self.grid, epsilon, self.regularization) } else { [0.0; 3] };
                for c in 0..3 {
                    let j = i * 3 + c;
                    let data = (0..3).map(|k| self.to_camera[k][c] * a[i * 3 + k]).sum::<f32>();
                    let step = (update * (data + gradient[c]) * self.inverse_diagonal[j]).clamp(-max_step, max_step);
                    out[c] = (current[j] - step).clamp(bounds.lower[j], bounds.upper[j]);
                }
            });
            std::mem::swap(&mut current, &mut next);
        }
        image.pixels.as_flattened_mut().copy_from_slice(&current);
        control.report(Stage::Solve, 1.0)?;
        Ok(image)
    }
}

fn transpose(observations: &[Observation], grid: Grid) -> (Vec<u32>, Vec<Entry>) {
    let stride = grid.width * 3;
    let bands = [0, 3, stride, stride + 3];
    let mut offsets = vec![0u32; grid.pixels() * 3 + 1];
    for &obs in observations {
        for (offset, weight) in bands.into_iter().zip(obs.taps()) {
            if weight > 0.0 {
                offsets[obs.base as usize + offset + 1] += 1;
            }
        }
    }
    for i in 1..offsets.len() {
        offsets[i] += offsets[i - 1];
    }
    let mut entries = vec![Entry { sample: 0, weight: 0.0 }; offsets[offsets.len() - 1] as usize];
    let mut next = offsets.clone();
    for (sample, &obs) in observations.iter().enumerate() {
        for (offset, weight) in bands.into_iter().zip(obs.taps()) {
            if weight > 0.0 {
                let i = obs.base as usize + offset;
                entries[next[i] as usize] = Entry { sample: sample as u32, weight };
                next[i] += 1;
            }
        }
    }
    (offsets, entries)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis { Horizontal, Vertical }

fn convolution(input: &[f32], output: &mut [f32], grid: Grid, kernel: &[f32], axis: Axis, adjoint: bool) {
    let radius = kernel.len() as i32 / 2;
    let width = grid.width * 3;
    let (step, length) = if axis == Axis::Horizontal { (3, grid.width) } else { (width, grid.height) };
    output.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        for (x, value) in row.iter_mut().enumerate() {
            let i = y * width + x;
            let p = if axis == Axis::Horizontal { x / 3 } else { y };
            let base = i - p * step;
            let p = p as i32;
            let last = length as i32 - 1;
            let mut sum = 0.0;
            for (j, &weight) in kernel.iter().enumerate() {
                let offset = j as i32 - radius;
                if !adjoint {
                    sum += weight * input[base + (p + offset).clamp(0, last) as usize * step];
                } else {
                    let first = if p == 0 { 0 } else { (p - offset).max(0) };
                    let end = if p == last { last } else { (p - offset).min(last) };
                    for k in first..=end {
                        sum += weight * input[base + k as usize * step];
                    }
                }
            }
            *value = sum;
        }
    });
}

pub(super) fn blur_rgb(input: &[f32], grid: Grid, kernel: &[f32], adjoint: bool) -> Vec<f32> {
    let mut temp = vec![0.0; input.len()];
    let mut output = vec![0.0; input.len()];
    let (a, b) = if adjoint { (Axis::Vertical, Axis::Horizontal) } else { (Axis::Horizontal, Axis::Vertical) };
    convolution(input, &mut temp, grid, kernel, a, adjoint);
    convolution(&temp, &mut output, grid, kernel, b, adjoint);
    output
}

#[derive(Clone)]
pub(super) struct Bounds {
    pub lower: Vec<f32>,
    pub upper: Vec<f32>,
    pub anchor: Vec<f32>,
}

impl Bounds {
    pub fn new(initial: &RgbImage, reference: &RgbImage, motion: Option<&Motion>, final_pass: bool, model: &Model) -> Self {
        let grid = model.grid;
        let (mut initial, mut reference) = (initial.clone(), reference.clone());
        transform_colour(&mut initial.pixels, model.to_rgb);
        transform_colour(&mut reference.pixels, model.to_rgb);
        let white = model.white.into_iter().fold(1.0, f32::max);
        let mut lower = vec![0.0; grid.pixels() * 3];
        let mut upper = vec![0.0; grid.pixels() * 3];
        let mut anchor = initial.pixels.as_flattened().to_vec();
        lower.par_chunks_mut(3).zip(upper.par_chunks_mut(3)).zip(anchor.par_chunks_mut(3)).enumerate()
            .for_each(|(i, ((lo, hi), bound))| {
                let (x, y) = (i % grid.width, i / grid.width);
                let keep = motion.map_or(0.0, |m| {
                    let (u, v) = grid.to_lr(x as f64, y as f64);
                    m.solo.sample((u * 0.5 - 0.25).clamp(0.0, (m.solo.width - 1) as f64),
                        (v * 0.5 - 0.25).clamp(0.0, (m.solo.height - 1) as f64)).unwrap_or(0.0)
                });
                for c in 0..3 {
                    lo[c] = bound[c].min(0.0) - 0.05;
                    hi[c] = white.max(bound[c]) * 1.05;
                    if final_pass {
                        let radius = 2;
                        let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
                        for yy in y.saturating_sub(radius)..=(y + radius).min(grid.height - 1) {
                            for xx in x.saturating_sub(radius)..=(x + radius).min(grid.width - 1) {
                                let level = initial.pixels[yy * grid.width + xx][c];
                                min = min.min(level);
                                max = max.max(level);
                            }
                        }
                        let tolerance = 0.045 + 2.0 * model.noise.sigma;
                        lo[c] = (min - tolerance).max(lo[c]);
                        hi[c] = (max + tolerance).min(hi[c]);
                    }
                    if keep > 0.0 {
                        let level = reference.pixels[i][c];
                        let tolerance = 0.025 + model.noise.sigma;
                        lo[c] = (1.0 - keep) * lo[c] + keep * (level - tolerance);
                        hi[c] = ((1.0 - keep) * hi[c] + keep * (level + tolerance)).max(lo[c]);
                        bound[c] = (1.0 - keep) * bound[c] + keep * level;
                    }
                }
            });
        Self { lower, upper, anchor }
    }
}

const CHROMA_EDGE: f32 = 3.0;
const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn colour_pair(to_rgb: [[f32; 3]; 3]) -> ([[f32; 3]; 3], [[f32; 3]; 3]) {
    Matrix3::from_fn(|y, x| f64::from(to_rgb[y][x])).try_inverse()
        .map_or((IDENTITY, IDENTITY), |inverse| {
            (to_rgb, std::array::from_fn(|y| std::array::from_fn(|x| inverse[(y, x)] as f32)))
        })
}

fn data_curvature(camera: [f32; 3], to_camera: &[[f32; 3]; 3]) -> [f32; 3] {
    std::array::from_fn(|c| (0..3).map(|k| {
        to_camera[k][c].abs() * camera[k] * to_camera[k].iter().map(|v| v.abs()).sum::<f32>()
    }).sum())
}

fn prior_curvature(lambda: [f32; 4], epsilon: f32) -> [f32; 3] {
    let luma = 8.0 * lambda[0] * epsilon.powf(-1.2);
    [0.2126 * luma + 16.0 * lambda[1] + lambda[2],
        0.7152 * luma + 32.0 * lambda[1] + lambda[2],
        0.0722 * luma + 16.0 * lambda[1] + lambda[2]]
}

fn prior(input: &[f32], anchor: &[f32], i: usize, grid: Grid, epsilon: f32, lambda: [f32; 4]) -> [f32; 3] {
    let w = grid.width;
    let (x, y) = (i % w, i / w);
    let read = |j| [input[j * 3], input[j * 3 + 1], input[j * 3 + 2]];
    let luma_at = |j| luma(read(j));
    let guide = |j: usize| {
        let (r, g, b) = (anchor[j * 3], anchor[j * 3 + 1], anchor[j * 3 + 2]);
        [luma([r, g, b]), r - g, b - g]
    };
    let edges = |j: usize| {
        let y = luma_at(j);
        let gx = if j % w + 1 < w { luma_at(j + 1) - y } else { 0.0 };
        let gy = if j / w + 1 < grid.height { luma_at(j + w) - y } else { 0.0 };
        let weight = (gx * gx + gy * gy + epsilon * epsilon).powf(-0.6);
        [weight * gx, weight * gy]
    };
    let out = edges(i);
    let mut gy = -out[0] - out[1];
    if x > 0 { gy += edges(i - 1)[0]; }
    if y > 0 { gy += edges(i - w)[1]; }
    let pixel = read(i);
    let guide_here = guide(i);
    let mut chroma = [0.0; 2];
    for j in [
        (x > 0).then(|| i - 1), (x + 1 < w).then(|| i + 1),
        (y > 0).then(|| i - w), (y + 1 < grid.height).then(|| i + w),
    ].into_iter().flatten() {
        let other = read(j);
        let there = guide(j);
        let [dy, dr, db] = std::array::from_fn(|c| (guide_here[c] - there[c]) / lambda[3]);
        let colour = (dr * dr + db * db - CHROMA_EDGE * CHROMA_EDGE).max(0.0);
        let weight = 1.0 / (1.0 + dy * dy + colour);
        let dgreen = pixel[1] - other[1];
        chroma[0] += weight * (pixel[0] - other[0] - dgreen);
        chroma[1] += weight * (pixel[2] - other[2] - dgreen);
    }
    let mut checker = [0.0; 3];
    for dy in 0..=usize::from(y > 0) {
        for dx in 0..=usize::from(x > 0) {
            let top_left = i - dx - dy * w;
            if top_left % w + 1 >= w || top_left / w + 1 >= grid.height { continue; }
            let (a, b, c, d) = (read(top_left), read(top_left + 1), read(top_left + w), read(top_left + w + 1));
            let sign = if (dx + dy) % 2 == 0 { 0.0625 } else { -0.0625 };
            for ch in 0..3 { checker[ch] += sign * (a[ch] - b[ch] - c[ch] + d[ch]); }
        }
    }
    [
        lambda[0] * 0.2126 * gy + lambda[1] * chroma[0] + lambda[2] * checker[0],
        lambda[0] * 0.7152 * gy - lambda[1] * (chroma[0] + chroma[1]) + lambda[2] * checker[1],
        lambda[0] * 0.0722 * gy + lambda[1] * chroma[1] + lambda[2] * checker[2],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_preconditioner_majorizes_the_camera_data_term() {
        let (to_rgb, to_camera) = colour_pair([[1.7, -0.6, -0.1], [-0.2, 1.5, -0.3], [0.0, -0.5, 1.5]]);
        for y in 0..3 {
            for x in 0..3 {
                let value = (0..3).map(|k| to_rgb[y][k] * to_camera[k][x]).sum::<f32>();
                assert!((value - IDENTITY[y][x]).abs() < 1e-5);
            }
        }
        let weights = [0.3, 1.2, 0.5];
        let bound = data_curvature(weights, &to_camera);
        for sample in 0..64u32 {
            let v: [f32; 3] = std::array::from_fn(|c| ((sample >> (2 * c)) & 3) as f32 - 1.5);
            let data = (0..3).map(|k| weights[k] * (0..3).map(|c| to_camera[k][c] * v[c]).sum::<f32>().powi(2)).sum::<f32>();
            assert!(data <= (0..3).map(|c| bound[c] * v[c] * v[c]).sum::<f32>() * 1.000_01);
        }
        assert_eq!(colour_pair([[1.0; 3]; 3]), (IDENTITY, IDENTITY));
    }

    #[test]
    fn prior_only_steps_damp_chroma_checkerboards_and_colour_speckle() {
        let grid = Grid { width: 24, height: 20, ratio: 2.0 };
        let (lambda, epsilon) = ([2e-4, 0.1, 0.27, 0.015], 0.002);
        let curvature = prior_curvature(lambda, epsilon);
        let anchor = vec![0.3f32; grid.pixels() * 3];
        let energy = |image: &[f32]| image.iter().map(|v| f64::from(v - 0.3).powi(2)).sum::<f64>();
        for speckle in [false, true] {
            let mut image: Vec<f32> = (0..grid.pixels() * 3).map(|j| {
                let (i, c) = (j / 3, j % 3);
                let sign = if speckle { ((i * 7919 + c * 104_729) % 17) as f32 / 8.0 - 1.0 }
                    else { [1.0, -1.0, 1.0][c] * if (i % 24 + i / 24).is_multiple_of(2) { 1.0 } else { -1.0 } };
                0.3 + 0.01 * sign
            }).collect();
            let start = energy(&image);
            let mut previous = start;
            for _ in 0..30 {
                let gradients: Vec<_> = (0..grid.pixels()).map(|i| prior(&image, &anchor, i, grid, epsilon, lambda)).collect();
                for (j, value) in image.iter_mut().enumerate() {
                    *value -= gradients[j / 3][j % 3] / curvature[j % 3];
                }
                assert!(energy(&image) <= previous * 1.000_01);
                previous = energy(&image);
            }
            assert!(previous < 0.6 * start, "{previous} {start}");
        }
    }
    #[test]
    fn chroma_prior_relaxes_across_equal_luma_colour_edges() {
        let grid = Grid { width: 8, height: 6, ratio: 2.0 };
        let coloured: Vec<f32> = (0..grid.pixels()).flat_map(|i| {
            let red = if i % 8 < 4 { 0.1 } else { -0.1 };
            [0.4 + red, 0.4 - red * 0.2126 / 0.7152, 0.4]
        }).collect();
        let flat = vec![0.4f32; coloured.len()];
        let pull = |anchor: &[f32]| prior(&coloured, anchor, 19, grid, 0.002, [0.0, 0.1, 0.0, 0.015])[0].abs();
        assert!(pull(&coloured) < 0.01 * pull(&flat));
        assert!(pull(&flat) > 0.01);
        let faint: Vec<f32> = coloured.iter().map(|v| 0.4 + 0.15 * (v - 0.4)).collect();
        assert!((pull(&faint) - pull(&flat)).abs() < 1e-3 * pull(&flat));
    }
}
