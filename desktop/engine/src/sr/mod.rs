mod fusion;
#[cfg(feature = "gpu")]
mod gpu;
mod model;
mod precise;
mod tuning;
pub mod operator;
pub mod wp13;
pub mod precise_map;

use std::path::PathBuf;

use nalgebra::Matrix3;
use rayon::prelude::*;
use rustfft::num_complex::Complex32;

use crate::{
    Control, EngineError, Result, RgbImage, Roi, Stage,
    alignment::{self, AlignmentOptions, AlignmentResult, Registration},
    raw::{self, RawFrame, convert_camera_rgb, laplacian_variance, luma, transform_colour},
};
use fusion::{Motion, Pose};
use model::{Bounds, Model, Noise, Samples, Settings};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Solver {
    #[default]
    PreciseMap,
    DrizzleIbp,
    Wp13,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Acceleration {
    #[default]
    Auto,
    Cpu,
    Gpu,
    RequireGpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RobustFusion {
    #[default]
    Auto,
    On,
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct ProcessOptions {
    pub roi: Option<Roi>,
    pub ratio: f64,
    pub registration: Registration,
    pub reference_index: Option<usize>,
    pub solver: Solver,
    pub acceleration: Acceleration,
    pub robust_fusion: RobustFusion,
    pub iterations: Option<usize>,
    pub max_output_pixels: usize,
    pub lens_sigma: Option<[f64; 3]>,
}

impl Default for ProcessOptions {
    fn default() -> Self {
        Self {
            roi: None,
            ratio: 2.0,
            registration: Registration::Homography,
            reference_index: None,
            solver: Solver::PreciseMap,
            acceleration: Acceleration::Auto,
            robust_fusion: RobustFusion::Auto,
            iterations: None,
            max_output_pixels: 8_400_000,
            lens_sigma: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Metrics {
    pub used_frames: usize,
    pub total_frames: usize,
    pub hf_gain_db: f64,
    pub sharpness_ratio: f64,
    pub mean_shift_px: f64,
    pub max_shift_px: f64,
    pub mean_zncc: f64,
    pub coverage: f64,
    pub robust_fusion: bool,
    pub iterations: usize,
    pub backend: Backend,
    pub backend_reason: String,
}

#[derive(Clone, Debug)]
pub struct ProcessResult {
    pub image: RgbImage,
    pub reference: RgbImage,
    pub coverage: Vec<f32>,
    pub weights: Vec<f64>,
    pub roi: Roi,
    pub roi_clipped: bool,
    pub ratio: f64,
    pub alignment: AlignmentResult,
    pub metrics: Metrics,
}

pub struct KnownInputs<'a> {
    pub initial: &'a RgbImage,
    pub transforms: &'a [[[f64; 3]; 3]],
    pub weights: &'a [f64],
    pub first_iterations: usize,
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub width: usize,
    pub height: usize,
    pub ratio: f64,
}

impl Grid {
    fn for_roi(roi: Roi, frames: usize, options: &ProcessOptions) -> Result<Self> {
        if !(1.0..=4.0).contains(&options.ratio) {
            return Err(EngineError::Invalid("SR ratio must be between 1 and 4".into()));
        }
        if options.iterations.is_some_and(|n| n > 500) {
            return Err(EngineError::Invalid("at most 500 solver iterations may be requested".into()));
        }
        if options.reference_index.is_some_and(|i| i >= frames) {
            return Err(EngineError::Invalid("reference index is outside the burst".into()));
        }
        let ratio = options.ratio;
        let width = (roi.width as f64 * ratio).round_ties_even() as usize;
        let height = (roi.height as f64 * ratio).round_ties_even() as usize;
        let pixels = width.checked_mul(height).ok_or(EngineError::Memory)?;
        let input = (roi.width as usize).checked_mul(roi.height as usize)
            .and_then(|n| n.checked_mul(frames)).ok_or(EngineError::Memory)?;
        let samples = if options.solver == Solver::PreciseMap { 125 } else { 225 };
        let estimate = pixels.saturating_mul(160).saturating_add(input.saturating_mul(samples));
        if pixels > options.max_output_pixels || pixels > u32::MAX as usize / 3 || estimate > 2_500_000_000
            || input > u32::MAX as usize / 12
        {
            return Err(EngineError::Memory);
        }
        Ok(Self { width, height, ratio })
    }

    pub fn pixels(self) -> usize {
        self.width * self.height
    }

    pub fn to_hr(self, x: f64, y: f64) -> (f64, f64) {
        ((x + 0.5) * self.ratio - 0.5, (y + 0.5) * self.ratio - 0.5)
    }

    pub fn to_lr(self, x: f64, y: f64) -> (f64, f64) {
        ((x + 0.5) / self.ratio - 0.5, (y + 0.5) / self.ratio - 0.5)
    }
}

pub fn gpu_adapter() -> Option<String> {
    #[cfg(feature = "gpu")]
    { gpu::Context::get().ok().map(|context| context.name.clone()) }
    #[cfg(not(feature = "gpu"))]
    { None }
}

pub fn map_gpu_memory_fits(roi: Roi, frames: usize) -> Option<bool> {
    #[cfg(feature = "gpu")]
    {
        gpu::Context::get().ok().map(|gpu| gpu.map_memory_fits(roi, frames))
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (roi, frames);
        None
    }
}

pub fn process(paths: &[PathBuf], options: &ProcessOptions, control: &Control) -> Result<ProcessResult> {
    control.report(Stage::Decode, 0.0)?;
    let first = paths.first().ok_or_else(|| EngineError::Invalid("no RAW paths were supplied".into()))?;
    let info = raw::probe(first)?;
    control.check()?;
    let requested = options.roi.unwrap_or(Roi::full(info.width, info.height));
    let roi = requested.intersect_image(info.width, info.height)?;
    Grid::for_roi(roi, paths.len(), options)?;
    let mut frames = Vec::with_capacity(paths.len());
    for (i, path) in paths.iter().enumerate() {
        let n = paths.len() as f32;
        frames.push(raw::decode(path, Some(roi), &control.range(0.32 * i as f32 / n, 0.32 * (i + 1) as f32 / n))?);
    }
    let mut result = reconstruct(&frames, options, &control.range(0.32, 1.0))?;
    result.roi_clipped = roi != requested;
    Ok(result)
}

pub fn reconstruct(frames: &[RawFrame], options: &ProcessOptions, control: &Control) -> Result<ProcessResult> {
    reconstruct_inner(frames, options, control, None, None)
}

pub fn reconstruct_with_inputs(
    frames: &[RawFrame],
    options: &ProcessOptions,
    control: &Control,
    known: &KnownInputs<'_>,
) -> Result<ProcessResult> {
    reconstruct_inner(frames, options, control, Some(known), None)
}

pub fn reconstruct_with_alignment(frames: &[RawFrame], options: &ProcessOptions, control: &Control, alignment: &AlignmentResult) -> Result<ProcessResult> {
    reconstruct_inner(frames, options, control, None, Some(alignment))
}

fn reconstruct_inner(frames: &[RawFrame], options: &ProcessOptions, control: &Control, known: Option<&KnownInputs<'_>>, supplied: Option<&AlignmentResult>) -> Result<ProcessResult> {
    control.check()?;
    let roi = frames.first().ok_or_else(|| EngineError::Invalid("no RAW frames were supplied".into()))?.roi;
    if frames.iter().any(|frame| frame.roi != roi) {
        return Err(EngineError::Invalid("burst frames must have the same oriented ROI".into()));
    }
    let grid = Grid::for_roi(roi, frames.len(), options)?;
    let (w, h) = (roi.width as usize, roi.height as usize);
    if let Some(input) = known {
        if !matches!(options.solver, Solver::PreciseMap | Solver::Wp13)
            || input.transforms.len() != frames.len()
            || input.weights.len() != frames.len()
            || input.weights.iter().any(|v| !v.is_finite() || *v <= 0.0 || *v > f32::MAX as f64)
            || input.first_iterations > 500
            || (input.initial.width, input.initial.height) != (grid.width, grid.height)
            || input.initial.pixels.len() != grid.pixels()
            || input.initial.pixels.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(EngineError::Invalid("invalid supplied reconstruction inputs".into()));
        }
    }
    control.report(Stage::Align, 0.0)?;
    let is_drizzle = options.solver == Solver::DrizzleIbp;
    let linear_rgbs = if is_drizzle {
        Some(frames.par_iter().map(|frame| {
            control.check()?;
            frame.linear_rgb()
        }).collect::<Result<Vec<_>>>()?)
    } else {
        None
    };
    let greens = if let Some(ref rgbs) = linear_rgbs {
        rgbs.iter().map(|img| alignment::Plane {
            width: img.width,
            height: img.height,
            values: img.pixels.iter().map(|p| p[1]).collect(),
        }).collect::<Vec<_>>()
    } else {
        frames.par_iter().map(|frame| {
            control.check()?;
            alignment::green(frame)
        }).collect::<Result<Vec<_>>>()?
    };
    let transforms = known.map(|v| v.transforms);
    let supplied_weights = known.map(|v| v.weights);
    let mut alignment = if let Some(transforms) = transforms {
        let reference_index = options.reference_index.unwrap_or(0);
        let mut entries = Vec::with_capacity(frames.len());
        for (i, &matrix) in transforms.iter().enumerate() {
            let mut m = alignment::matrix_from(matrix);
            if m.iter().any(|v| !v.is_finite()) || m[(2, 2)].abs() < 1e-12 || m.try_inverse().is_none() {
                return Err(EngineError::Invalid("invalid supplied transform".into()));
            }
            m /= m[(2, 2)];
            let (x, y) = ((w - 1) as f64 * 0.5, (h - 1) as f64 * 0.5);
            let (u, v) = alignment::project(&m, x, y);
            if !u.is_finite() || !v.is_finite() {
                return Err(EngineError::Invalid("supplied transform has invalid center".into()));
            }
            let (aligned, valid) = alignment::render_in_ref_frame(&greens[reference_index], &greens[i], &m);
            let zncc = alignment::alignment_score(&greens[reference_index], &aligned, &valid, None);
            let residual = alignment::alignment_residual_px(&greens[reference_index], &aligned, &valid);
            let overlap = valid.iter().filter(|&&v| v > 0.99).count() as f64 / valid.len().max(1) as f64;
            entries.push(alignment::FrameAlignment {
                matrix: alignment::matrix_array(m), shift: [u - x, v - y],
                zncc, residual, overlap, used: true,
            });
        }
        if (alignment::matrix_from(entries[reference_index].matrix) - Matrix3::identity()).norm() > 1e-9 {
            return Err(EngineError::Invalid("supplied reference transform must be identity".into()));
        }
        AlignmentResult { reference_index, frames: entries }
    } else if let Some(given) = supplied {
        if given.frames.len() != frames.len() || given.reference_index >= frames.len()
            || !given.frames[given.reference_index].used
            || given.frames.iter().any(|frame| {
                let m = alignment::matrix_from(frame.matrix);
                m.iter().any(|v| !v.is_finite()) || m.try_inverse().is_none()
                    || frame.shift.iter().any(|v| !v.is_finite())
                    || !frame.zncc.is_finite() || !frame.residual.is_finite() || !frame.overlap.is_finite()
            })
        {
            return Err(EngineError::Invalid("invalid supplied alignment".into()));
        }
        if (alignment::matrix_from(given.frames[given.reference_index].matrix) - Matrix3::identity()).norm() > 1e-9 {
            return Err(EngineError::Invalid("supplied reference transform must be identity".into()));
        }
        given.clone()
    } else {
        let mut found = alignment::register_planes_mode(&greens, &AlignmentOptions {
            mode: options.registration,
            reference_index: options.reference_index,
        }, false, false, Some(frames), &control.range(0.05, 0.22))?;
        if options.registration == Registration::Homography
            && alignment::colour::green_lacks_texture(&frames[found.reference_index])
        {
            alignment::colour::refine(frames, &greens, &mut found, control)?;
        }
        found
    };
    let reference_index = alignment.reference_index;
    let (mut poses, estimated_weights) = fusion::poses(&alignment, &greens, control)?;
    let weights = supplied_weights.map_or(estimated_weights, <[f64]>::to_vec);
    let count = poses.iter().filter(|p| p.used).count();
    if !is_drizzle {
        for (i, pose) in poses.iter_mut().enumerate() {
            pose.weight = supplied_weights.map_or(pose.weight * count as f32, |input| input[i] as f32);
        }
    }
    let frame_noise = model::noise(&frames[reference_index], fusion::green_noise(&greens[reference_index]));
    let residuals: Vec<_> = alignment.frames.iter().enumerate()
        .filter_map(|(i, frame)| (i != reference_index && frame.used).then_some(frame.residual)).collect();
    let mut motion = fusion::motion(&greens, &poses, reference_index, options.robust_fusion, &residuals, control)?;
    control.report(Stage::Fuse, 0.26)?;
    let rgb = if let Some(rgbs) = linear_rgbs {
        rgbs.into_iter().zip(&poses).map(|(img, pose)| pose.used.then_some(img)).collect::<Vec<_>>()
    } else {
        frames.par_iter().zip(&poses).map(|(frame, pose)| {
            control.check()?;
            if pose.used { frame.camera_rgb().map(Some) } else { Ok(None) }
        }).collect::<Result<Vec<_>>>()?
    };
    let reference_img = rgb[reference_index].as_ref().expect("reference is used");
    let mut baseline = fusion::upsample(reference_img, grid, Matrix3::identity());
    let (mut initial, coverage_map, coverage) = fusion::drizzle(
        &rgb,
        &poses,
        grid,
        (!is_drizzle).then_some(&baseline),
        motion.as_ref(),
        control,
    )?;
    if let Some(input) = known {
        let camera_to_rgb = Matrix3::from_fn(|y, x| f64::from(frames[reference_index].metadata.camera_to_rgb[y][x]));
        let to_camera = camera_to_rgb.try_inverse().ok_or_else(|| EngineError::Invalid("singular camera colour matrix".into()))?;
        initial = input.initial.clone();
        for pixel in &mut initial.pixels {
            let rgb = *pixel;
            *pixel = std::array::from_fn(|y| (0..3).map(|x| to_camera[(y, x)] as f32 * rgb[x]).sum());
        }
    }
    let limit = options.iterations.unwrap_or(if options.solver == Solver::PreciseMap { 45 } else { 8 });
    let mut runner = Runner::new(options.acceleration);
    let mut iterations = 0;
    let mut image = initial.clone();
    let verified_precise = options.solver == Solver::PreciseMap && options.lens_sigma.is_some()
        && options.robust_fusion == RobustFusion::Off
        && frames.iter().all(|frame| frame.cfa.is_bayer()
            && frame.cfa.channels == frames[reference_index].cfa.channels
            && !frame.saturation.iter().any(|&v| v));
    if options.solver == Solver::Wp13 || verified_precise {
        if options.acceleration == Acceleration::Gpu {
            return Err(EngineError::Invalid("WP13 GPU execution is not implemented".into()));
        }
        if options.robust_fusion != RobustFusion::Off || frames.iter().any(|frame|
            !frame.cfa.is_bayer() || frame.cfa.channels != frames[reference_index].cfa.channels
            || frame.saturation.iter().any(|&v| v))
        {
            return Err(EngineError::Invalid("WP13 currently requires matching unsaturated Bayer frames and robust fusion disabled".into()));
        }
        let sigma = options.lens_sigma.ok_or_else(|| EngineError::Invalid("WP13 requires an explicit RGB lens PSF".into()))?;
        let matrix = frames[reference_index].metadata.camera_to_rgb;
        let inverse = Matrix3::from_fn(|y,x| f64::from(matrix[y][x])).try_inverse()
            .ok_or_else(|| EngineError::Invalid("singular camera colour matrix".into()))?;
        let colour = std::array::from_fn(|y| std::array::from_fn(|x| inverse[(y,x)]));
        let mut start = initial.clone();
        convert_camera_rgb(&mut start.pixels, matrix);
        let mosaics = frames.iter().map(|frame| {
            frame.mosaic.iter().enumerate().map(|(i,_)| frame.measurement(i, frame.cfa.channel(i%w, i/w))).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        let transforms = alignment.frames.iter().map(|f| f.matrix).collect::<Vec<_>>();
        let settings = wp13::Options { iterations: limit, ..Default::default() };
        let input = wp13::Inputs { initial: &start, start: None, mosaics: &mosaics, lr_size: (w,h), pattern: &frames[reference_index].cfa,
            transforms: &transforms, weights: &weights, colour, ratio: grid.ratio, lens_sigma: sigma, reference: reference_index, noise: None };
        if verified_precise {
            let solved = precise_map::solve(&input, &settings, known.map_or(28, |v| v.first_iterations), &control.range(0.36, 0.96))?;
            for (description, matrix) in alignment.frames.iter_mut().zip(solved.transforms) {
                let m = alignment::matrix_from(matrix);
                let (x, y) = ((w-1) as f64*0.5, (h-1) as f64*0.5);
                let (u,v) = alignment::project(&m,x,y);
                description.matrix = matrix;
                description.shift = [u-x,v-y];
            }
            image = solved.image;
            iterations = solved.first_iterations + solved.iterations;
            runner.reason = "Precise MAP CPU measurement operator".into();
        } else {
            let solved = wp13::solve(&input, &settings, &control.range(0.36, 0.96))?;
            image = solved.image;
            iterations = solved.iterations;
            runner.reason = "WP13 CPU measurement operator".into();
        }
    } else if is_drizzle {
        if limit > 0 && grid.width > 1 && grid.height > 1 {
            image = fusion::ibp(image, &rgb, &greens, &poses, &coverage_map, grid, limit, &control.range(0.36, 0.96))?;
            iterations = limit;
        }
    } else if limit > 0 && grid.width > 1 && grid.height > 1 {
        let start = SolveInput { frames, rgb: &rgb, grid, noise: frame_noise, reference_index };
        let job = start.model(&poses, motion.as_ref(), &initial, control)?;
        if options.solver == Solver::PreciseMap && count > 1 {
            let first_iterations = limit.min(known.map_or(28, |input| input.first_iterations));
            let limits = Bounds::new(&initial, &baseline, motion.as_ref(), false, &job);
            image = runner.solve(&job, image, &limits, first_iterations, &control.range(0.36, 0.57))?;
            iterations += first_iterations;
            control.report(Stage::Refine, 0.57)?;
            let rebase = precise::refine(&image, &job, frames, &mut poses, &mut alignment, motion.as_ref(), options.registration, control)?;
            precise::rebase(&mut image, grid, rebase);
            drop(job);
            if motion.is_some() {
                motion = fusion::motion(&greens, &poses, reference_index, RobustFusion::On, &residuals, control)?;
            }
            let refined = start.model(&poses, motion.as_ref(), &image, control)?;
            let fine = if options.robust_fusion != RobustFusion::Off && count >= 3 {
                Some(precise::fine_weights(&image, &refined, &poses, reference_index, w, h, control)?)
            } else { None };
            drop(refined);
            let settings = if limit > 0 {
                let window = tuning::window(&initial, grid);
                let trial = start.windowed(&poses, motion.as_ref(), fine.as_deref(), &tuning::crop(&image, window), window, control)?;
                tuning::tune(trial, &tuning::crop(&initial, window), w, &control.range(0.62, 0.68))?
            } else { Settings::default() };
            let final_job = start.configured(&poses, motion.as_ref(), fine.as_deref(), &image, settings, control)?;
            let limits = Bounds::new(&initial, &baseline, motion.as_ref(), true, &final_job);
            image = runner.solve(&final_job, image, &limits, limit, &control.range(0.68, 0.96))?;
            iterations += limit;
        } else {
            let limits = Bounds::new(&initial, &baseline, motion.as_ref(), false, &job);
            image = runner.solve(&job, image, &limits, limit, &control.range(0.36, 0.96))?;
            iterations += limit;
        }
    }
    let matrix = frames[reference_index].metadata.camera_to_rgb;
    let reference = if is_drizzle {
        frames[reference_index].linear_rgb()?
    } else {
        let mut reference = reference_img.clone();
        if options.solver != Solver::Wp13 && !verified_precise {
            convert_camera_rgb(&mut image.pixels, matrix);
        }
        convert_camera_rgb(&mut baseline.pixels, matrix);
        convert_camera_rgb(&mut reference.pixels, matrix);
        reference
    };
    control.check()?;
    let (hf_gain_db, sharpness_ratio) = image_metrics(&image, &baseline, grid.ratio);
    let shifts: Vec<_> = alignment.frames.iter().enumerate().filter(|&(i, f)| f.used && i != reference_index)
        .map(|(_, f)| f.shift[0].hypot(f.shift[1])).collect();
    let metrics = Metrics {
        used_frames: count,
        total_frames: frames.len(),
        hf_gain_db,
        sharpness_ratio,
        mean_shift_px: shifts.iter().sum::<f64>() / shifts.len().max(1) as f64,
        max_shift_px: shifts.iter().copied().fold(0.0, f64::max),
        mean_zncc: alignment.frames.iter().filter(|f| f.used).map(|f| f.zncc).sum::<f64>() / count as f64,
        coverage,
        robust_fusion: motion.is_some(),
        iterations,
        backend: runner.backend,
        backend_reason: runner.reason,
    };
    control.report(Stage::Complete, 1.0)?;
    let roi_clipped = options.roi.is_some_and(|requested| requested != roi);
    Ok(ProcessResult { image, reference, coverage: coverage_map, weights, roi, roi_clipped, ratio: grid.ratio, alignment, metrics })
}

struct SolveInput<'a> {
    frames: &'a [RawFrame],
    rgb: &'a [Option<RgbImage>],
    grid: Grid,
    noise: Noise,
    reference_index: usize,
}

impl SolveInput<'_> {
    fn model(&self, poses: &[Pose], motion: Option<&Motion>, image: &RgbImage, control: &Control) -> Result<Model> {
        self.configured(poses, motion, None, image, Settings::default(), control)
    }

    fn configured(&self, poses: &[Pose], motion: Option<&Motion>, fine: Option<&[alignment::Plane]>,
        image: &RgbImage, settings: Settings, control: &Control,
    ) -> Result<Model> {
        Model::build(self.grid, Samples {
            frames: self.frames, rgb: self.rgb, poses, motion, fine_weights: fine, reference: self.reference_index, origin: [0; 2],
        }, Solver::PreciseMap, image, self.noise, settings, control)
    }

    fn windowed(&self, poses: &[Pose], motion: Option<&Motion>, fine: Option<&[alignment::Plane]>,
        image: &RgbImage, [x, y, width, height]: [usize; 4], control: &Control,
    ) -> Result<Model> {
        Model::build(Grid { width, height, ratio: self.grid.ratio }, Samples {
            frames: self.frames, rgb: self.rgb, poses, motion, fine_weights: fine, reference: self.reference_index, origin: [x, y],
        }, Solver::PreciseMap, image, self.noise, Settings::default(), control)
    }
}

struct Runner {
    require_gpu: bool,
    backend: Backend,
    reason: String,
    #[cfg(feature = "gpu")]
    gpu: Option<&'static gpu::Context>,
}

impl Runner {
    fn new(acceleration: Acceleration) -> Self {
        let mut runner = Self {
            require_gpu: acceleration == Acceleration::RequireGpu,
            backend: Backend::Cpu,
            reason: "CPU selected".into(),
            #[cfg(feature = "gpu")]
            gpu: None,
        };
        if acceleration != Acceleration::Cpu {
            #[cfg(feature = "gpu")]
            match gpu::Context::get() {
                Ok(context) => {
                    runner.gpu = Some(context);
                    runner.reason = "No solve iterations dispatched".into();
                }
                Err(message) => runner.reason = format!("CPU fallback: {message}"),
            }
            #[cfg(not(feature = "gpu"))]
            { runner.reason = "CPU fallback: GPU support is disabled".into(); }
        }
        runner
    }

    fn solve(&mut self, model: &Model, mut image: RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage> {
        transform_colour(&mut image.pixels, model.to_rgb);
        let mut image = self.solve_rgb(model, image, bounds, iterations, control)?;
        transform_colour(&mut image.pixels, model.to_camera);
        Ok(image)
    }

    fn solve_rgb(&mut self, model: &Model, image: RgbImage, bounds: &Bounds, iterations: usize, control: &Control) -> Result<RgbImage> {
        #[cfg(feature = "gpu")]
        if let Some(context) = self.gpu {
            match context.solve(model, &image, bounds, iterations, control) {
                Ok(image) => {
                    self.backend = Backend::Gpu;
                    self.reason = context.name.clone();
                    return Ok(image);
                }
                Err(gpu::Failure::Cancelled) => return Err(EngineError::Cancelled),
                Err(gpu::Failure::Unavailable(reason)) => {
                    if self.require_gpu {
                        return Err(EngineError::Gpu(reason));
                    }
                    self.gpu = None;
                    self.backend = Backend::Cpu;
                    self.reason = format!("CPU fallback: {reason}");
                }
            }
        }
        if self.require_gpu {
            return Err(EngineError::Gpu(self.reason.clone()));
        }
        model.solve_cpu(image, bounds, iterations, control)
    }
}

fn image_metrics(image: &RgbImage, baseline: &RgbImage, ratio: f64) -> (f64, f64) {
    let energies = rayon::join(|| band_energy(image, ratio), || band_energy(baseline, ratio));
    let detail = 10.0 * ((energies.0 + 1e-12) / (energies.1 + 1e-12)).log10();
    let sharpness = (laplacian_variance(image) + 1e-12) / (laplacian_variance(baseline) + 1e-12);
    (detail, sharpness)
}

fn band_energy(image: &RgbImage, ratio: f64) -> f64 {
    let (width, height) = (image.width.min(768), image.height.min(768));
    let (left, top) = ((image.width - width) / 2, (image.height - height) / 2);
    let mut values: Vec<_> = (0..width * height).map(|i| {
        let v = image.pixels[(top + i / width) * image.width + left + i % width];
        Complex32::new(luma(v.map(|value| value.clamp(0.0, 1.0).powf(1.0 / 2.2))), 0.0)
    }).collect();
    let mean = values.iter().map(|v| v.re).sum::<f32>() / values.len() as f32;
    let hann = |x, n: usize| (std::f32::consts::PI * x as f32 / (n - 1).max(1) as f32).sin().powi(2);
    for (i, value) in values.iter_mut().enumerate() {
        value.re = (value.re - mean) * hann(i % width, width) * hann(i / width, height);
    }
    alignment::fft2(&mut values, width, height, false);
    let cutoff = (0.5 / ratio).powi(2);
    values.iter().enumerate().filter_map(|(i, value)| {
        let (x, y) = (i % width, i / width);
        let fx = x.min(width - x) as f64 / width as f64;
        let fy = y.min(height - y) as f64 / height as f64;
        (fx * fx + fy * fy >= cutoff).then(|| value.norm_sqr() as f64)
    }).sum()
}
