use nalgebra::{Matrix2, Matrix3};
use rayon::prelude::*;

use super::{AlignmentResult, Plane, assess_pose, matrix_array, matrix_from};
use crate::{Control, Result, raw::RawFrame, sr::{precise_map, wp13}};

const COLOUR_ADVANTAGE: f64 = 2.0;

pub(crate) fn green_lacks_texture(frame: &RawFrame) -> bool {
    let (w, h) = (frame.roi.width as usize, frame.roi.height as usize);
    if !frame.cfa.is_bayer() || w < 6 || h < 6 {
        return false;
    }
    let step = 2 * w.max(h).div_ceil(2048);
    let mut information = [Matrix2::<f64>::zeros(); 3];
    for site in 0..4 {
        let (sx, sy) = (site % 2, site / 2);
        let channel = frame.cfa.channel(sx, sy);
        let mut tensor = Matrix2::zeros();
        let mut twists = Vec::new();
        for y in (sy..h - 2).step_by(step) {
            for x in (sx..w - 2).step_by(step) {
                let value = |x: usize, y: usize| f64::from(frame.measurement(y * w + x, channel));
                let (a, b, c) = (value(x, y), value(x + 2, y), value(x, y + 2));
                let (dx, dy) = (b - a, c - a);
                tensor += Matrix2::new(dx * dx, dx * dy, dx * dy, dy * dy);
                twists.push((value(x + 2, y + 2) - b - c + a).abs());
            }
        }
        let middle = twists.len() / 2;
        let noise = *twists.select_nth_unstable_by(middle, f64::total_cmp).1 / (2.0 * 0.67449);
        information[channel] += tensor / (twists.len() as f64 * noise.powi(2).max(1e-7));
    }
    let Some(green) = information[1].cholesky() else { return false };
    let Some(inverse) = green.l().try_inverse() else { return false };
    let relative = inverse * (information[0] + information[2]) * inverse.transpose();
    relative.symmetric_eigenvalues().max() > COLOUR_ADVANTAGE
}

pub(crate) fn refine(
    frames: &[RawFrame],
    greens: &[Plane],
    alignment: &mut AlignmentResult,
    control: &Control,
) -> Result<()> {
    let index = alignment.reference_index;
    let reference = &frames[index];
    if frames.iter().any(|frame| !frame.cfa.is_bayer() || frame.cfa.channels != reference.cfa.channels) {
        return Ok(());
    }
    let camera = reference.camera_rgb()?;
    let (w, h) = (camera.width, camera.height);
    let mosaics: Vec<Vec<f32>> = frames.par_iter().map(|frame| {
        (0..w * h).map(|i| frame.measurement(i, frame.cfa.channel(i % w, i / w))).collect()
    }).collect();
    let noise = wp13::estimate_noise(&mosaics[index], (w, h), &reference.cfa)?;
    let (gx, gy) = precise_map::derivatives(&camera, 1.0);
    let input = wp13::Inputs {
        initial: &camera, start: None, mosaics: &mosaics, lr_size: (w, h), pattern: &reference.cfa,
        transforms: &[], weights: &[], colour: matrix_array(Matrix3::identity()), ratio: 1.0,
        lens_sigma: [0.0; 3], reference: index, noise: None,
    };
    let fit = precise_map::Fit { input: &input, camera: &camera, gx: &gx, gy: &gy, noise };
    let refined = alignment.frames.par_iter().enumerate().map(|(i, frame)| -> Result<_> {
        control.check()?;
        if i == index || !frame.used {
            return Ok(None);
        }
        let options = precise_map::FitOptions { iterations: 15, tolerance: 1e-3, fixed_sigma: None };
        let (pose, _, _) = fit.fit(i, matrix_from(frame.matrix), options, control)?;
        let candidate = assess_pose(&greens[index], &greens[i], &pose);
        Ok(candidate.used.then_some(candidate))
    }).collect::<Result<Vec<_>>>()?;
    for (frame, refined) in alignment.frames.iter_mut().zip(refined) {
        if let Some(refined) = refined {
            *frame = refined;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Roi, raw::{CfaPattern, RawMetadata}};
    use crate::alignment::{green, project, translation};

    const SIZE: (usize, usize) = (72, 60);

    fn frame(shift: (f64, f64), scene: fn(f64, f64) -> [f64; 3]) -> RawFrame {
        let (w, h) = SIZE;
        let cfa = CfaPattern { width: 2, height: 2, channels: vec![0, 1, 1, 2] };
        let mosaic = (0..w * h).map(|i| {
            let (x, y) = (i % w, i / w);
            let grain = 0.001 * ((i as f64 * 12.9898 + shift.0 * 78.233).sin() * 43758.5453).fract();
            (scene(x as f64 + shift.0, y as f64 + shift.1)[cfa.channel(x, y)] + grain) as f32
        }).collect();
        RawFrame {
            metadata: RawMetadata {
                width: w as u32, height: h as u32, orientation: 1, make: String::new(), model: String::new(),
                iso: None, exposure_seconds: None, aperture: None, focal_length_mm: None, cfa: cfa.clone(),
                black_levels: [0.0; 4], white_levels: [1.0; 4], white_balance: [1.0; 4],
                camera_to_rgb: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
            roi: Roi { x: 0, y: 0, width: w as u32, height: h as u32 },
            mosaic, saturation: vec![false; w * h], cfa, demosaic_context: None,
        }
    }

    fn coloured(x: f64, y: f64) -> [f64; 3] {
        let base = 0.4 + 0.02 * (0.21 * x + 0.13 * y).cos();
        [base + 0.07 * (0.93 * x).sin(), base + 0.05 * (0.81 * y).cos(), base + 0.07 * (0.71 * x - 0.52 * y).cos()]
    }

    fn neutral(x: f64, y: f64) -> [f64; 3] {
        [0.4 + 0.06 * (0.93 * x).sin() + 0.05 * (0.81 * y).cos(); 3]
    }

    #[test]
    fn only_colour_dominated_texture_enables_refinement() {
        assert!(green_lacks_texture(&frame((0.0, 0.0), coloured)));
        assert!(!green_lacks_texture(&frame((0.0, 0.0), neutral)));
        assert!(!green_lacks_texture(&frame((0.0, 0.0), |_, _| [0.4; 3])));
    }

    #[test]
    fn red_and_blue_samples_correct_a_wrong_pose() {
        let shifts = [(0.0, 0.0), (0.44, -0.61), (-0.51, 0.31)];
        let frames: Vec<_> = shifts.iter().map(|&shift| frame(shift, coloured)).collect();
        let greens: Vec<_> = frames.iter().map(|frame| green(frame).unwrap()).collect();
        let start = |shift: (f64, f64), error: f64| assess_pose(&greens[0], &greens[0], &translation(error - shift.0, -shift.1));
        let mut alignment = AlignmentResult {
            reference_index: 0,
            frames: vec![start(shifts[0], 0.0), start(shifts[1], 0.6), start(shifts[2], -0.6)],
        };
        refine(&frames, &greens, &mut alignment, &Control::default()).unwrap();
        let (w, h) = ((SIZE.0 - 1) as f64, (SIZE.1 - 1) as f64);
        for (shift, frame) in shifts.iter().zip(&alignment.frames) {
            for (x, y) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)] {
                let (u, v) = project(&matrix_from(frame.matrix), x, y);
                let error = (u - x + shift.0).hypot(v - y + shift.1);
                assert!(error < 0.25, "{shift:?}: {error}");
            }
        }
    }
}
