use super::Plane;
use nalgebra::Matrix3;

use crate::{Control, EngineError, Result, RgbImage, raw::CfaPattern, sr::{precise_map, wp13}};

#[allow(dead_code)]
fn refine_pair(reference: &Plane, moving: &Plane, mut pose: Matrix3<f64>, control: &Control) -> Result<Matrix3<f64>> {
    let short_edge = reference.width.min(reference.height);
    if short_edge == 0 || (reference.width, reference.height) != (moving.width, moving.height) {
        return Err(EngineError::Invalid("invalid robust alignment dimensions".into()));
    }
    let levels = if short_edge >= 800 { 3 } else if short_edge >= 400 { 2 } else { 1 };
    let kernel = super::gaussian(0.7);
    let mut pyramid = Vec::with_capacity(levels);
    let (mut reference, mut moving) = (reference.clone(), moving.clone());
    for level in 0..levels {
        control.check()?;
        pyramid.push((reference.smooth(&kernel), moving.smooth(&kernel)));
        if level + 1 < levels {
            reference = half_area(&reference);
            moving = half_area(&moving);
        }
    }
    let pattern = CfaPattern { width: 2, height: 2, channels: vec![0, 1, 1, 2] };
    for (level, (reference, moving)) in pyramid.into_iter().enumerate().rev() {
        let t = level_transform(level as u32);
        let inverse = t.try_inverse().unwrap();
        let mut local = inverse * pose * t;
        let camera = RgbImage {
            width: reference.width,
            height: reference.height,
            pixels: reference.values.iter().map(|&v| [v; 3]).collect(),
        };
        let (gx, gy) = precise_map::derivatives(&camera, 1.0);
        let input = wp13::Inputs {
            initial: &camera, start: None, mosaics: &[moving.values],
            lr_size: (camera.width, camera.height), pattern: &pattern,
            transforms: &[], weights: &[],
            colour: super::matrix_array(Matrix3::identity()), ratio: 1.0,
            lens_sigma: [0.0; 3], reference: 0, noise: None,
        };
        let fit = precise_map::Fit { input: &input, camera: &camera, gx: &gx, gy: &gy, noise: (0.0, 0.0, 0.0) };
        for _ in 0..2 {
            let sampler = fit.sampler(local)?;
            let prediction = sampler.sample_camera(&camera)?.remove(0);
            let mut errors: Vec<_> = prediction.iter().zip(&input.mosaics[0]).zip(sampler.valid_masks().remove(0))
                .filter_map(|((&a, &b), valid)| valid.then_some((a - b).abs()))
                .collect();
            if errors.len() < 256 {
                break;
            }
            let sigma = (1.4826 * median(&mut errors)).max(3e-4);
            let options = precise_map::FitOptions { iterations: 10, tolerance: 2e-3, fixed_sigma: Some(sigma) };
            local = fit.fit(0, local, options, control)?.0;
        }
        pose = t * local * inverse;
        pose /= pose[(2, 2)];
    }
    Ok(pose)
}

#[allow(dead_code)]
fn half_area(plane: &Plane) -> Plane {
    let width = plane.width / 2;
    let height = plane.height / 2;
    assert!(width > 0 && height > 0 && plane.values.len() == plane.width * plane.height);
    let mut values = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let i = 2 * y * plane.width + 2 * x;
            values.push((plane.values[i] + plane.values[i + 1]
                + plane.values[i + plane.width] + plane.values[i + plane.width + 1]) * 0.25);
        }
    }
    Plane { width, height, values }
}

#[allow(dead_code)]
fn level_transform(level: u32) -> Matrix3<f64> {
    let scale = 2.0_f64.powi(level as i32);
    let offset = (scale - 1.0) * 0.5;
    Matrix3::new(scale, 0.0, offset, 0.0, scale, offset, 0.0, 0.0, 1.0)
}

fn median(values: &mut [f32]) -> f32 {
    let n = values.len();
    let middle = n / 2;
    values.select_nth_unstable_by(middle, f32::total_cmp);
    let high = values[middle];
    if n % 2 == 1 {
        high
    } else {
        let low = values[..middle].iter().copied().max_by(f32::total_cmp).unwrap();
        (low + high) * 0.5
    }
}

fn median_filter(plane: &Plane, radius: usize) -> Vec<f32> {
    let (w, h) = (plane.width, plane.height);
    let mut result = vec![0.0; w * h];
    let side = radius * 2 + 1;
    let mut window = Vec::with_capacity(side * side);
    for y in 0..h {
        for x in 0..w {
            window.clear();
            for dy in -(radius as isize)..=radius as isize {
                for dx in -(radius as isize)..=radius as isize {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    window.push(plane.values[yy * w + xx]);
                }
            }
            result[y * w + x] = median(&mut window);
        }
    }
    result
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let position = (values.len() - 1) as f64 * q;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    values[low] + (values[high] - values[low]) * (position - low as f64)
}

#[allow(dead_code)]
pub(super) fn feature_view(plane: &Plane) -> Vec<u8> {
    let (w, h) = (plane.width, plane.height);
    assert!(w > 0 && h > 0 && plane.values.len() == w * h);
    let smooth = median_filter(plane, 1);
    let sampled: Vec<f64> = (0..h).step_by(4)
        .flat_map(|y| (0..w).step_by(4).map(move |x| y * w + x))
        .map(|i| f64::from(smooth[i]))
        .collect();
    let lo = percentile(&mut sampled.clone(), 0.01);
    let mid = percentile(&mut sampled.clone(), 0.5);
    let scale = (mid - lo).max(0.002);
    let stretched: Vec<f64> = smooth.iter().map(|v| ((f64::from(*v) - lo) / scale).asinh()).collect();
    let mut sampled_top: Vec<f64> = (0..h).step_by(2)
        .flat_map(|y| (0..w).step_by(2).map(move |x| y * w + x))
        .map(|i| stretched[i])
        .collect();
    let top = percentile(&mut sampled_top, 0.998);
    let maximum = stretched.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let gain = 255.0 / top.max(maximum * 0.3).max(1e-6);
    stretched.into_iter().map(|v| (v * gain).clamp(0.0, 255.0) as u8).collect()
}

#[allow(dead_code)]
pub(super) fn root_sift(descriptors: &mut [[f32; 128]]) {
    for descriptor in descriptors {
        let sum = descriptor.iter().sum::<f32>().max(1e-9);
        for value in descriptor {
            *value = (*value / sum).sqrt();
        }
    }
}

#[allow(dead_code)]
pub(super) fn ratio_matches(reference: &[[f32; 128]], moving: &[[f32; 128]]) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    for (i, descriptor) in reference.iter().enumerate() {
        let mut best = (f64::INFINITY, 0usize);
        let mut second = f64::INFINITY;
        for (j, other) in moving.iter().enumerate() {
            let distance = descriptor.iter().zip(other).map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2)).sum::<f64>();
            if distance < best.0 {
                second = best.0;
                best = (distance, j);
            } else if distance < second {
                second = distance;
            }
        }
        if best.0.is_finite() && (second.is_infinite() || best.0 < 0.64 * second) {
            result.push((i, best.1));
        }
    }
    result
}

fn noise_and_spikes(plane: &Plane, median3: &[f32], median5: &[f32]) -> (f32, Vec<bool>) {
    let (w, h) = (plane.width, plane.height);
    let mut deviations: Vec<_> = plane.values.iter().zip(median3).map(|(x, m)| (x - m).abs()).collect();
    let noise = 1.4826 * median(&mut deviations) + 1e-5;
    let mut spikes = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let v = plane.values[i];
            let mut lo = v;
            let mut hi = v;
            for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let q = plane.values[yy * w + xx];
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
            }
            let spike = (v - median3[i]).abs();
            spikes[i] = (v >= hi || v <= lo)
                && spike > 0.6 * (v - median5[i]).abs()
                && spike > 12.0 * noise;
        }
    }
    (noise, spikes)
}

#[allow(dead_code)]
pub(super) fn without_hot_pixels(planes: &[Plane]) -> Vec<Plane> {
    let Some(first) = planes.first() else { return Vec::new() };
    let (w, h) = (first.width, first.height);
    assert!(planes.iter().all(|p| p.width == w && p.height == h && p.values.len() == w * h));
    let prepared: Vec<_> = planes.iter().map(|plane| {
        let m3 = median_filter(plane, 1);
        let m5 = median_filter(plane, 2);
        let (noise, spikes) = noise_and_spikes(plane, &m3, &m5);
        (m5, noise, spikes)
    }).collect();
    let mut hot = vec![false; w * h];
    for i in 0..hot.len() {
        hot[i] = prepared.iter().filter(|(_, _, spikes)| spikes[i]).count() > (planes.len() / 2).max(1);
    }
    if !hot.iter().any(|v| *v) || hot.iter().filter(|v| **v).count() as f64 / hot.len() as f64 > 0.01 {
        return planes.to_vec();
    }
    planes.iter().zip(prepared).map(|(plane, (m5, noise, _))| {
        let mut result = plane.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let mut near = false;
                for yy in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    for xx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        near |= hot[yy * w + xx];
                    }
                }
                if hot[i] || (near && (plane.values[i] - m5[i]).abs() > 12.0 * noise) {
                    result.values[i] = m5[i];
                }
            }
        }
        result
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_refinement_matches_python_with_exposure_drift() {
        let plane = |dx: f64, dy: f64, gain: f32, offset: f32| Plane {
            width: 64,
            height: 52,
            values: (0..52).flat_map(|y| (0..64).map(move |x| {
                let (x, y) = (x as f64 + dx, y as f64 + dy);
                let value = 0.4 + 0.12 * (0.31 * x + 0.13 * y).sin()
                    + 0.08 * (0.29 * y - 0.11 * x).cos()
                    + 0.06 * (0.09 * x - 0.37 * y).sin();
                gain * value as f32 + offset
            })).collect(),
        };
        let seed = Matrix3::new(1.0, 0.0, 0.4, 0.0, 1.0, -0.2, 0.0, 0.0, 1.0);
        let actual = refine_pair(&plane(0.0, 0.0, 1.0, 0.0), &plane(-0.73, 0.41, 1.04, 0.012), seed, &Control::default()).unwrap();
        let expected = Matrix3::new(
            0.999116974, 0.000586462945, 0.727738263,
            -0.000773054527, 1.00021464, -0.395919587,
            -0.000023144992, 0.0000172673344, 1.0,
        );
        for (x, y) in [(0.0, 0.0), (63.0, 0.0), (0.0, 51.0), (63.0, 51.0), (31.5, 25.5)] {
            let p = nalgebra::Vector3::new(x, y, 1.0);
            let (a, b) = (actual * p, expected * p);
            assert!((a / a.z - b / b.z).norm() < 0.002, "{actual}");
        }
    }

    #[test]
    fn area_pyramid_crops_odd_edges_and_preserves_pixel_centres() {
        let plane = Plane {
            width: 5,
            height: 3,
            values: (0..15).map(|v| v as f32).collect(),
        };
        let half = half_area(&plane);
        assert_eq!((half.width, half.height), (2, 1));
        assert_eq!(half.values, vec![3.0, 5.0]);
        let t = level_transform(2);
        let p = t * nalgebra::Vector3::new(2.0, 3.0, 1.0);
        assert_eq!(p, nalgebra::Vector3::new(9.5, 13.5, 1.0));
        let w = Matrix3::new(1.02, -0.03, 5.0, 0.04, 0.98, -3.0, 0.0001, -0.0002, 1.0);
        let level = t.try_inverse().unwrap() * w * t;
        assert!((t * level * t.try_inverse().unwrap() - w).norm() < 1e-12);
    }

    #[test]
    fn feature_stretch_matches_python_samples() {
        let (width, height) = (20, 16);
        let values = (0..height).flat_map(|y| (0..width).map(move |x| {
            (0.15 + 0.003 * x as f64 + 0.002 * y as f64
                + 0.02 * (x as f64 * 0.8 + y as f64 * 0.31).sin()) as f32
        })).collect();
        let view = feature_view(&Plane { width, height, values });
        let indices = [0, 1, 6, 50, 101, 170, 258, 319];
        let expected = [15, 61, 0, 178, 104, 119, 221, 255];
        for (i, v) in indices.into_iter().zip(expected) {
            assert_eq!(view[i], v);
        }
    }

    #[test]
    fn root_sift_and_ratio_filter_handle_zero_and_ambiguous_descriptors() {
        let mut descriptors = [[0.0f32; 128]; 3];
        descriptors[1][0] = 9.0;
        descriptors[1][1] = 16.0;
        descriptors[2][0] = 1.0;
        root_sift(&mut descriptors);
        assert_eq!(descriptors[0], [0.0; 128]);
        assert!((descriptors[1][0] - 0.6).abs() < 1e-6);
        assert!((descriptors[1][1] - 0.8).abs() < 1e-6);
        let matched = ratio_matches(&descriptors, &[descriptors[0], descriptors[2]]);
        assert_eq!(matched, vec![(0, 0), (2, 1)]);
        assert!(ratio_matches(&[descriptors[2]], &[descriptors[2], descriptors[2]]).is_empty());
        assert!(ratio_matches(&[descriptors[2]], &[]).is_empty());
    }

    #[test]
    fn repairs_stationary_hot_pixel_but_preserves_moving_spikes() {
        let (w, h) = (32, 32);
        let input: Vec<_> = (0..4).map(|frame| {
            let mut values = vec![0.2; w * h];
            values[10 * w + 10] = 0.9;
            values[(20 + frame) * w + 22] = 0.8;
            Plane { width: w, height: h, values }
        }).collect();
        let output = without_hot_pixels(&input);
        for frame in 0..4 {
            assert_eq!(output[frame].values[10 * w + 10], 0.2);
            assert_eq!(output[frame].values[(20 + frame) * w + 22], 0.8);
        }
    }

    #[test]
    fn dense_spikes_do_not_trigger_repair() {
        let (w, h) = (32, 32);
        let mut values = vec![0.2; w * h];
        for y in (4..28).step_by(4) {
            for x in (4..28).step_by(4) {
                values[y * w + x] = 0.9;
            }
        }
        let planes = vec![Plane { width: w, height: h, values }; 4];
        assert_eq!(without_hot_pixels(&planes)[0].values, planes[0].values);
    }
}
