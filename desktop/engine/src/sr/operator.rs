use nalgebra::Matrix3;
use rayon::prelude::*;

use crate::{EngineError, Result, RgbImage, raw::CfaPattern};

#[derive(Clone)]
struct Tap {
    source: usize,
    indices: [usize; 4],
    weights: [f32; 4],
}

#[derive(Clone)]
pub struct MeasurementOperator {
    lr: (usize, usize),
    hr: (usize, usize),
    ratio: f64,
    kernels: [Vec<f32>; 3],
    colour: [[f32; 3]; 3],
    taps: Vec<Vec<Tap>>,
}

impl MeasurementOperator {
    pub fn new(
        lr: (usize, usize),
        hr: (usize, usize),
        ratio: f64,
        pattern: &CfaPattern,
        transforms: &[[[f64; 3]; 3]],
        sigmas: [f64; 3],
        colour: [[f64; 3]; 3],
    ) -> Result<Self> {
        if lr.0 == 0 || lr.1 == 0 || hr.0 < 2 || hr.1 < 2
            || !ratio.is_finite() || !(1.0..=4.0).contains(&ratio)
            || pattern.width == 0 || pattern.height == 0
            || pattern.width.checked_mul(pattern.height) != Some(pattern.channels.len())
            || pattern.channels.iter().any(|&c| c > 2)
            || transforms.is_empty()
            || sigmas.iter().any(|s| !s.is_finite() || *s < 0.0 || *s > 10.0)
            || colour.iter().flatten().any(|v| !v.is_finite())
            || lr.0.checked_mul(lr.1).is_none()
            || hr.0.checked_mul(hr.1).and_then(|v| v.checked_mul(3)).is_none()
        {
            return Err(EngineError::Invalid("invalid measurement operator geometry".into()));
        }
        let kernels = sigmas.map(|s| psf(ratio, s));
        let mut taps = Vec::with_capacity(transforms.len());
        for transform in transforms {
            let m = Matrix3::from_fn(|r, c| transform[r][c]);
            if m.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::Invalid("non-finite transform".into()));
            }
            let inverse = m.try_inverse().ok_or_else(|| EngineError::Invalid("singular transform".into()))?;
            let mut frame = Vec::with_capacity(lr.0 * lr.1);
            for y in 0..lr.1 {
                for x in 0..lr.0 {
                    let d = inverse[(2, 0)] * x as f64 + inverse[(2, 1)] * y as f64 + inverse[(2, 2)];
                    if d.abs() < 1e-12 { continue; }
                    let u = ((inverse[(0, 0)] * x as f64 + inverse[(0, 1)] * y as f64 + inverse[(0, 2)]) / d + 0.5) * ratio - 0.5;
                    let v = ((inverse[(1, 0)] * x as f64 + inverse[(1, 1)] * y as f64 + inverse[(1, 2)]) / d + 0.5) * ratio - 0.5;
                    if !u.is_finite() || !v.is_finite() || u < 0.0 || v < 0.0 || u >= (hr.0 - 1) as f64 || v >= (hr.1 - 1) as f64 { continue; }
                    let (ix, iy) = (u.floor() as usize, v.floor() as usize);
                    let (fx, fy) = ((u - ix as f64) as f32, (v - iy as f64) as f32);
                    let c = pattern.channel(x, y);
                    let base = (iy * hr.0 + ix) * 3 + c;
                    frame.push(Tap {
                        source: y * lr.0 + x,
                        indices: [base, base + 3, base + hr.0 * 3, base + hr.0 * 3 + 3],
                        weights: [(1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy],
                    });
                }
            }
            taps.push(frame);
        }
        Ok(Self { lr, hr, ratio, kernels, colour: colour.map(|r| r.map(|v| v as f32)), taps })
    }

    pub fn kernels(&self) -> &[Vec<f32>; 3] { &self.kernels }

    pub fn matched_psf(mut self, sigmas: [f64; 3]) -> Result<Self> {
        if sigmas.iter().any(|s| !s.is_finite() || *s < 0.0 || *s > 10.0) {
            return Err(EngineError::Invalid("invalid matched PSF".into()));
        }
        let ratio = self.ratio;
        self.kernels = sigmas.map(|s| {
            let sigma = (ratio * ratio / 12.0 + (s * ratio).powi(2) - 1.0 / 6.0).max(0.01).sqrt();
            let radius = (3.0 * sigma).ceil().max(1.0) as isize;
            let weights: Vec<_> = (-radius..=radius).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()).collect();
            let total: f64 = weights.iter().sum();
            weights.into_iter().map(|w| (w / total) as f32).collect()
        });
        Ok(self)
    }

    pub fn valid_masks(&self) -> Vec<Vec<bool>> {
        self.taps.iter().map(|frame| {
            let mut mask = vec![false; self.lr.0 * self.lr.1];
            for tap in frame { mask[tap.source] = true; }
            mask
        }).collect()
    }

    pub fn absolute_colour(&self) -> Self {
        let mut copy = self.clone();
        copy.colour = copy.colour.map(|row| row.map(f32::abs));
        copy
    }

    pub fn camera_field(&self, image: &RgbImage) -> Result<RgbImage> {
        if (image.width, image.height) != self.hr || image.pixels.len() != self.hr.0 * self.hr.1 {
            return Err(EngineError::Invalid("measurement image dimensions do not match".into()));
        }
        let blurred = self.blur(image.pixels.as_flattened(), false);
        let pixels = blurred.chunks_exact(3).map(|p| {
            self.colour.map(|row| row[0] * p[0] + row[1] * p[1] + row[2] * p[2])
        }).collect();
        Ok(RgbImage { width: self.hr.0, height: self.hr.1, pixels })
    }

    pub fn sample_camera(&self, camera: &RgbImage) -> Result<Vec<Vec<f32>>> {
        if (camera.width, camera.height) != self.hr || camera.pixels.len() != self.hr.0 * self.hr.1 {
            return Err(EngineError::Invalid("camera image dimensions do not match".into()));
        }
        let camera = camera.pixels.as_flattened();
        Ok(self.taps.par_iter().map(|frame| {
            let mut out = vec![0.0; self.lr.0 * self.lr.1];
            for tap in frame {
                out[tap.source] = (0..4).map(|i| tap.weights[i] * camera[tap.indices[i]]).sum();
            }
            out
        }).collect())
    }

    pub fn forward(&self, image: &RgbImage) -> Result<Vec<Vec<f32>>> {
        self.sample_camera(&self.camera_field(image)?)
    }

    pub fn adjoint(&self, frames: &[Vec<f32>]) -> Result<RgbImage> {
        if frames.len() != self.taps.len() || frames.iter().any(|f| f.len() != self.lr.0 * self.lr.1) {
            return Err(EngineError::Invalid("measurement frame dimensions do not match".into()));
        }
        let mut total = vec![0.0f32; self.hr.0 * self.hr.1 * 3];
        for (frame, taps) in frames.iter().zip(&self.taps) {
            let mut accum = vec![0.0f64; total.len()];
            for tap in taps {
                for i in 0..4 {
                    accum[tap.indices[i]] += frame[tap.source] as f64 * tap.weights[i] as f64;
                }
            }
            for (target, value) in total.iter_mut().zip(accum) { *target += value as f32; }
        }
        let rgb: Vec<f32> = total.chunks_exact(3).flat_map(|p| {
            std::array::from_fn::<_, 3, _>(|c| (0..3).map(|k| self.colour[k][c] * p[k]).sum())
        }).collect();
        let out = self.blur(&rgb, true);
        Ok(RgbImage { width: self.hr.0, height: self.hr.1, pixels: out.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect() })
    }

    fn blur(&self, input: &[f32], adjoint: bool) -> Vec<f32> {
        let (w, h) = self.hr;
        let mut a = input.to_vec();
        let axes = if adjoint { [1, 0] } else { [0, 1] };
        for axis in axes {
            let mut b = vec![0.0; a.len()];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let i = (y * w + x) * 3 + c;
                        let k = &self.kernels[c];
                        let radius = (k.len() / 2) as isize;
                        for (n, &weight) in k.iter().enumerate() {
                            let d = n as isize - radius;
                            let xx = if axis == 0 { (x as isize + d).clamp(0, w as isize - 1) as usize } else { x };
                            let yy = if axis == 1 { (y as isize + d).clamp(0, h as isize - 1) as usize } else { y };
                            let j = (yy * w + xx) * 3 + c;
                            if adjoint { b[j] += weight * a[i]; } else { b[i] += weight * a[j]; }
                        }
                    }
                }
            }
            a = b;
        }
        a
    }
}

fn psf(ratio: f64, sigma: f64) -> Vec<f32> {
    let radius = (0.5 * ratio - 0.5).ceil() as isize;
    let mut aperture: Vec<f64> = (-radius..=radius).map(|x| {
        (f64::min(x as f64 + 0.5, ratio * 0.5) - f64::max(x as f64 - 0.5, -ratio * 0.5)).max(0.0)
    }).collect();
    let sum: f64 = aperture.iter().sum();
    for x in &mut aperture { *x /= sum; }
    let sigma = sigma * ratio;
    if sigma <= 1e-4 { return aperture.into_iter().map(|v| v as f32).collect(); }
    let r = (3.0 * sigma).ceil().max(1.0) as isize;
    let mut gaussian: Vec<f64> = (-r..=r).map(|x| (-0.5 * (x as f64 / sigma).powi(2)).exp()).collect();
    let sum: f64 = gaussian.iter().sum();
    for x in &mut gaussian { *x /= sum; }
    let mut kernel = vec![0.0; aperture.len() + gaussian.len() - 1];
    for (i, a) in aperture.iter().enumerate() {
        for (j, g) in gaussian.iter().enumerate() { kernel[i + j] += a * g; }
    }
    let sum: f64 = kernel.iter().sum();
    kernel.into_iter().map(|v| (v / sum) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_geometry_and_singular_transforms() {
        let pattern = CfaPattern { width: 2, height: 2, channels: vec![0, 1, 1, 2] };
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert!(MeasurementOperator::new((2, 2), (4, 4), 2.0, &pattern, &[[[0.0; 3]; 3]], [0.5; 3], identity).is_err());
        assert!(MeasurementOperator::new((2, 2), (4, 4), f64::NAN, &pattern, &[identity], [0.5; 3], identity).is_err());
        let operator = MeasurementOperator::new((2, 2), (4, 4), 2.0, &pattern, &[identity], [0.5; 3], identity).unwrap();
        assert!(operator.adjoint(&[vec![0.0; 3]]).is_err());
        assert!(operator.forward(&RgbImage { width: 1, height: 1, pixels: vec![[0.0; 3]] }).is_err());
    }

    #[test]
    fn forward_and_adjoint_agree_for_projective_frames_and_replicated_edges() {
        let pattern = CfaPattern { width: 2, height: 2, channels: vec![2, 1, 1, 0] };
        let transforms = [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.01, -0.4], [-0.02, 1.0, 0.6], [0.0004, -0.0002, 1.0]],
        ];
        let colour = [[0.9, 0.07, 0.03], [0.04, 0.92, 0.04], [0.03, 0.11, 0.86]];
        let op = MeasurementOperator::new((8, 6), (12, 9), 1.5, &pattern, &transforms, [0.4, 0.5, 0.7], colour).unwrap();
        let image = RgbImage {
            width: 12,
            height: 9,
            pixels: (0..108).map(|i| std::array::from_fn(|c| ((i * 7 + c * 11) % 31) as f32 / 31.0)).collect(),
        };
        let frames: Vec<Vec<f32>> = (0..2).map(|frame| {
            (0..48).map(|i| (((i * 13 + frame * 5) % 37) as f32 - 18.0) / 37.0).collect()
        }).collect();
        let predicted = op.forward(&image).unwrap();
        let adjoint = op.adjoint(&frames).unwrap();
        let lhs: f64 = predicted.iter().flatten().zip(frames.iter().flatten()).map(|(&a, &b)| a as f64 * b as f64).sum();
        let rhs: f64 = image.pixels.as_flattened().iter().zip(adjoint.pixels.as_flattened()).map(|(&a, &b)| a as f64 * b as f64).sum();
        assert!((lhs - rhs).abs() < 2e-6, "{lhs} != {rhs}");
    }
}
