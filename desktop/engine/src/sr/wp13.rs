use crate::{Control, EngineError, Result, RgbImage, Stage, raw::CfaPattern};

use super::operator::MeasurementOperator;

#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub initial: &'a RgbImage,
    pub start: Option<&'a RgbImage>,
    pub mosaics: &'a [Vec<f32>],
    pub lr_size: (usize, usize),
    pub pattern: &'a CfaPattern,
    pub transforms: &'a [[[f64; 3]; 3]],
    pub weights: &'a [f64],
    pub colour: [[f64; 3]; 3],
    pub ratio: f64,
    pub lens_sigma: [f64; 3],
    pub reference: usize,
    pub noise: Option<(f64, f64, f64)>,
}

#[derive(Clone, Copy)]
pub struct Options {
    pub iterations: usize,
    pub tolerance: f64,
    pub luma_weight: f64,
    pub chroma_weight: f64,
    pub nyquist_weight: f64,
    pub blind_weight: f64,
    pub huber_kappa: f64,
    pub history: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { iterations: 35, tolerance: 1e-4, luma_weight: 0.25, chroma_weight: 0.04, nyquist_weight: 0.06, blind_weight: 0.0, huber_kappa: 3.0, history: 5 }
    }
}

pub struct Solution {
    pub image: RgbImage,
    pub iterations: usize,
    pub objective: f64,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n == 0 { 0.0 } else if n % 2 == 1 { values[n / 2] } else { (values[n / 2 - 1] + values[n / 2]) * 0.5 }
}

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    let position = fraction * (values.len() - 1) as f64;
    let index = position.floor() as usize;
    let next = (index + 1).min(values.len() - 1);
    values[index] + position.fract() * (values[next] - values[index])
}

pub fn estimate_noise(mosaic: &[f32], size: (usize, usize), pattern: &CfaPattern) -> Result<(f64, f64, f64)> {
    if size.0 == 0 || size.1 == 0 || size.0.checked_mul(size.1) != Some(mosaic.len())
        || mosaic.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::Invalid("invalid noise estimation data".into()));
    }
    if !pattern.is_bayer() {
        return Err(EngineError::Invalid("automatic WP13 noise estimation requires Bayer data".into()));
    }
    let green = pattern.channels.iter().position(|&c| c == 1)
        .ok_or_else(|| EngineError::Invalid("Bayer pattern has no green site".into()))?;
    let (gx, gy) = (green % 2, green / 2);
    let (w, h) = ((size.0 - gx).div_ceil(2), (size.1 - gy).div_ceil(2));
    let mut responses = Vec::new();
    let mut valid = Vec::new();
    if w >= 3 && h >= 3 {
        let get = |x, y| mosaic[(gy + 2 * y) * size.0 + gx + 2 * x] as f64;
        for y in 1..h-1 {
            for x in 1..w-1 {
                let lap = get(x-1,y-1) - 2.0*get(x,y-1) + get(x+1,y-1)
                    - 2.0*get(x-1,y) + 4.0*get(x,y) - 2.0*get(x+1,y)
                    + get(x-1,y+1) - 2.0*get(x,y+1) + get(x+1,y+1);
                responses.push(lap.abs());
                let center = get(x,y);
                if center > 0.01 && center < 0.9 {
                    let dx = 0.5 * (get(x+1,y)-get(x-1,y));
                    let dy = 0.5 * (get(x,y+1)-get(x,y-1));
                    valid.push((center,lap.abs(),dx.hypot(dy)));
                }
            }
        }
    }
    if w < 12 || h < 12 {
        let sigma = if responses.is_empty() { 1e-4 } else {
            responses.iter().sum::<f64>() / responses.len() as f64 * (std::f64::consts::PI * 0.5).sqrt() / 6.0
        }.max(5e-4);
        return Ok((sigma * sigma, 0.0, sigma));
    }
    if valid.len() < 256 {
        let mad = if responses.is_empty() { 1e-3 } else { median(&mut responses) };
        let sigma = (mad / (6.0 * 0.67448975)).max(5e-4);
        return Ok((sigma*sigma, 0.0, sigma));
    }
    let threshold = percentile(&mut valid.iter().map(|v| v.2).collect::<Vec<_>>(), 0.6).max(1e-6);
    let quiet: Vec<_> = valid.into_iter().filter(|v| v.2 <= threshold).collect();
    let values: Vec<_> = quiet.iter().map(|v| v.0).collect();
    let sigma_all = (median(&mut quiet.iter().map(|v| v.1).collect::<Vec<_>>()) / (6.0 * 0.67448975)).max(3e-4);
    let med_y = median(&mut values.clone());
    let edges = (0..=5).map(|i| percentile(&mut values.clone(), i as f64 / 5.0)).collect::<Vec<_>>();
    let mut pairs = Vec::new();
    for i in 0..5 {
        let bin: Vec<_> = quiet.iter().filter(|v| v.0 >= edges[i] && v.0 <= edges[i+1]).collect();
        if bin.len() >= 64 {
            let sigma = (median(&mut bin.iter().map(|v| v.1).collect::<Vec<_>>()) / (6.0 * 0.67448975)).max(2e-4);
            pairs.push((median(&mut bin.iter().map(|v| v.0).collect::<Vec<_>>()), sigma*sigma));
        }
    }
    if pairs.len() >= 3 && pairs.last().unwrap().0 - pairs.first().unwrap().0 >= 0.04 {
        let mean_x = pairs.iter().map(|v| v.0).sum::<f64>() / pairs.len() as f64;
        let mean_y = pairs.iter().map(|v| v.1).sum::<f64>() / pairs.len() as f64;
        let denominator = pairs.iter().map(|v| (v.0-mean_x).powi(2)).sum::<f64>();
        let mut b = pairs.iter().map(|v| (v.0-mean_x)*(v.1-mean_y)).sum::<f64>() / denominator;
        let mut a = mean_y-b*mean_x;
        if b < 0.0 { b = 0.0; a = median(&mut pairs.iter().map(|v| v.1).collect::<Vec<_>>()); }
        if a < 1e-8 {
            a = 1e-8;
            b = (pairs.iter().map(|v| v.0*(v.1-a).max(0.0)).sum::<f64>()
                / pairs.iter().map(|v| v.0*v.0).sum::<f64>().max(1e-12)).max(0.0);
        }
        return Ok((a,b,(a+b*med_y.max(0.0)).sqrt().max(3e-4)));
    }
    Ok((sigma_all*sigma_all, 0.0, sigma_all))
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

struct Objective<'a> {
    op: MeasurementOperator,
    data: &'a [Vec<f32>],
    masks: Vec<Vec<bool>>,
    inv_sigma: Vec<Vec<f32>>,
    weights: Vec<f64>,
    inv_diag: Vec<f32>,
    wx: Vec<f32>,
    wy: Vec<f32>,
    size: (usize, usize),
    eps: f32,
    lambda: [f32; 3],
    kappa: f32,
    blind: Vec<f32>,
    blind_lambda: f32,
}

impl Objective<'_> {
    fn evaluate(&self, x: &[f32]) -> Result<(f64, Vec<f32>)> {
        let (w, h) = self.size;
        let image = RgbImage { width: w, height: h, pixels: x.chunks_exact(3).map(|v| [v[0], v[1], v[2]]).collect() };
        let predictions = self.op.forward(&image)?;
        let mut residuals = Vec::with_capacity(self.data.len());
        let mut value = 0.0f64;
        let inv_k2 = 1.0 / (self.kappa * self.kappa);
        for (i, prediction) in predictions.iter().enumerate() {
            let mut residual = vec![0.0; prediction.len()];
            for j in 0..prediction.len() {
                if self.masks[i][j] {
                    let u = (prediction[j] - self.data[i][j]) * self.inv_sigma[i][j];
                    let rt = (1.0 + u * u * inv_k2).sqrt();
                    value += self.weights[i] * (self.kappa * self.kappa * (rt - 1.0)) as f64;
                    residual[j] = u / rt * self.inv_sigma[i][j] * self.weights[i] as f32;
                }
            }
            residuals.push(residual);
        }
        let mut gradient = self.op.adjoint(&residuals)?.pixels.into_iter().flatten().collect::<Vec<_>>();
        let luma = |i: usize| 0.2126 * x[3*i] + 0.7152 * x[3*i+1] + 0.0722 * x[3*i+2];
        for y in 0..h {
            for xx in 0..w {
                let i = y*w+xx;
                let v = luma(i);
                let dx = if xx+1 < w { luma(i+1)-v } else { 0.0 };
                let dy = if y+1 < h { luma(i+w)-v } else { 0.0 };
                let norm = (dx*dx + dy*dy + self.eps*self.eps).sqrt();
                value += self.lambda[0] as f64 * (norm - self.eps) as f64;
                for (j, d) in [(i+1, dx), (i+w, dy)] {
                    if d == 0.0 { continue; }
                    let g = self.lambda[0] * d / norm;
                    for (c, factor) in [0.2126f32, 0.7152, 0.0722].into_iter().enumerate() {
                        gradient[3*i+c] -= g*factor;
                        gradient[3*j+c] += g*factor;
                    }
                }
                for (next, weight) in [
                    (if xx+1 < w { Some(i+1) } else { None }, self.wx[i]),
                    (if y+1 < h { Some(i+w) } else { None }, self.wy[i]),
                ] {
                    if let Some(j) = next {
                        for c in [0, 2] {
                            let d = (x[3*j+c]-x[3*j+1]) - (x[3*i+c]-x[3*i+1]);
                            value += 0.5 * self.lambda[1] as f64 * (weight*d*d) as f64;
                            let g = self.lambda[1] * weight * d;
                            gradient[3*i+c] -= g;
                            gradient[3*i+1] += g;
                            gradient[3*j+c] += g;
                            gradient[3*j+1] -= g;
                        }
                    }
                }
                if xx+1 < w && y+1 < h {
                    for c in 0..3 {
                        let indices = [3*i+c, 3*(i+1)+c, 3*(i+w)+c, 3*(i+w+1)+c];
                        let d = 0.25 * (x[indices[0]] - x[indices[1]] - x[indices[2]] + x[indices[3]]);
                        value += 0.5 * self.lambda[2] as f64 * (d*d) as f64;
                        let g = self.lambda[2] * 0.25 * d;
                        gradient[indices[0]] += g;
                        gradient[indices[1]] -= g;
                        gradient[indices[2]] -= g;
                        gradient[indices[3]] += g;
                    }
                }
            }
        }
        if self.blind_lambda > 0.0 {
            let radius = (self.blind.len()/2) as isize;
            for axis in 0..2 {
                let mut blurred=vec![0.0f32;x.len()];
                for y in 0..h { for col in 0..w { for c in 0..3 {
                    let i=(y*w+col)*3+c;
                    for (k,&weight) in self.blind.iter().enumerate() {
                        let offset=k as isize-radius;
                        let (xx,yy)=if axis==0 {(col as isize,y as isize+offset)} else {(col as isize+offset,y as isize)};
                        if xx>=0 && yy>=0 && xx<w as isize && yy<h as isize {
                            blurred[i]+=weight*x[(yy as usize*w+xx as usize)*3+c];
                        }
                    }
                    value+=0.5*self.blind_lambda as f64*(blurred[i]*blurred[i]) as f64;
                }}}
                for y in 0..h { for col in 0..w { for c in 0..3 {
                    let i=(y*w+col)*3+c;
                    let mut grad=0.0;
                    for (k,&weight) in self.blind.iter().enumerate() {
                        let offset=k as isize-radius;
                        let (xx,yy)=if axis==0 {(col as isize,y as isize+offset)} else {(col as isize+offset,y as isize)};
                        if xx>=0 && yy>=0 && xx<w as isize && yy<h as isize {
                            grad+=weight*blurred[(yy as usize*w+xx as usize)*3+c];
                        }
                    }
                    gradient[i]+=self.blind_lambda*grad;
                }}}
            }
        }
        Ok((value, gradient))
    }
}

pub fn solve(input: &Inputs<'_>, options: &Options, control: &Control) -> Result<Solution> {
    let (w, h) = (input.initial.width, input.initial.height);
    let n = input.mosaics.len();
    if n == 0 || input.reference >= n || input.transforms.len() != n || input.weights.len() != n
        || input.mosaics.iter().any(|v| v.len() != input.lr_size.0.saturating_mul(input.lr_size.1) || v.iter().any(|v| !v.is_finite()))
        || input.weights.iter().any(|v| !v.is_finite() || *v <= 0.0)
        || input.initial.pixels.len() != w.saturating_mul(h)
        || input.initial.pixels.iter().flatten().any(|v| !v.is_finite())
        || input.start.is_some_and(|v| (v.width,v.height) != (w,h) || v.pixels.len() != w.saturating_mul(h) || v.pixels.iter().flatten().any(|x| !x.is_finite()))
        || options.iterations > 500 || options.history == 0 || options.history > 32
        || [options.tolerance, options.luma_weight, options.chroma_weight, options.nyquist_weight, options.blind_weight, options.huber_kappa].iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(EngineError::Invalid("invalid WP13 inputs".into()));
    }
    let op = MeasurementOperator::new(input.lr_size, (w,h), input.ratio, input.pattern, input.transforms, input.lens_sigma, input.colour)?.matched_psf(input.lens_sigma)?;
    let masks = op.valid_masks();
    let noise = match input.noise { Some(n) => n, None => estimate_noise(&input.mosaics[input.reference], input.lr_size, input.pattern)? };
    let (a,b,sigma) = noise;
    if !a.is_finite() || !b.is_finite() || !sigma.is_finite() || a < 0.0 || b < 0.0 || sigma < 1e-8 {
        return Err(EngineError::Invalid("invalid WP13 noise model".into()));
    }
    let mut x = input.initial.pixels.as_flattened().iter().map(|v| v.clamp(0.0, 1.0)).collect::<Vec<_>>();
    let start = RgbImage { width: w, height: h, pixels: x.chunks_exact(3).map(|v| [v[0],v[1],v[2]]).collect() };
    let predicted = op.forward(&start)?;
    let mean_weight = input.weights.iter().sum::<f64>() / n as f64;
    let mut weights: Vec<f64> = input.weights.iter().map(|w| w / mean_weight).collect();
    let mut inv_sigma = Vec::with_capacity(n);
    let mut medians = Vec::with_capacity(n);
    for i in 0..n {
        let mut samples = Vec::new();
        let mut inv = Vec::with_capacity(predicted[i].len());
        for j in 0..predicted[i].len() {
            let variance = a as f32 + b as f32 * predicted[i][j].clamp(0.0, 1.0);
            let sig = variance.max(1e-8).sqrt().clamp((0.75*sigma).max(1e-4) as f32, (1.5*sigma).max(2e-4) as f32);
            let inv_s = 1.0 / sig;
            if masks[i][j] { samples.push(((predicted[i][j] - input.mosaics[i][j]) * inv_s).abs() as f64); }
            inv.push(inv_s);
        }
        medians.push(if samples.is_empty() { 1.0 } else { median(&mut samples) });
        inv_sigma.push(inv);
    }
    if n > 2 {
        let burst = median(&mut medians.clone());
        if burst > 1e-6 {
            for i in 0..n {
                let ratio = medians[i] / burst;
                if i != input.reference && ratio > 1.25 { weights[i] /= 1.0 + (ratio - 1.25).powi(2); }
            }
            let mean = weights.iter().sum::<f64>() / n as f64;
            for weight in &mut weights { *weight /= mean; }
        }
    }
    let n_eff = input.weights.iter().sum::<f64>() / mean_weight / (input.ratio * input.ratio).max(1.0);
    let eps = (0.5*sigma).max(5e-4);
    let lambda = [(options.luma_weight * n_eff.max(0.25).sqrt() / sigma) as f32,
        (options.chroma_weight * n_eff / (sigma*sigma)) as f32,
        (options.nyquist_weight * n_eff / (sigma*sigma)) as f32];
    let maps: Vec<Vec<f32>> = (0..n).map(|i| inv_sigma[i].iter().enumerate().map(|(j, &v)| {
        if masks[i][j] { v*v*weights[i] as f32 } else { 0.0 }
    }).collect()).collect();
    let diagonal = op.absolute_colour().adjoint(&maps)?;
    let prior = (lambda[0] as f64 / eps.max(1e-4) + 4.0*lambda[1] as f64 + 0.25*lambda[2] as f64) as f32;
    let inv_diag = diagonal.pixels.as_flattened().iter().map(|v| 1.0 / (v + prior).max(1.0)).collect();
    let tau = (3.0*sigma).max(0.015) as f32;
    let mut wx = vec![0.0; w*h];
    let mut wy = vec![0.0; w*h];
    let luminance = |i: usize| 0.2126*x[i*3] + 0.7152*x[i*3+1] + 0.0722*x[i*3+2];
    for y in 0..h { for col in 0..w {
        let i=y*w+col;
        if col+1<w { let d=luminance(i+1)-luminance(i); wx[i]=1.0/(1.0+d*d/(tau*tau)); }
        if y+1<h { let d=luminance(i+w)-luminance(i); wy[i]=1.0/(1.0+d*d/(tau*tau)); }
    }}
    let mut blind=Vec::new();
    if options.blind_weight>0.0 {
        let order=if input.ratio<=2.0 {16} else {(4.0*input.ratio*input.ratio/2.0).ceil() as usize*2};
        let mut binomial=vec![1.0f64];
        for _ in 0..order {
            let mut next=vec![0.0;binomial.len()+1];
            for (i,&v) in binomial.iter().enumerate() { next[i]+=0.5*v; next[i+1]+=0.5*v; }
            binomial=next;
        }
        let cosine:Vec<_>=(0..=order).map(|i| (2.0*std::f64::consts::PI*(i as f64-order as f64/2.0)/input.ratio).cos()).collect();
        let sum: f64=binomial.iter().zip(&cosine).map(|(a,b)| a*b).sum();
        let filter:Vec<_>=binomial.iter().zip(&cosine).map(|(a,b)| a*(b-sum)).collect();
        let norm:f64=filter.iter().zip(&cosine).map(|(a,b)| a*b).sum();
        blind=filter.into_iter().map(|v| (v/norm) as f32).collect();
    }
    let objective = Objective { op, data: input.mosaics, masks, inv_sigma, weights, inv_diag, wx, wy, size:(w,h), eps:eps as f32, lambda, kappa:options.huber_kappa.max(0.5) as f32, blind, blind_lambda:(options.blind_weight*n_eff/(sigma*sigma)) as f32 };
    if let Some(start) = input.start {
        x = start.pixels.as_flattened().iter().map(|v| v.clamp(0.0,1.0)).collect();
    }
    let (mut value, mut gradient) = objective.evaluate(&x)?;
    let mut history: Vec<(Vec<f32>, Vec<f32>, f64)> = Vec::new();
    let mut iterations = 0;
    for iteration in 0..options.iterations {
        control.check()?;
        control.report(Stage::Solve, iteration as f32 / options.iterations as f32)?;
        iterations = iteration + 1;
        let mut q = gradient.clone();
        let mut alphas = Vec::new();
        for (s,y,rho) in history.iter().rev() {
            let alpha = rho * dot(s, &q);
            alphas.push(alpha);
            for (q,y) in q.iter_mut().zip(y) { *q -= alpha as f32 * y; }
        }
        let gamma = if let Some((s,y,_)) = history.last() {
            let yhy: f64 = y.iter().zip(&objective.inv_diag).map(|(&v,&d)| v as f64 * v as f64 * d as f64).sum();
            (dot(s,y)/yhy.max(1e-12)).clamp(1e-3,1e3)
        } else { 1.0 };
        let mut direction: Vec<f32> = q.iter().zip(&objective.inv_diag).map(|(&q,&d)| gamma as f32*d*q).collect();
        for ((s,y,rho),alpha) in history.iter().zip(alphas.iter().rev()) {
            let beta = rho * dot(y,&direction);
            for (r,s) in direction.iter_mut().zip(s) { *r += (alpha-beta) as f32 * s; }
        }
        for (i,p) in direction.iter_mut().enumerate() {
            *p = -*p;
            if (x[i] <= 0.0 && gradient[i] > 0.0) || (x[i] >= 1.0 && gradient[i] < 0.0) { *p=0.0; }
        }
        if dot(&direction,&gradient) >= 0.0 {
            history.clear();
            for i in 0..x.len() {
                direction[i] = if (x[i] <= 0.0 && gradient[i] > 0.0) || (x[i] >= 1.0 && gradient[i] < 0.0) { 0.0 } else { -objective.inv_diag[i]*gradient[i] };
            }
            if dot(&direction,&gradient) >= -1e-18 { break; }
        }
        let mut accepted = None;
        let mut alpha = 1.0f32;
        for _ in 0..8 {
            let candidate: Vec<_> = x.iter().zip(&direction).map(|(&x,&p)| (x+alpha*p).clamp(0.0,1.0)).collect();
            let (next_value,next_gradient) = objective.evaluate(&candidate)?;
            let step: Vec<_> = candidate.iter().zip(&x).map(|(&a,&b)| a-b).collect();
            if next_value <= value + 1e-4 * dot(&gradient,&step).min(0.0) + 1e-12 {
                accepted = Some((candidate,next_value,next_gradient,step));
                break;
            }
            alpha *= 0.5;
        }
        let Some((candidate,next_value,next_gradient,step)) = accepted else {
            if !history.is_empty() { history.clear(); continue; }
            break;
        };
        let y: Vec<_> = next_gradient.iter().zip(&gradient).map(|(&a,&b)| a-b).collect();
        let sn = dot(&step,&step).sqrt();
        let relative_step = sn / (dot(&x,&x).sqrt()+1e-8);
        let relative_value = (value-next_value).abs()/value.abs().max(1e-12);
        let sy = dot(&step,&y);
        if sy > 1e-10*sn*dot(&y,&y).sqrt() {
            if history.len() >= options.history { history.remove(0); }
            history.push((step,y,1.0/sy));
        }
        x=candidate; value=next_value; gradient=next_gradient;
        if iteration >= 5 && (relative_step < options.tolerance || relative_value < 1e-5) { break; }
    }
    control.report(Stage::Solve, 1.0)?;
    Ok(Solution { image: RgbImage { width:w, height:h, pixels:x.chunks_exact(3).map(|v| [v[0],v[1],v[2]]).collect() }, iterations, objective:value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_estimation_matches_python_for_small_and_large_planes() {
        let pattern = CfaPattern { width: 2, height: 2, channels: vec![2, 1, 1, 0] };
        for (h, w, expected) in [
            (20, 22, (0.0011553435542851862, 0.0, 0.03399034501568329)),
            (80, 96, (0.002491434416981222, 1.8765146970185483e-9, 0.04991427862849275)),
            (120, 136, (0.0024914356512915105, 5.255952270506788e-9, 0.04991430554342796)),
        ] {
            let data: Vec<_> = (0..h).flat_map(|y| (0..w).map(move |x| {
                ((x*19+y*37)%101) as f32 / 1000.0 + ((x+y) as f64 / (w+h) as f64) as f32 * 0.6 + 0.08
            })).collect();
            let actual = estimate_noise(&data, (w,h), &pattern).unwrap();
            assert!((actual.0-expected.0).abs() < 1e-8, "{actual:?}");
            assert!((actual.1-expected.1).abs() < 1e-8, "{actual:?}");
            assert!((actual.2-expected.2).abs() < 1e-7, "{actual:?}");
        }
    }
}
