use std::collections::BTreeMap;

use crate::{Control, Result, RgbImage};

use super::{Grid, model::{Bounds, Model, Settings, blur_rgb}};

const WINDOW: usize = 192;
const MARGIN: usize = 8;
const BLOCK: usize = 16;
const HELD_FRACTION: u64 = 8;
const ITERATIONS: usize = 30;
const PRIOR_ERRORS: f64 = 3.0;
const PRIOR_GAIN: f64 = 0.1;

pub(super) fn window(image: &RgbImage, grid: Grid) -> [usize; 4] {
    let limit = (WINDOW as f64 * grid.ratio) as usize;
    let (width, height) = (grid.width.min(limit), grid.height.min(limit));
    let step = (limit / 2).max(1);
    let stops = |length: usize, size: usize| (0..=(length - size) / step).map(move |i| i * step).chain([length - size]);
    let mut best = ([0, 0, width, height], -1.0f64);
    for y in stops(grid.height, height) {
        for x in stops(grid.width, width) {
            let mut energy = 0.0f64;
            for row in (y..y + height - 1).step_by(2) {
                for column in (x..x + width - 1).step_by(2) {
                    let i = row * grid.width + column;
                    let here = image.pixels[i][1];
                    let slope = (image.pixels[i + 1][1] - here).hypot(image.pixels[i + grid.width][1] - here);
                    if here < 0.9 { energy += f64::from(slope.min(0.1)); }
                }
            }
            if energy > best.1 { best = ([x, y, width, height], energy); }
        }
    }
    best.0
}

pub(super) fn crop(image: &RgbImage, [x, y, width, height]: [usize; 4]) -> RgbImage {
    let pixels = (y..y + height).flat_map(|row| {
        let start = row * image.width + x;
        image.pixels[start..start + width].iter().copied()
    }).collect();
    RgbImage { width, height, pixels }
}

fn held(source: usize, frame: usize, width: usize) -> bool {
    let block = (frame as u64) << 48 | ((source / width / 2) as u64) << 24 | (source % width / 2) as u64;
    let mut mixed = block.wrapping_add(0x9e37_79b9_7f4a_7c15);
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (mixed ^ (mixed >> 31)).is_multiple_of(HELD_FRACTION)
}

struct Trial<'a> {
    model: Model,
    initial: &'a RgbImage,
    held: Vec<(usize, f32, usize)>,
    blocks: usize,
    warm: Option<RgbImage>,
    scores: BTreeMap<[i64; 4], Vec<f64>>,
}

impl Trial<'_> {
    fn score(&mut self, settings: Settings, control: &Control) -> Result<&[f64]> {
        let key = [settings.lens, settings.luma, settings.chroma, settings.checker].map(|v| (v * 10_000.0).round() as i64);
        if !self.scores.contains_key(&key) {
            self.model.configure(settings);
            let bounds = Bounds::new(self.initial, self.initial, None, false, &self.model);
            let solved = self.model.solve_camera(self.warm.as_ref().unwrap_or(self.initial).clone(), &bounds, ITERATIONS, control)?;
            let blurred = blur_rgb(solved.pixels.as_flattened(), self.model.grid, &self.model.kernel, false);
            let mut errors = vec![0.0; self.blocks];
            for &(index, weight, block) in &self.held {
                let observation = self.model.observations[index];
                let residual = observation.predict(&blurred, self.model.grid.width * 3) - observation.value;
                let variance = (observation.threshold / 3.0).powi(2);
                errors[block] += f64::from(weight * variance * (residual.powi(2) / variance).min(50.0));
            }
            self.warm.get_or_insert(solved);
            self.scores.insert(key, errors);
        }
        Ok(&self.scores[&key])
    }

    fn total(&mut self, settings: Settings, control: &Control) -> Result<f64> {
        Ok(self.score(settings, control)?.iter().sum())
    }

    fn choose(&mut self, options: &[Settings], preference: impl Fn(Settings) -> f64, control: &Control) -> Result<Settings> {
        let scores = options.iter().map(|&option| self.score(option, control).map(<[f64]>::to_vec)).collect::<Result<Vec<_>>>()?;
        Ok(options[select(&scores, |i| preference(options[i]))])
    }
}

fn select(scores: &[Vec<f64>], preference: impl Fn(usize) -> f64) -> usize {
    let total = |i: usize| scores[i].iter().sum::<f64>();
    let best = (0..scores.len()).min_by(|&a, &b| total(a).total_cmp(&total(b))).unwrap_or(0);
    (0..scores.len()).filter(|&i| {
        let difference: Vec<_> = scores[i].iter().zip(&scores[best]).map(|(a, b)| a - b).collect();
        let sum = difference.iter().sum::<f64>();
        let mean = sum / difference.len().max(1) as f64;
        sum <= difference.iter().map(|v| (v - mean).powi(2)).sum::<f64>().sqrt()
    }).min_by(|&a, &b| preference(a).total_cmp(&preference(b))).unwrap_or(best)
}

fn clearly_better(before: &[f64], after: &[f64]) -> bool {
    let difference: Vec<_> = before.iter().zip(after).map(|(a, b)| a - b).collect();
    let sum = difference.iter().sum::<f64>();
    let mean = sum / difference.len().max(1) as f64;
    let error = difference.iter().map(|v| (v - mean).powi(2)).sum::<f64>().sqrt();
    sum > PRIOR_ERRORS * error && sum > PRIOR_GAIN * before.iter().sum::<f64>()
}

pub(super) fn tune(mut model: Model, initial: &RgbImage, frame_width: usize, control: &Control) -> Result<Settings> {
    let control = &control.range(1.0, 1.0);
    let defaults = Settings::default();
    let grid = model.grid;
    let margin = (MARGIN as f64 * grid.ratio) as usize;
    let cell = (BLOCK as f64 * grid.ratio) as usize;
    let columns = grid.width.div_ceil(cell);
    let per_frame = columns * grid.height.div_ceil(cell);
    let blocks = per_frame * model.frame_ranges.len();
    let mut samples = Vec::new();
    for (frame, range) in model.frame_ranges.iter().enumerate() {
        for index in range.clone() {
            let observation = &mut model.observations[index];
            if !held(observation.source as usize, frame, frame_width) { continue; }
            let pixel = observation.base as usize / 3;
            let (x, y) = (pixel % grid.width, pixel / grid.width);
            if observation.flags == 0 && observation.weight > 0.0
                && x >= margin && y >= margin && x + margin < grid.width && y + margin < grid.height
            {
                samples.push((index, observation.weight, frame * per_frame + y / cell * columns + x / cell));
            }
            observation.weight = 0.0;
        }
    }
    if samples.len() < 500 { return Ok(defaults); }
    let mut trial = Trial { model, initial, held: samples, blocks, warm: None, scores: BTreeMap::new() };
    let nearest = |s: Settings| f64::from((s.lens - defaults.lens).abs());
    let light = 0.3 * defaults.luma;
    let refine = |trial: &mut Trial, start: Settings| -> Result<Settings> {
        let start = trial.choose(&[0.2, 0.35, 0.5, 0.65, 0.8].map(|lens| Settings { lens, luma: light, ..start }), nearest, control)?;
        let start = trial.choose(&[0.1, 0.3, 1.0, 3.0].map(|f| Settings { luma: f * defaults.luma, ..start }), |s| -f64::from(s.luma), control)?;
        trial.choose(&[-0.075, 0.0, 0.075].map(|d| Settings { lens: (start.lens + d).max(0.0), ..start }), nearest, control)
    };
    let usual = refine(&mut trial, defaults)?;
    let mut best = usual;
    for chroma in [0.1, 0.3, 1.0] {
        for checker in [1.0, 3.0, 10.0] {
            let candidate = Settings { chroma: chroma * defaults.chroma, checker: checker * defaults.checker, ..usual };
            if trial.total(candidate, control)? < trial.total(best, control)? { best = candidate; }
        }
    }
    let (before, after) = (trial.score(usual, control)?.to_vec(), trial.score(best, control)?.to_vec());
    if clearly_better(&before, &after) { refine(&mut trial, best) } else { Ok(usual) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_keeps_the_preferred_setting_unless_clearly_worse() {
        let scores = [vec![1.0, 2.0, 1.0, 2.0], vec![1.1, 1.8, 1.1, 1.9], vec![4.0, 5.0, 4.0, 5.0]];
        assert_eq!(select(&scores, |i| i as f64), 0);
        assert_eq!(select(&scores, |i| -(i as f64)), 1);
    }

    #[test]
    fn priors_change_only_for_a_large_consistent_gain() {
        let before = [10.0; 16];
        let scaled = |f: f64| before.map(|v| v * f);
        assert!(clearly_better(&before, &scaled(0.7)));
        assert!(!clearly_better(&before, &scaled(0.95)));
        let mut single = before;
        single[3] = -20.0;
        assert!(!clearly_better(&before, &single));
    }

    #[test]
    fn held_blocks_cover_whole_bayer_cells_and_a_stable_fraction() {
        let width = 200;
        let count = (0..width * 200).filter(|&i| held(i, 3, width)).count();
        assert!((4000..6000).contains(&count));
        for y in (0..200).step_by(2) {
            for x in (0..width).step_by(2) {
                let first = held(y * width + x, 3, width);
                assert!([1, width, width + 1].into_iter().all(|d| held(y * width + x + d, 3, width) == first));
            }
        }
    }
}
