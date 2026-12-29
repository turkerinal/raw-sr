use std::{panic::AssertUnwindSafe, path::Path};

use nalgebra::Matrix3;
use rawler::{
    Orientation, RawImage, RawImageData,
    decoders::{FormatHint, RawDecodeParams, WellKnownIFD},
    exif::Exif,
    imgop::xyz::Illuminant,
    rawimage::RawPhotometricInterpretation,
    rawsource::RawSource,
};
use rayon::prelude::*;

use crate::{Control, EngineError, Result, RgbImage, Roi, Stage};

mod dcb;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CfaPattern {
    pub width: usize,
    pub height: usize,
    pub channels: Vec<u8>,
}

impl CfaPattern {
    pub fn channel(&self, x: usize, y: usize) -> usize {
        self.channels[(y % self.height) * self.width + x % self.width] as usize
    }

    pub fn is_bayer(&self) -> bool {
        self.width == 2
            && self.height == 2
            && self.channels.len() == 4
            && self.channels.iter().filter(|&&c| c == 1).count() == 2
            && self.channels.contains(&0)
            && self.channels.contains(&2)
            && (self.channels[0] == 1) == (self.channels[3] == 1)
    }

    pub fn is_rgb(&self) -> bool {
        self.channels.is_empty() && self.width == 0 && self.height == 0
    }

    fn validate(&self) -> bool {
        self.is_rgb()
            || (self.width > 0
                && self.height > 0
                && self.width <= 16
                && self.height <= 16
                && self.width * self.height == self.channels.len()
                && self.channels.iter().all(|&c| c <= 2))
    }
}

#[derive(Clone, Debug)]
pub struct RawMetadata {
    pub width: u32,
    pub height: u32,
    pub orientation: u16,
    pub make: String,
    pub model: String,
    pub iso: Option<u32>,
    pub exposure_seconds: Option<f64>,
    pub aperture: Option<f64>,
    pub focal_length_mm: Option<f64>,
    pub cfa: CfaPattern,
    pub black_levels: [f32; 4],
    pub white_levels: [f32; 4],
    pub white_balance: [f32; 4],
    pub camera_to_rgb: [[f32; 3]; 3],
}

#[derive(Clone, Debug)]
pub struct DemosaicContext {
    pub roi: Roi,
    pub mosaic: Vec<f32>,
    pub cfa: CfaPattern,
}

#[derive(Clone, Debug)]
pub struct RawFrame {
    pub metadata: RawMetadata,
    pub roi: Roi,
    pub mosaic: Vec<f32>,
    pub saturation: Vec<bool>,
    pub cfa: CfaPattern,
    pub demosaic_context: Option<DemosaicContext>,
}

#[derive(Clone, Debug)]
pub struct Preview {
    pub metadata: RawMetadata,
    pub image: RgbImage,
    pub sharpness: f64,
}

impl RawFrame {
    pub fn validate(&self) -> Result<()> {
        let samples = (self.roi.width as usize)
            .checked_mul(self.roi.height as usize)
            .and_then(|size| size.checked_mul(if self.cfa.is_rgb() { 3 } else { 1 }));
        if !self.cfa.validate()
            || self.roi.width == 0
            || self.roi.height == 0
            || self.roi.intersect_image(self.metadata.width, self.metadata.height)? != self.roi
            || samples != Some(self.mosaic.len())
            || (!self.saturation.is_empty() && self.saturation.len() != self.mosaic.len())
            || self.metadata.white_balance[..3].iter().any(|gain| !gain.is_finite() || *gain <= 0.0)
            || self.metadata.camera_to_rgb.iter().flatten().any(|x| !x.is_finite())
        {
            return Err(EngineError::Invalid("invalid RAW frame or CFA pattern".into()));
        }
        if let Some(ctx) = &self.demosaic_context {
            let ctx_samples = (ctx.roi.width as usize)
                .checked_mul(ctx.roi.height as usize)
                .and_then(|size| size.checked_mul(if ctx.cfa.is_rgb() { 3 } else { 1 }));
            if !ctx.cfa.validate()
                || ctx.roi.width == 0
                || ctx.roi.height == 0
                || ctx.roi.intersect_image(self.metadata.width, self.metadata.height)? != ctx.roi
                || ctx.roi.x > self.roi.x
                || ctx.roi.y > self.roi.y
                || ctx.roi.x + ctx.roi.width < self.roi.x + self.roi.width
                || ctx.roi.y + ctx.roi.height < self.roi.y + self.roi.height
                || ctx_samples != Some(ctx.mosaic.len())
            {
                return Err(EngineError::Invalid("invalid demosaic context".into()));
            }
        }
        Ok(())
    }

    pub fn camera_rgb(&self) -> Result<RgbImage> {
        self.validate()?;
        let width = self.roi.width as usize;
        let height = self.roi.height as usize;
        let gains = self.metadata.white_balance;
        let pixels = if self.cfa.is_rgb() {
            self.mosaic.par_chunks_exact(3)
                .map(|s| std::array::from_fn(|channel| sensor_rgb(s[channel] * gains[channel])))
                .collect()
        } else if self.cfa.is_bayer() {
            self.demosaic_bayer()
        } else if self.cfa.channels.iter().all(|&c| c == self.cfa.channels[0]) {
            self.mosaic.par_iter().map(|&v| [v; 3]).collect()
        } else {
            self.demosaic_generic()
        };
        Ok(RgbImage { width, height, pixels })
    }

    pub fn linear_rgb(&self) -> Result<RgbImage> {
        let mut image = self.camera_rgb()?;
        develop_camera_rgb(&mut image.pixels, self.metadata.camera_to_rgb);
        Ok(image)
    }

    pub(crate) fn measurement(&self, i: usize, channel: usize) -> f32 {
        self.mosaic[i] * self.metadata.white_balance[channel]
    }

    fn develop_sample(
        &self,
        roi: Roi,
        cfa: &CfaPattern,
        mosaic: &[f32],
        i: usize,
        channel: usize,
        x: usize,
        y: usize,
    ) -> f32 {
        let m = &self.metadata;
        let slot = if channel == 1 && cfa.is_bayer() {
            let full_x = (x + roi.x as usize) & 1;
            let full_y = (y + roi.y as usize) & 1;
            if full_y * 2 + full_x == m.cfa.channels.iter().rposition(|&c| c == 1).unwrap_or(4) { 3 } else { 1 }
        } else { channel };
        let black = m.black_levels.iter().copied().fold(f32::INFINITY, f32::min);
        let span = (m.white_levels[slot] - m.black_levels[slot]).max(1.0);
        let common = (m.white_levels[slot] - black).max(1.0);
        let scale = m.white_balance[channel] * 65535.0 / common;
        ((mosaic[i] * span) * scale).clamp(0.0, 65535.0).floor() / 65535.0
    }

    fn demosaic_source(&self) -> (Roi, &[f32], &CfaPattern) {
        match &self.demosaic_context {
            Some(ctx) => (ctx.roi, &ctx.mosaic, &ctx.cfa),
            None => (self.roi, &self.mosaic, &self.cfa),
        }
    }

    fn demosaic_bayer(&self) -> Vec<[f32; 3]> {
        let (src_roi, src_mosaic, src_cfa) = self.demosaic_source();
        let (src_w, src_h) = (src_roi.width as usize, src_roi.height as usize);
        let flips = Orientation::from_u16(self.metadata.orientation).to_flips();
        let (width, height) = if flips.0 { (src_h, src_w) } else { (src_w, src_h) };
        let index = |x: usize, y: usize| {
            let x = if flips.1 { width - 1 - x } else { x };
            let y = if flips.2 { height - 1 - y } else { y };
            if flips.0 { (y, x) } else { (x, y) }
        };
        let channels = (0..4).map(|i| {
            let (x, y) = index((i % 2).min(width - 1), (i / 2).min(height - 1));
            src_cfa.channel(x, y) as u8
        }).collect();
        let cfa = CfaPattern { width: 2, height: 2, channels };
        let mosaic: Vec<_> = (0..width * height).into_par_iter().map(|i| {
            let (x, y) = index(i % width, i / width);
            let c = src_cfa.channel(x, y);
            (self.develop_sample(src_roi, src_cfa, src_mosaic, y * src_w + x, c, x, y) * 65535.0).round() as u16
        }).collect();
        let image = dcb::demosaic(&mosaic, width, height, &cfa);
        let oriented = if flips == (false, false, false) {
            image
        } else {
            let mut result = vec![[0.0; 3]; image.len()];
            for (i, pixel) in image.into_iter().enumerate() {
                let (x, y) = index(i % width, i / width);
                result[y * src_w + x] = pixel;
            }
            result
        };
        if src_roi == self.roi {
            return oriented;
        }
        let ox = (self.roi.x - src_roi.x) as usize;
        let oy = (self.roi.y - src_roi.y) as usize;
        let out_w = self.roi.width as usize;
        let out_h = self.roi.height as usize;
        let mut cropped = Vec::with_capacity(out_w * out_h);
        for y in 0..out_h {
            let start = (oy + y) * src_w + ox;
            cropped.extend_from_slice(&oriented[start..start + out_w]);
        }
        cropped
    }

    fn demosaic_generic(&self) -> Vec<[f32; 3]> {
        let width = self.roi.width as usize;
        let height = self.roi.height as usize;
        let radius = self.cfa.width.max(self.cfa.height).div_ceil(2) as isize;
        self.mosaic.par_iter().enumerate().map(|(i, &v)| {
            let (x, y) = (i % width, i / width);
            let measured = self.cfa.channel(x, y);
            let (mut sums, mut weights) = ([0.0; 3], [0.0; 3]);
            for dy in -radius..=radius {
                for dx in -radius..=radius {
                    let (xx, yy) = (x as isize + dx, y as isize + dy);
                    if xx < 0 || yy < 0 || xx >= width as isize || yy >= height as isize {
                        continue;
                    }
                    let (xx, yy) = (xx as usize, yy as usize);
                    let ch = self.cfa.channel(xx, yy);
                    let w = 1.0 / (1 + dx * dx + dy * dy) as f32;
                    sums[ch] += w * self.measurement(yy * width + xx, ch);
                    weights[ch] += w;
                }
            }
            let mut pixel = std::array::from_fn(|c| {
                if weights[c] > 0.0 { sums[c] / weights[c] } else { v }
            });
            pixel[measured] = self.measurement(i, measured);
            pixel
        }).collect()
    }
}

pub(crate) fn convert_camera_rgb(pixels: &mut [[f32; 3]], matrix: [[f32; 3]; 3]) {
    pixels.par_iter_mut().for_each(|pixel| {
        let input = *pixel;
        *pixel = matrix.map(|row| {
            (row[0] * input[0] + row[1] * input[1] + row[2] * input[2]).clamp(0.0, 1.0)
        });
    });
}

pub(crate) fn transform_colour(pixels: &mut [[f32; 3]], matrix: [[f32; 3]; 3]) {
    pixels.par_iter_mut().for_each(|pixel| {
        let input = *pixel;
        *pixel = matrix.map(|row| row[0] * input[0] + row[1] * input[1] + row[2] * input[2]);
    });
}

pub(crate) fn develop_camera_rgb(pixels: &mut [[f32; 3]], matrix: [[f32; 3]; 3]) {
    pixels.par_iter_mut().for_each(|pixel| {
        let input = pixel.map(|v| (v * 65535.0).round());
        *pixel = matrix.map(|row| {
            (row[0] * input[0] + row[1] * input[1] + row[2] * input[2]).clamp(0.0, 65535.0).floor() / 65535.0
        });
    });
}

fn sensor_rgb(value: f32) -> f32 {
    (value.clamp(0.0, 1.0) * 65535.0).floor() / 65535.0
}

struct SourceGeometry {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    flips: (bool, bool, bool),
}

impl SourceGeometry {
    fn new(raw: &RawImage, orientation: Orientation) -> Self {
        let (left, top, width, height) = raw.active_area
            .map(|rect| (rect.p.x, rect.p.y, rect.d.w, rect.d.h))
            .unwrap_or((0, 0, raw.width, raw.height));
        Self { left, top, width, height, flips: orientation.to_flips() }
    }

    fn oriented_size(&self) -> (usize, usize) {
        if self.flips.0 { (self.height, self.width) } else { (self.width, self.height) }
    }

    fn sensor(&self, x: usize, y: usize) -> (usize, usize) {
        let (x, y) = if self.flips.0 { (y, x) } else { (x, y) };
        let x = if self.flips.1 { self.width - 1 - x } else { x };
        let y = if self.flips.2 { self.height - 1 - y } else { y };
        (x + self.left, y + self.top)
    }

    fn pattern(&self, raw: &RawImage, x0: usize, y0: usize) -> Result<CfaPattern> {
        let RawPhotometricInterpretation::Cfa(config) = &raw.photometric else {
            return match raw.cpp {
                1 => Ok(CfaPattern { width: 1, height: 1, channels: vec![1] }),
                3 => Ok(CfaPattern { width: 0, height: 0, channels: Vec::new() }),
                _ => Err(EngineError::Raw("unsupported sensor plane count".into())),
            };
        };
        let cfa = &config.cfa;
        let (width, height) = if self.flips.0 { (cfa.height, cfa.width) } else { (cfa.width, cfa.height) };
        let mut channels = Vec::with_capacity(width * height);
        let (out_w, out_h) = self.oriented_size();
        if width == 0 || height == 0 || out_w < width || out_h < height {
            return Err(EngineError::Raw("invalid RAW CFA dimensions".into()));
        }
        for y in 0..height {
            for x in 0..width {
                let (sx, sy) = self.sensor((x + x0 % width) % width, (y + y0 % height) % height);
                let ch = cfa.color_at(sy, sx);
                if ch > 2 {
                    return Err(EngineError::Raw("non-RGB CFA is unsupported".into()));
                }
                channels.push(ch as u8);
            }
        }
        Ok(CfaPattern { width, height, channels })
    }
}

struct Levels {
    black: Vec<f32>,
    black_width: usize,
    black_height: usize,
    white: Vec<f32>,
    base: (usize, usize),
    delta_x: Vec<f32>,
    delta_y: Vec<f32>,
    components: usize,
}

impl Levels {
    fn black(&self, x: usize, y: usize, component: usize) -> f32 {
        let col = (x as isize - self.base.0 as isize).rem_euclid(self.black_width as isize) as usize;
        let row = (y as isize - self.base.1 as isize).rem_euclid(self.black_height as isize) as usize;
        let index = (row * self.black_width + col) * self.components + component;
        self.black.get(index).copied().unwrap_or(0.0)
            + x.checked_sub(self.base.0).and_then(|i| self.delta_x.get(i)).copied().unwrap_or(0.0)
            + y.checked_sub(self.base.1).and_then(|i| self.delta_y.get(i)).copied().unwrap_or(0.0)
    }

    fn white(&self, x: usize, y: usize, component: usize) -> f32 {
        let index = if self.components == 1 && self.white.len() == 4 {
            ((y % 2) * 2) + x % 2
        } else { component };
        self.white.get(index).or(self.white.first()).copied().unwrap_or(1.0)
    }
}

struct Loaded {
    geometry: SourceGeometry,
    metadata: RawMetadata,
    raw: RawImage,
    levels: Levels,
}

fn load(path: &Path, probe_only: bool) -> Result<Loaded> {
    let source = RawSource::new(path)?;
    std::panic::catch_unwind(AssertUnwindSafe(|| load_sensor(&source, probe_only)))
        .map_err(|_| EngineError::Raw(format!("decoder rejected {}", path.display())))?
}

fn load_sensor(source: &RawSource, probe_only: bool) -> Result<Loaded> {
    let raw_error = |err: rawler::RawlerError| EngineError::Raw(err.to_string());
    let decoder = rawler::get_decoder(source).map_err(raw_error)?;
    let params = RawDecodeParams::default();
    let is_dng = decoder.format_hint() == FormatHint::DNG;
    let raw = decoder.raw_image(source, &params, probe_only).map_err(raw_error)?;
    let exif = decoder.raw_metadata(source, &params).map(|value| value.exif).unwrap_or_default();
    let orientation = exif.orientation.map(Orientation::from_u16)
        .filter(|o| *o != Orientation::Unknown).unwrap_or(raw.orientation);
    let geometry = SourceGeometry::new(&raw, orientation);
    let (width, height) = geometry.oriented_size();
    if width == 0 || height == 0 || width > u32::MAX as usize || height > u32::MAX as usize
        || geometry.left.checked_add(geometry.width).is_none_or(|x| x > raw.width)
        || geometry.top.checked_add(geometry.height).is_none_or(|y| y > raw.height)
    {
        return Err(EngineError::Raw("invalid RAW crop".into()));
    }
    let cfa = geometry.pattern(&raw, 0, 0)?;
    let base = if is_dng {
        raw.active_area.map(|a| (a.p.x, a.p.y)).unwrap_or((0, 0))
    } else { (0, 0) };
    let raw_ifd = if is_dng { decoder.ifd(WellKnownIFD::Raw).ok().flatten() } else { None };
    let delta = |tag: u16| raw_ifd.as_ref().and_then(|ifd| ifd.get_entry(tag))
        .map(|entry| (0..entry.count() as usize).map(|i| entry.force_f32(i)).collect())
        .unwrap_or_default();
    let levels = Levels {
        black: raw.blacklevel.as_vec(),
        black_width: raw.blacklevel.width.max(1),
        black_height: raw.blacklevel.height.max(1),
        white: raw.whitelevel.as_vec(),
        base,
        delta_x: delta(50715),
        delta_y: delta(50716),
        components: raw.cpp,
    };
    let (black_levels, white_levels) = metadata_levels(&geometry, &cfa, &levels);
    let no_wb = raw.is_monochrome();
    let balance = if no_wb { [1.0; 4] } else { raw.wb_coeffs };
    let green = if balance[1].is_finite() && balance[1] > 0.0 { balance[1] } else { 1.0 };
    let white_balance = balance.map(|gain| if gain.is_finite() && gain > 0.0 { gain / green } else { 1.0 });
    let Exif { iso_speed, iso_speed_ratings, exposure_time, fnumber, focal_length, .. } = exif;
    let rational = |r: rawler::formats::tiff::Rational| (r.d != 0).then(|| r.n as f64 / r.d as f64);
    let metadata = RawMetadata {
        width: width as u32,
        height: height as u32,
        orientation: orientation.to_u16().max(1),
        make: raw.make.clone(),
        model: raw.model.clone(),
        iso: iso_speed.or(iso_speed_ratings.map(u32::from)),
        exposure_seconds: exposure_time.and_then(rational),
        aperture: fnumber.and_then(rational),
        focal_length_mm: focal_length.and_then(rational),
        cfa,
        black_levels,
        white_levels,
        white_balance,
        camera_to_rgb: camera_matrix(&raw),
    };
    Ok(Loaded { geometry, metadata, raw, levels })
}

fn metadata_levels(geometry: &SourceGeometry, cfa: &CfaPattern, levels: &Levels) -> ([f32; 4], [f32; 4]) {
    let (x0, y0) = geometry.sensor(0, 0);
    let mut black = [levels.black(x0, y0, 0); 4];
    let mut white = [levels.white(x0, y0, 0); 4];
    if cfa.is_rgb() {
        for i in 0..3 {
            black[i] = levels.black(x0, y0, i);
            white[i] = levels.white(x0, y0, i);
        }
    } else {
        let mut seen = [false; 3];
        for y in 0..cfa.height {
            for x in 0..cfa.width {
                let channel = cfa.channel(x, y);
                let slot = if channel == 1 && seen[1] { 3 } else { channel };
                let (sx, sy) = geometry.sensor(x, y);
                black[slot] = levels.black(sx, sy, 0);
                white[slot] = levels.white(sx, sy, 0);
                seen[channel] = true;
            }
        }
    }
    (black, white)
}

fn camera_matrix(raw: &RawImage) -> [[f32; 3]; 3] {
    if raw.is_monochrome() {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let preferred = [Illuminant::D65, Illuminant::D55, Illuminant::Daylight, Illuminant::D50, Illuminant::D75];
    let calibrated = raw.color_matrix_find_first(preferred).map(|(_, m)| m)
        .or_else(|| raw.color_matrix.iter().min_by_key(|(illuminant, _)| **illuminant).map(|(_, m)| m.clone()))
        .filter(|m| m.len() >= 9);
    let xyz_to_camera = if let Some(matrix) = calibrated {
        Matrix3::from_row_slice(&matrix[..9]).cast::<f64>()
    } else {
        Matrix3::from_fn(|row, col| f64::from(raw.xyz_to_cam[row][col]))
    };
    let rgb_to_xyz = Matrix3::new(
        0.4124564_f64, 0.3575761, 0.1804375,
        0.2126729, 0.7151522, 0.0721750,
        0.0193339, 0.1191920, 0.9503041,
    );
    let mut rgb_to_camera = xyz_to_camera * rgb_to_xyz;
    for row in 0..3 {
        let total = rgb_to_camera.row(row).sum();
        if total.abs() > 1e-6 {
            rgb_to_camera.row_mut(row).scale_mut(1.0 / total);
        }
    }
    let matrix = rgb_to_camera.try_inverse().filter(|m| m.iter().all(|v| v.is_finite() && v.abs() < 20.0))
        .unwrap_or_else(Matrix3::identity);
    std::array::from_fn(|row| std::array::from_fn(|col| matrix[(row, col)] as f32))
}

pub fn probe(path: impl AsRef<Path>) -> Result<RawMetadata> {
    load(path.as_ref(), true).map(|loaded| loaded.metadata)
}

pub fn decode(path: impl AsRef<Path>, roi: Option<Roi>, control: &Control) -> Result<RawFrame> {
    control.report(Stage::Decode, 0.0)?;
    let loaded = load(path.as_ref(), false)?;
    let Loaded { geometry, metadata, raw, levels } = loaded;
    let roi = roi.unwrap_or(Roi::full(metadata.width, metadata.height))
        .intersect_image(metadata.width, metadata.height)?;
    let cfa = geometry.pattern(&raw, roi.x as usize, roi.y as usize)?;
    let sample = |i| match &raw.data {
        RawImageData::Integer(values) => values[i] as f32,
        RawImageData::Float(values) => values[i],
    };
    let min_span = if matches!(raw.data, RawImageData::Float(_)) { 1e-8 } else { 1.0 };
    let decode_region = |region: Roi, with_saturation: bool| -> Result<(Vec<f32>, Vec<bool>)> {
        let width = region.width as usize * raw.cpp;
        let len = width.checked_mul(region.height as usize).ok_or(EngineError::Memory)?;
        let mut mosaic = vec![0.0; len];
        let mut saturation = if with_saturation { vec![false; len] } else { Vec::new() };
        if with_saturation {
            mosaic.par_chunks_mut(width).zip(saturation.par_chunks_mut(width)).enumerate()
                .try_for_each(|(y, (row, flags))| -> Result<()> {
                    control.check()?;
                    for (i, value) in row.iter_mut().enumerate() {
                        let ch = i % raw.cpp;
                        let (sx, sy) = geometry.sensor(region.x as usize + i / raw.cpp, region.y as usize + y);
                        let black = levels.black(sx, sy, ch);
                        let white = levels.white(sx, sy, ch);
                        let v = sample((sy * raw.width + sx) * raw.cpp + ch);
                        *value = ((v - black) / (white - black).max(min_span)).clamp(0.0, 1.0);
                        flags[i] = v >= 0.995 * white;
                    }
                    Ok(())
                })?;
        } else {
            mosaic.par_chunks_mut(width).enumerate()
                .try_for_each(|(y, row)| -> Result<()> {
                    control.check()?;
                    for (i, value) in row.iter_mut().enumerate() {
                        let ch = i % raw.cpp;
                        let (sx, sy) = geometry.sensor(region.x as usize + i / raw.cpp, region.y as usize + y);
                        let black = levels.black(sx, sy, ch);
                        let white = levels.white(sx, sy, ch);
                        let v = sample((sy * raw.width + sx) * raw.cpp + ch);
                        *value = ((v - black) / (white - black).max(min_span)).max(0.0);
                    }
                    Ok(())
                })?;
        }
        Ok((mosaic, saturation))
    };
    let (mosaic, saturation) = decode_region(roi, true)?;
    let above_white = || (0..roi.width as usize * roi.height as usize).into_par_iter().any(|i| {
        let (x, y) = (i % roi.width as usize, i / roi.width as usize);
        let (sx, sy) = geometry.sensor(roi.x as usize + x, roi.y as usize + y);
        sample(sy * raw.width + sx) > levels.white(sx, sy, 0)
    });
    const DEMOSAIC_PAD: u32 = 32;
    let demosaic_context = if cfa.is_bayer() {
        let x0 = roi.x.saturating_sub(DEMOSAIC_PAD) & !1;
        let y0 = roi.y.saturating_sub(DEMOSAIC_PAD) & !1;
        let x1 = ((roi.x + roi.width).saturating_add(DEMOSAIC_PAD).min(metadata.width) + 1) & !1;
        let y1 = ((roi.y + roi.height).saturating_add(DEMOSAIC_PAD).min(metadata.height) + 1) & !1;
        let x1 = x1.min(metadata.width);
        let y1 = y1.min(metadata.height);
        let pad_roi = Roi { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
        if pad_roi != roi || above_white() {
            let pad_cfa = geometry.pattern(&raw, pad_roi.x as usize, pad_roi.y as usize)?;
            let (pad_mosaic, _) = decode_region(pad_roi, false)?;
            Some(DemosaicContext { roi: pad_roi, mosaic: pad_mosaic, cfa: pad_cfa })
        } else {
            None
        }
    } else {
        None
    };
    control.report(Stage::Decode, 1.0)?;
    Ok(RawFrame { metadata, roi, mosaic, saturation, cfa, demosaic_context })
}

pub fn preview(path: impl AsRef<Path>, max_dim: u32, control: &Control) -> Result<Preview> {
    if max_dim == 0 {
        return Err(EngineError::Invalid("preview limit must be positive".into()));
    }
    let frame = decode(path, None, &control.range(0.0, 0.65))?;
    let mut image = if frame.cfa.is_bayer()
        && frame.roi.width >= 2 && frame.roi.height >= 2
        && max_dim <= frame.roi.width.max(frame.roi.height) / 2
    {
        let width = frame.roi.width as usize / 2;
        let height = frame.roi.height as usize / 2;
        let source_width = frame.roi.width as usize;
        let (source_roi, source, source_cfa) = frame.demosaic_source();
        let mut pixels: Vec<_> = (0..width * height).into_par_iter().map(|i| {
            let (x, y) = (2 * (i % width), 2 * (i / width));
            let mut pixel = [0.0; 3];
            for dy in 0..2 {
                for dx in 0..2 {
                    let c = frame.cfa.channel(dx, dy);
                    let (sx, sy) = (x + dx, y + dy);
                    pixel[c] += frame.develop_sample(source_roi, source_cfa, source, sy * source_width + sx, c, sx, sy);
                }
            }
            pixel[1] = sensor_rgb(pixel[1] * 0.5);
            pixel
        }).collect();
        develop_camera_rgb(&mut pixels, frame.metadata.camera_to_rgb);
        RgbImage { width, height, pixels }
    } else {
        frame.linear_rgb()?
    };
    control.check()?;
    let scale = max_dim as f64 / image.width.max(image.height) as f64;
    if scale < 1.0 {
        let width = (image.width as f64 * scale).round_ties_even().max(1.0) as usize;
        let height = (image.height as f64 * scale).round_ties_even().max(1.0) as usize;
        image = resize_area(&image, width, height);
    }
    let sharpness = laplacian_variance(&image);
    control.report(Stage::Complete, 1.0)?;
    Ok(Preview { metadata: frame.metadata, image, sharpness })
}

fn resize_area(image: &RgbImage, width: usize, height: usize) -> RgbImage {
    let sx = image.width as f64 / width as f64;
    let sy = image.height as f64 / height as f64;
    let pixels = (0..width * height).into_par_iter().map(|i| {
        let x0 = (i % width) as f64 * sx;
        let y0 = (i / width) as f64 * sy;
        let mut result = [0.0; 3];
        for y in y0.floor() as usize..((y0 + sy).ceil() as usize).min(image.height) {
            let wy = (y0 + sy).min(y as f64 + 1.0) - y0.max(y as f64);
            for x in x0.floor() as usize..((x0 + sx).ceil() as usize).min(image.width) {
                let wx = (x0 + sx).min(x as f64 + 1.0) - x0.max(x as f64);
                let weight = (wx * wy / (sx * sy)) as f32;
                for (out, value) in result.iter_mut().zip(image.pixels[y * image.width + x]) {
                    *out += weight * value;
                }
            }
        }
        result
    }).collect();
    RgbImage { width, height, pixels }
}

pub(crate) fn luma(pixel: [f32; 3]) -> f32 {
    pixel[0] * 0.2126 + pixel[1] * 0.7152 + pixel[2] * 0.0722
}

pub(crate) fn laplacian_variance(image: &RgbImage) -> f64 {
    let (w, h) = (image.width, image.height);
    let (sum, square, count) = (1..h.saturating_sub(1)).into_par_iter().map(|y| {
        let mut sum = 0.0;
        let mut square = 0.0;
        let mut count = 0;
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            let p = &image.pixels;
            let value = (luma(p[i - w]) + luma(p[i + w]) + luma(p[i - 1]) + luma(p[i + 1]) - 4.0 * luma(p[i])) as f64;
            sum += value;
            square += value * value;
            count += 1;
        }
        (sum, square, count)
    }).reduce(|| (0.0, 0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let count = count.max(1) as f64;
    (square / count - (sum / count).powi(2)).max(0.0)
}
