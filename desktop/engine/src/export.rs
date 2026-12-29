use std::{fs::File, io::BufWriter, path::Path};

use rayon::prelude::*;
use tiff::encoder::{TiffEncoder, colortype::RGB16};

use crate::{EngineError, Result, RgbImage};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewTransform {
    pub gamma: f32,
    pub brightness: f32,
    pub contrast: f32,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self { gamma: 2.2, brightness: 0.0, contrast: 1.0 }
    }
}

impl ViewTransform {
    pub fn apply(self, value: f32) -> f32 {
        let gamma = 1.0 / self.gamma.max(0.1);
        let contrast = self.contrast.max(0.0);
        let brightness = self.brightness.clamp(-1.0, 1.0);
        let display = value.clamp(0.0, 1.0).powf(gamma);
        ((display - 0.5) * contrast + 0.5 + brightness).clamp(0.0, 1.0)
    }

    fn validate(self) -> Result<()> {
        if [self.gamma, self.brightness, self.contrast].into_iter().all(f32::is_finite) {
            return Ok(());
        }
        Err(EngineError::Invalid("view transform requires finite parameters".into()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TiffKind {
    Linear,
    Baked(ViewTransform),
}

pub fn render_rgb8(image: &RgbImage, view: ViewTransform) -> Result<Vec<u8>> {
    image.validate()?;
    view.validate()?;
    Ok(image.pixels.par_iter()
        .map(|pixel| pixel.map(|value| (view.apply(value) * 255.0 + 0.5) as u8))
        .collect::<Vec<_>>()
        .into_flattened())
}

pub fn render_png(image: &RgbImage, view: ViewTransform) -> Result<Vec<u8>> {
    let pixels = render_rgb8(image, view)?;
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, image.width as u32, image.height as u32);
    encoder.set_color(png::ColorType::Rgb);
    let mut writer = encoder.write_header().map_err(encoding)?;
    writer.write_image_data(&pixels).map_err(encoding)?;
    writer.finish().map_err(encoding)?;
    Ok(bytes)
}

pub fn write_tiff(path: impl AsRef<Path>, image: &RgbImage, kind: TiffKind) -> Result<()> {
    image.validate()?;
    let path = path.as_ref();
    let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or_default();
    if !extension.eq_ignore_ascii_case("tif") && !extension.eq_ignore_ascii_case("tiff") {
        return Err(EngineError::Invalid("export requires a .tif or .tiff path".into()));
    }
    if let TiffKind::Baked(view) = kind {
        view.validate()?;
    }
    let pixels = image.pixels.par_iter()
        .map(|pixel| pixel.map(|value| {
            let value = match kind {
                TiffKind::Linear => value.clamp(0.0, 1.0),
                TiffKind::Baked(view) => view.apply(value),
            };
            (value * 65535.0).round_ties_even() as u16
        }))
        .collect::<Vec<_>>();
    let mut writer = BufWriter::new(File::create(path)?);
    if pixels.len() > 650_000_000 {
        TiffEncoder::new_big(&mut writer).map_err(encoding)?
            .write_image::<RGB16>(image.width as u32, image.height as u32, pixels.as_flattened())
            .map_err(encoding)?;
    } else {
        TiffEncoder::new(&mut writer).map_err(encoding)?
            .write_image::<RGB16>(image.width as u32, image.height as u32, pixels.as_flattened())
            .map_err(encoding)?;
    }
    std::io::Write::flush(&mut writer)?;
    Ok(())
}

fn encoding(error: impl std::fmt::Display) -> EngineError {
    EngineError::Encoding(error.to_string())
}
