use std::{
    collections::HashMap,
    fs, io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::SystemTime,
};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder};
use raw_sr_engine::{
    export::{self, TiffKind},
    raw::RawFrame,
    sr::{Backend, ProcessResult},
    Control, EngineError, RgbImage, ViewTransform,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    session::{ProcessRequest, WorkPlan},
    JobError, Response,
};

const DISPLAY_DIM: usize = 1024;
const MAP_DIM: usize = 512;

#[derive(Deserialize)]
pub(super) struct ViewRequest {
    pub job_id: String,
    pub view_transform: ViewSettings,
}

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(default)]
pub(super) struct ViewSettings {
    gamma: f64,
    brightness: f64,
    contrast: f64,
}

impl Default for ViewSettings {
    fn default() -> Self {
        Self {
            gamma: 2.2,
            brightness: 0.0,
            contrast: 1.0,
        }
    }
}

impl ViewSettings {
    pub fn validate(self) -> Result<Self, String> {
        if !(0.0 < self.gamma && self.gamma <= 10.0)
            || !(-1.0..=1.0).contains(&self.brightness)
            || !(0.0..=4.0).contains(&self.contrast)
        {
            return Err("View transform requires 0 < gamma <= 10, −1 <= brightness <= 1, and 0 <= contrast <= 4".to_owned());
        }
        Ok(self)
    }

    fn engine(self) -> ViewTransform {
        ViewTransform {
            gamma: self.gamma as f32,
            brightness: self.brightness as f32,
            contrast: self.contrast as f32,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ExportKind {
    Master,
    Baked,
}

#[derive(Deserialize)]
pub(super) struct ExportRequest {
    pub job_id: String,
    pub output_path: PathBuf,
    kind: ExportKind,
    view_transform: Option<ViewSettings>,
}

pub(super) struct ExportTarget {
    pub path: PathBuf,
    allow_overwrite: bool,
}

impl ExportTarget {
    pub fn choose(
        path: PathBuf,
        confirm: impl FnOnce(&Path) -> bool,
    ) -> Result<Option<Self>, String> {
        if !path.is_absolute() {
            return Err("Export requires an absolute path".to_owned());
        }
        let parent = path.parent().ok_or("Export path has no parent directory")?;
        let parent = parent.canonicalize().map_err(output_error)?;
        if !parent.is_dir() {
            return Err("Export parent is not a directory".to_owned());
        }
        let file_name = path.file_name().ok_or("Export path has no filename")?;
        let has_tiff_ext = Path::new(file_name)
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                ext.eq_ignore_ascii_case("tiff") || ext.eq_ignore_ascii_case("tif")
            });
        let (final_name, appended) = if has_tiff_ext {
            (file_name.to_os_string(), false)
        } else {
            let mut name = file_name.to_os_string();
            name.push(".tiff");
            (name, true)
        };
        let final_path = parent.join(final_name);
        let exists = match fs::symlink_metadata(&final_path) {
            Ok(meta) if !meta.is_file() => {
                return Err("Export destination must be a regular file".to_owned());
            }
            Ok(_) => true,
            Err(error) if error.kind() == io::ErrorKind::NotFound => false,
            Err(error) => return Err(output_error(error)),
        };
        if appended && exists && !confirm(&final_path) {
            return Ok(None);
        }
        Ok(Some(Self {
            path: final_path,
            allow_overwrite: exists,
        }))
    }
}

#[derive(Clone)]
pub(super) struct WrittenExport {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

impl WrittenExport {
    fn capture(path: &Path) -> Result<Self, String> {
        let meta = fs::symlink_metadata(path).map_err(output_error)?;
        if !meta.is_file() {
            return Err("Export destination must be a regular file".to_owned());
        }
        Ok(Self {
            len: meta.len(),
            modified: meta.modified().ok(),
            #[cfg(unix)]
            dev: {
                use std::os::unix::fs::MetadataExt;
                meta.dev()
            },
            #[cfg(unix)]
            ino: {
                use std::os::unix::fs::MetadataExt;
                meta.ino()
            },
        })
    }

    pub fn verify(&self, path: &Path) -> Result<(), String> {
        let current = Self::capture(path)?;
        let same = current.len == self.len && current.modified == self.modified;
        #[cfg(unix)]
        let same = same && current.dev == self.dev && current.ino == self.ino;
        if !same {
            return Err("Exported file changed on disk.".to_owned());
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct ExportAccess {
    pending: Option<ExportTarget>,
    written: HashMap<PathBuf, WrittenExport>,
}

impl ExportAccess {
    pub fn clear_target(&mut self) {
        self.pending = None;
    }

    pub fn authorize(&mut self, target: ExportTarget) {
        self.pending = Some(target);
    }

    pub fn take_target(&mut self, path: &Path) -> Result<ExportTarget, String> {
        let target = self
            .pending
            .take()
            .ok_or_else(|| "Export path was not authorized by the save dialog.".to_owned())?;
        if target.path != path {
            return Err(
                "Export path does not match the authorized save dialog selection.".to_owned(),
            );
        }
        Ok(target)
    }

    pub fn record(&mut self, path: PathBuf, written: WrittenExport) {
        self.written.insert(path, written);
    }

    pub fn written(&self, path: &Path) -> Result<WrittenExport, String> {
        self.written
            .get(path)
            .cloned()
            .ok_or_else(|| "Only files exported in this session can be revealed.".to_owned())
    }
}

impl ExportRequest {
    pub fn write(&self, target: &ExportTarget, image: &RgbImage) -> Result<WrittenExport, String> {
        let view = self
            .view_transform
            .map(ViewSettings::validate)
            .transpose()?
            .unwrap_or_default();
        let kind = match self.kind {
            ExportKind::Master => TiffKind::Linear,
            ExportKind::Baked => TiffKind::Baked(view.engine()),
        };
        match fs::symlink_metadata(&target.path) {
            Ok(meta) if !meta.is_file() => {
                return Err("Export destination must be a regular file".to_owned());
            }
            Ok(_) if !target.allow_overwrite => {
                return Err(
                    "Export target appeared after selection without overwrite confirmation."
                        .to_owned(),
                );
            }
            Err(error) if error.kind() != io::ErrorKind::NotFound => {
                return Err(output_error(error));
            }
            _ => {}
        }
        let temporary =
            ExportDirectory::create(target.path.parent().ok_or("Export path has no parent")?)?;
        let file = temporary.0.join("export.tiff");
        export::write_tiff(&file, image, kind).map_err(output_error)?;
        fs::File::open(&file)
            .and_then(|file| file.sync_all())
            .map_err(output_error)?;
        if target.allow_overwrite {
            fs::rename(&file, &target.path).map_err(output_error)?;
        } else {
            match fs::hard_link(&file, &target.path) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                    return Err(
                        "Export target appeared after selection without overwrite confirmation."
                            .to_owned(),
                    );
                }
                Err(_) => {
                    match fs::symlink_metadata(&target.path) {
                        Ok(_) => {
                            return Err(
                                "Export target appeared after selection without overwrite confirmation."
                                    .to_owned(),
                            );
                        }
                        Err(error) if error.kind() != io::ErrorKind::NotFound => {
                            return Err(output_error(error));
                        }
                        Err(_) => {}
                    }
                    fs::rename(&file, &target.path).map_err(output_error)?;
                }
            }
        }
        WrittenExport::capture(&target.path)
    }
}

struct ExportDirectory(PathBuf);

impl ExportDirectory {
    fn create(parent: &Path) -> Result<Self, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        for _ in 0..128 {
            let sequence = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".raw-sr-{}-{sequence}.tmp", std::process::id()));
            let mut directory = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                directory.mode(0o700);
            }
            match directory.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(output_error(error)),
            }
        }
        Err("Could not create a temporary TIFF export directory".to_owned())
    }
}

impl Drop for ExportDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("export.tiff"));
        let _ = fs::remove_dir(&self.0);
    }
}

fn output_error(error: impl std::fmt::Display) -> String {
    format!("Could not write output: {error}")
}

pub(super) struct DisplayResult {
    pub report: Value,
    pub alignment: Value,
    pub fused: RgbImage,
    pub before: RgbImage,
}

impl DisplayResult {
    pub fn render(&self, view: ViewSettings) -> Response {
        let (fused, before) = rayon::join(
            || render_url(&self.fused, view),
            || render_url(&self.before, view),
        );
        Ok(json!({
            "fused": fused?,
            "before": before?,
            "width": self.fused.width,
            "height": self.fused.height,
        }))
    }

    pub fn result(&self, view: ViewSettings, images: &Value) -> Value {
        json!({
            "report": self.report,
            "images": images,
            "alignment": self.alignment,
            "view_transform": view,
        })
    }
}

pub(super) fn fit_size(width: usize, height: usize, limit: usize) -> [usize; 2] {
    let longest = width.max(height);
    if longest <= limit {
        return [width, height];
    }
    let scale = limit as f64 / longest as f64;
    [width, height].map(|side| (side as f64 * scale).round_ties_even().max(1.0) as usize)
}

pub(super) fn reduced_rgb(image: &RgbImage, [width, height]: [usize; 2]) -> RgbImage {
    if (width, height) == (image.width, image.height) {
        return image.clone();
    }
    let sx = image.width as f64 / width as f64;
    let sy = image.height as f64 / height as f64;
    let pixels = (0..width * height)
        .into_par_iter()
        .map(|i| {
            let x0 = (i % width) as f64 * sx;
            let y0 = (i / width) as f64 * sy;
            let mut result = [0.0; 3];
            for y in y0.floor() as usize..((y0 + sy).ceil() as usize).min(image.height) {
                let wy = (y0 + sy).min(y as f64 + 1.0) - y0.max(y as f64);
                for x in x0.floor() as usize..((x0 + sx).ceil() as usize).min(image.width) {
                    let wx = (x0 + sx).min(x as f64 + 1.0) - x0.max(x as f64);
                    let weight = (wx * wy / (sx * sy)) as f32;
                    let pixel = image.pixels[y * image.width + x];
                    for channel in 0..3 {
                        result[channel] += weight * pixel[channel];
                    }
                }
            }
            result
        })
        .collect();
    RgbImage {
        width,
        height,
        pixels,
    }
}

fn cubic_weight(distance: f64) -> f32 {
    let d = distance.abs();
    let weight = if d < 1.0 {
        ((1.25 * d - 2.25) * d) * d + 1.0
    } else if d < 2.0 {
        ((-0.75 * d + 3.75) * d - 6.0) * d + 3.0
    } else {
        0.0
    };
    weight as f32
}

fn resized_reference(image: &RgbImage, [width, height]: [usize; 2]) -> RgbImage {
    if width <= image.width && height <= image.height {
        return reduced_rgb(image, [width, height]);
    }
    let axis = |out: usize, input: usize| {
        (0..out)
            .map(|i| {
                let point = (i as f64 + 0.5) * input as f64 / out as f64 - 0.5;
                let start = point.floor() as isize - 1;
                std::array::from_fn::<_, 4, _>(|i| {
                    let sample = start + i as isize;
                    (
                        sample.clamp(0, input as isize - 1) as usize,
                        cubic_weight(point - sample as f64),
                    )
                })
            })
            .collect::<Vec<_>>()
    };
    let columns = axis(width, image.width);
    let rows = axis(height, image.height);
    let pixels = (0..width * height)
        .into_par_iter()
        .map(|i| {
            let mut result = [0.0; 3];
            for (y, wy) in rows[i / width] {
                for (x, wx) in columns[i % width] {
                    let pixel = image.pixels[y * image.width + x];
                    for channel in 0..3 {
                        result[channel] += wy * wx * pixel[channel];
                    }
                }
            }
            result
        })
        .collect();
    RgbImage {
        width,
        height,
        pixels,
    }
}

fn color_byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn png_url(pixels: &[[u8; 3]], width: usize, height: usize) -> Result<String, String> {
    let mut buffer = Vec::new();
    PngEncoder::new(&mut buffer)
        .write_image(
            pixels.as_flattened(),
            width as u32,
            height as u32,
            ExtendedColorType::Rgb8,
        )
        .map_err(|error| format!("Could not encode preview: {error}"))?;
    Ok(format!("data:image/png;base64,{}", STANDARD.encode(buffer)))
}

fn render_url(image: &RgbImage, view: ViewSettings) -> Result<String, String> {
    let gamma = (view.gamma as f32).max(1e-6).recip();
    let contrast = view.contrast as f32;
    let brightness = view.brightness as f32;
    let pixels: Vec<_> = image
        .pixels
        .par_iter()
        .map(|pixel| {
            pixel.map(|value| {
                let display = value.clamp(0.0, 1.0).powf(gamma);
                color_byte((display - 0.5) * contrast + 0.5 + brightness)
            })
        })
        .collect();
    png_url(&pixels, image.width, image.height)
}

fn preview_channel(value: f32) -> f32 {
    (value * 4.0).clamp(0.0, 1.0).powf(1.0 / 2.2)
}

pub(super) fn preview_url(image: &RgbImage, limit: usize) -> Result<String, String> {
    let size = fit_size(image.width, image.height, limit);
    let mut display = RgbImage {
        width: image.width,
        height: image.height,
        pixels: image
            .pixels
            .par_iter()
            .map(|pixel| pixel.map(|v| f32::from(color_byte(preview_channel(v))) / 255.0))
            .collect(),
    };
    if size != [display.width, display.height] {
        display = reduced_rgb(&display, size);
    }
    let pixels: Vec<_> = display
        .pixels
        .par_iter()
        .map(|pixel| pixel.map(color_byte))
        .collect();
    png_url(&pixels, display.width, display.height)
}

pub(super) fn preview_sharpness(image: &RgbImage) -> f64 {
    let gray: Vec<_> = image
        .pixels
        .par_iter()
        .map(|pixel| {
            let [r, g, b] = pixel.map(|v| f64::from(color_byte(preview_channel(v))));
            (0.299 * r + 0.587 * g + 0.114 * b).round()
        })
        .collect();
    laplacian_variance(&gray, image.width, image.height)
}

fn laplacian_variance(gray: &[f64], width: usize, height: usize) -> f64 {
    let reflect = |i: usize, extent: usize| {
        let left = if i == 0 { 1.min(extent - 1) } else { i - 1 };
        let right = if i + 1 == extent {
            extent.saturating_sub(2)
        } else {
            i + 1
        };
        [left, right]
    };
    let (sum, squared) = gray
        .par_iter()
        .enumerate()
        .map(|(i, value)| {
            let (x, y) = (i % width, i / width);
            let [left, right] = reflect(x, width);
            let [top, bottom] = reflect(y, height);
            let lap = gray[y * width + left]
                + gray[y * width + right]
                + gray[top * width + x]
                + gray[bottom * width + x]
                - 4.0 * value;
            (lap, lap * lap)
        })
        .reduce(|| (0.0, 0.0), |(s1, q1), (s2, q2)| (s1 + s2, q1 + q2));
    let count = gray.len() as f64;
    (squared / count - (sum / count).powi(2)).max(0.0)
}

fn project(matrix: &[[f64; 3]; 3], x: f64, y: f64) -> Option<[f64; 2]> {
    let [u, v, w] = matrix.map(|[a, b, c]| a * x + b * y + c);
    if !w.is_finite() || w.abs() < 1e-12 {
        return None;
    }
    let xy = [u / w, v / w];
    xy.iter().all(|value| value.is_finite()).then_some(xy)
}

struct GreenPlane {
    width: usize,
    height: usize,
    values: Vec<f32>,
    ref_to_frame: [[f64; 3]; 3],
}

impl GreenPlane {
    fn sample(&self, x: f64, y: f64, source_size: [f64; 2]) -> (f64, f64) {
        let Some([u, v]) = project(&self.ref_to_frame, x, y) else {
            return (0.0, 0.0);
        };
        let u = (u + 0.5) * self.width as f64 / source_size[0] - 0.5;
        let v = (v + 0.5) * self.height as f64 / source_size[1] - 0.5;
        if u <= -1.0 || v <= -1.0 || u >= self.width as f64 || v >= self.height as f64 {
            return (0.0, 0.0);
        }
        let (x, y) = (u.floor() as isize, v.floor() as isize);
        let (fx, fy) = (u - x as f64, v - y as f64);
        let mut value = 0.0;
        let mut support = 0.0;
        for (dy, wy) in [1.0 - fy, fy].into_iter().enumerate() {
            for (dx, wx) in [1.0 - fx, fx].into_iter().enumerate() {
                let (xx, yy) = (x + dx as isize, y + dy as isize);
                if xx >= 0 && yy >= 0 && (xx as usize) < self.width && (yy as usize) < self.height {
                    let weight = wx * wy;
                    value +=
                        f64::from(self.values[yy as usize * self.width + xx as usize]) * weight;
                    support += weight;
                }
            }
        }
        (value, support)
    }
}

fn alignment_map(
    output: &ProcessResult,
    frames: Vec<RawFrame>,
    control: &Control,
) -> Result<String, JobError> {
    let [width, height] = fit_size(output.image.width, output.image.height, MAP_DIM);
    let source_size = [f64::from(output.roi.width), f64::from(output.roi.height)];
    let mut planes = Vec::new();
    for (frame, alignment) in frames.into_iter().zip(&output.alignment.frames) {
        if !alignment.used {
            continue;
        }
        control.check()?;
        let image = frame.linear_rgb()?;
        let size = fit_size(image.width, image.height, MAP_DIM);
        let reduced = reduced_rgb(&image, size);
        let values = reduced.pixels.into_iter().map(|pixel| pixel[1]).collect();
        planes.push(GreenPlane {
            width: reduced.width,
            height: reduced.height,
            values,
            ref_to_frame: alignment.matrix,
        });
    }
    let n = planes.len().max(1) as f64;
    let mut dev = vec![(0.0, false); width * height];
    dev.par_chunks_mut(width)
        .enumerate()
        .try_for_each(|(row, values)| {
            control.check()?;
            let y = (row as f64 + 0.5) * source_size[1] / height as f64 - 0.5;
            for (col, entry) in values.iter_mut().enumerate() {
                let x = (col as f64 + 0.5) * source_size[0] / width as f64 - 0.5;
                let (sum, squared, support) =
                    planes
                        .iter()
                        .fold((0.0, 0.0, 0.0), |(sum, squared, support), plane| {
                            let (value, covered) = plane.sample(x, y, source_size);
                            (sum + value, squared + value * value, support + covered)
                        });
                *entry = (
                    (squared / n - (sum / n).powi(2)).max(0.0).sqrt(),
                    support > 0.5,
                );
            }
            Ok::<_, EngineError>(())
        })?;
    let mut covered: Vec<_> = dev
        .iter()
        .filter_map(|&(std, valid)| valid.then_some(std))
        .collect();
    covered.sort_unstable_by(f64::total_cmp);
    let percentile = (covered.len().saturating_sub(1)) as f64 * 0.95;
    let lower = covered
        .get(percentile.floor() as usize)
        .copied()
        .unwrap_or(0.0);
    let upper = covered
        .get(percentile.ceil() as usize)
        .copied()
        .unwrap_or(0.0);
    let mut span = lower + (upper - lower) * percentile.fract();
    if span <= 1e-9 {
        span = covered.last().copied().unwrap_or(0.0) + 1e-6;
    }
    let values: Vec<_> = dev
        .into_iter()
        .map(|(std, valid)| {
            if valid {
                (1.0 - std / span).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let minimum = values.iter().copied().fold(1.0_f64, f64::min);
    let delta = values.iter().copied().fold(0.0_f64, f64::max) - minimum;
    let pixels: Vec<_> = values
        .into_par_iter()
        .map(|value| {
            turbo(if delta > 1e-9 {
                (value - minimum) / delta
            } else {
                0.0
            })
        })
        .collect();
    png_url(&pixels, width, height).map_err(JobError::Other)
}

fn turbo(value: f64) -> [u8; 3] {
    [
        [
            0.13572138,
            4.61539260,
            -42.66032258,
            132.13108234,
            -152.94239396,
            59.28637943,
        ],
        [
            0.09140261,
            2.19418839,
            4.84296658,
            -14.18503333,
            4.27729857,
            2.82956604,
        ],
        [
            0.10667330,
            12.64194608,
            -60.58204836,
            110.36276771,
            -89.90310912,
            27.34824973,
        ],
    ]
    .map(|coefficients| {
        let channel = coefficients
            .into_iter()
            .rev()
            .fold(0.0, |sum, term| sum * value + term);
        color_byte(channel as f32)
    })
}

pub(super) fn build_result(
    output: &ProcessResult,
    frames: Vec<RawFrame>,
    plan: &WorkPlan,
    request: &ProcessRequest,
    adapter: Option<&str>,
    use_map: bool,
    fusion_reason: &str,
    control: &Control,
) -> Result<DisplayResult, JobError> {
    control.check()?;
    output.image.validate()?;
    output.reference.validate()?;
    let reference_index = output.alignment.reference_index;
    let alignments = &output.alignment.frames;
    if alignments.len() != plan.items.len() || reference_index >= alignments.len() {
        return Err(JobError::Other(
            "Processing returned invalid alignment data".to_owned(),
        ));
    }
    let mut rows = Vec::with_capacity(alignments.len());
    let mut sum_zncc = 0.0;
    let mut min_zncc = 1.0_f64;
    let mut sum_residual = 0.0;
    let mut kept = 0;
    let [cx, cy] = [
        (f64::from(output.roi.width) - 1.0) * 0.5,
        (f64::from(output.roi.height) - 1.0) * 0.5,
    ];
    let anchor = project(&alignments[0].matrix, cx, cy).unwrap_or([cx, cy]);
    for (index, (frame, input)) in alignments.iter().zip(&plan.items).enumerate() {
        let (shift, zncc, residual) = if frame.used {
            let zncc = finite(frame.zncc).clamp(0.0, 1.0);
            let residual = finite(frame.residual).max(0.0);
            let point = project(&frame.matrix, cx, cy).unwrap_or([cx, cy]);
            kept += 1;
            sum_zncc += zncc;
            min_zncc = min_zncc.min(zncc);
            sum_residual += residual;
            ([anchor[0] - point[0], anchor[1] - point[1]], zncc, residual)
        } else {
            ([0.0, 0.0], 0.0, 0.0)
        };
        rows.push(json!({
            "id": input.id,
            "shift": if index == 0 { [0.0, 0.0] } else { shift },
            "zncc": zncc,
            "residual": residual,
            "used": frame.used,
        }));
    }
    let mean_zncc = sum_zncc / kept.max(1) as f64;
    let min_zncc = if kept == 0 { 0.0 } else { min_zncc };
    let residual = sum_residual / kept.max(1) as f64;
    let score = if kept == 0 {
        0.0
    } else {
        0.6 * mean_zncc + 0.4 * (-residual).exp()
    };
    let (level, verdict) = if score >= 0.75 {
        ("ok", "Excellent alignment")
    } else if score >= 0.50 {
        ("warn", "Fair alignment")
    } else {
        ("bad", "Poor alignment")
    };
    let alignment = json!({
        "score": score,
        "level": level,
        "message": format!("{verdict} (mean ZNCC {mean_zncc:.2}, {residual:.2} px residual)"),
        "mean_zncc": mean_zncc,
        "min_zncc": min_zncc,
        "per_frame": rows,
        "map": alignment_map(output, frames, control)?,
    });

    let metrics = &output.metrics;
    let ran_on_gpu = matches!(metrics.backend, Backend::Gpu);
    let backend = if ran_on_gpu { "gpu" } else { "cpu" };
    let fusion = if use_map { "map" } else { "demosaic_drizzle" };
    let robust_reason = match (request.robust_fusion, metrics.robust_fusion) {
        (Some(true), true) => "forced on by request",
        (Some(false), false) => "forced off by request",
        (_, true) => "auto: robust fusion used",
        (_, false) => "plain fusion",
    };
    let report = json!({
        "used_frames": metrics.used_frames,
        "total_frames": metrics.total_frames,
        "ratio": output.ratio,
        "hr_shape": [output.image.height, output.image.width, 3],
        "roi": [output.roi.x, output.roi.y, output.roi.width, output.roi.height],
        "roi_clipped": plan.roi_clipped || output.roi_clipped,
        "low_coverage_warning": metrics.used_frames * 5 < metrics.total_frames,
        "memory_warning": plan.memory_warning,
        "metrics": {
            "hf_gain_db": finite(metrics.hf_gain_db),
            "hf_gain_db_linear": finite(metrics.hf_gain_db),
            "sharpness_ratio": finite(metrics.sharpness_ratio),
            "mean_shift_px": finite(metrics.mean_shift_px),
            "max_shift_px": finite(metrics.max_shift_px),
            "registration": request.registration.label(),
            "mean_align_score": mean_zncc,
            "reference_index": reference_index,
            "fusion": fusion,
            "fusion_reason": fusion_reason,
            "iterations": metrics.iterations,
            "ibp_iterations": if use_map { 0 } else { metrics.iterations },
            "coverage": finite(metrics.coverage),
            "backend": backend,
            "gpu_device": if ran_on_gpu { adapter } else { None },
            "opencl_scatter": backend,
            "opencl_device": if ran_on_gpu { adapter } else { None },
            "opencl_reason": metrics.backend_reason,
            "cfa_kr_engine": backend,
            "robust_active": metrics.robust_fusion,
            "robust_reason": robust_reason,
        },
    });
    control.check()?;
    let size = fit_size(output.image.width, output.image.height, DISPLAY_DIM);
    let (fused, before) = rayon::join(
        || reduced_rgb(&output.image, size),
        || resized_reference(&output.reference, size),
    );
    Ok(DisplayResult {
        report,
        alignment,
        fused,
        before,
    })
}

fn finite(value: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}
