use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs::{self, Metadata},
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

use raw_sr_engine::{
    alignment::{self, AlignmentOptions, Registration},
    raw::{self, CfaPattern, RawFrame, RawMetadata},
    CancellationToken, Control, RgbImage, Roi,
};
use serde::Deserialize;
use serde_json::json;

use super::{view, JobError, Response};

const RAW_EXTENSIONS: &[&str] = &[
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "rw2", "orf", "pef", "raw",
    "tif", "tiff",
];
const MAX_FRAMES: usize = 24;
const MAX_SOURCE_FILE: u64 = 512 << 20;
const MAX_SENSOR_PIXELS: u64 = 150_000_000;
const MAX_SOURCES: usize = 4096;
const PREVIEW_CACHE: usize = 8;
const PREVIEW_DIM: usize = 1024;
const ANALYZE_DIM: usize = 512;
const MAX_ROI_PIXELS: u64 = 2048 * 2048;
const MAX_HR_PIXELS: u64 = 4096 * 4096;
const GIB: u64 = 1 << 30;

type Rect = [i32; 4];

#[derive(Deserialize)]
pub(super) struct ReadRequest {
    pub paths: Vec<String>,
}

impl ReadRequest {
    pub fn validate(&self) -> Result<(), String> {
        validate_paths(&self.paths)
    }
}

#[derive(Deserialize)]
pub(super) struct AnalyzeRequest {
    paths: Vec<String>,
    target_roi: Option<Rect>,
    search_area: Option<Rect>,
    #[serde(default = "default_ratio")]
    sr_ratio: f64,
    #[serde(default = "default_k_threshold")]
    k_threshold: f64,
}

impl AnalyzeRequest {
    pub fn validate(&self) -> Result<(), String> {
        validate_paths(&self.paths)?;
        validate_rect(self.target_roi)?;
        validate_rect(self.search_area)?;
        if !self.k_threshold.is_finite() || self.k_threshold < 0.0 {
            return Err("k_threshold must be nonnegative".to_owned());
        }
        if !(0.0 < self.sr_ratio && self.sr_ratio <= 8.0) {
            return Err("SR ratio must be greater than 0 and at most 8".to_owned());
        }
        Ok(())
    }
}

#[derive(Deserialize)]
pub(super) struct QualityRequest {
    paths: Vec<String>,
    #[serde(default = "default_blur_threshold")]
    threshold_ratio: f64,
}

impl QualityRequest {
    pub fn validate(&self) -> Result<(), String> {
        validate_paths(&self.paths)?;
        if !(0.0 < self.threshold_ratio && self.threshold_ratio <= 1.0) {
            return Err("threshold_ratio must be greater than 0 and at most 1".to_owned());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum RegistrationMode {
    #[default]
    Homography,
    Translation,
}

impl RegistrationMode {
    pub fn engine_mode(self) -> Registration {
        match self {
            Self::Homography => Registration::Homography,
            Self::Translation => Registration::Translation,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Homography => "homography",
            Self::Translation => "translation",
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Fusion {
    Auto,
    Map,
    DemosaicDrizzle,
}

#[derive(Deserialize)]
pub(super) struct ProcessRequest {
    pub paths: Vec<String>,
    target_roi: Option<Rect>,
    #[serde(default = "default_ratio")]
    pub sr_ratio: f64,
    #[serde(default)]
    pub registration: RegistrationMode,
    #[serde(default)]
    pub exclude: Vec<String>,
    pub use_opencl: Option<bool>,
    pub robust_fusion: Option<bool>,
    pub fusion: Option<Fusion>,
    memory_budget_bytes: Option<u64>,
}

impl ProcessRequest {
    pub fn validate(&self) -> Result<(), String> {
        validate_paths(&self.paths)?;
        validate_rect(self.target_roi)?;
        if !(1.0..=4.0).contains(&self.sr_ratio) {
            return Err("Processing supports SR ratios from 1× to 4×".to_owned());
        }
        if self.memory_budget_bytes == Some(0) {
            return Err("memory_budget_bytes must be positive".to_owned());
        }
        Ok(())
    }
}

fn default_ratio() -> f64 {
    2.0
}

fn default_blur_threshold() -> f64 {
    0.5
}

fn default_k_threshold() -> f64 {
    3.0
}

fn validate_paths(paths: &[String]) -> Result<(), String> {
    if paths.is_empty() {
        return Err("At least one frame is required".to_owned());
    }
    if paths.len() > MAX_FRAMES {
        return Err(format!("Too many frames ({} > {MAX_FRAMES})", paths.len()));
    }
    Ok(())
}

fn validate_rect(rect: Option<Rect>) -> Result<(), String> {
    if rect.is_some_and(|[_, _, w, h]| w <= 0 || h <= 0) {
        return Err("ROI width and height must be positive".to_owned());
    }
    Ok(())
}

fn raw_path(path: &str) -> Result<(PathBuf, Metadata), String> {
    let path = Path::new(path);
    let is_raw = |path: &Path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|ext| {
                RAW_EXTENSIONS
                    .iter()
                    .any(|allowed| ext.eq_ignore_ascii_case(allowed))
            })
    };
    if !path.is_absolute() {
        return Err("RAW path must be absolute".to_owned());
    }
    let canonical = path.canonicalize().map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => "File not found".to_owned(),
        _ => format!("Could not access file: {error}"),
    })?;
    if !is_raw(path) || !is_raw(&canonical) {
        return Err("Not a RAW file — this pipeline requires RAW sensor data.".to_owned());
    }
    let metadata =
        fs::metadata(&canonical).map_err(|error| format!("Could not access file: {error}"))?;
    if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_SOURCE_FILE {
        return Err("RAW input must be a nonempty regular file no larger than 512 MiB".to_owned());
    }
    Ok((canonical, metadata))
}

fn sensor_pixels(info: &RawMetadata) -> Result<u64, JobError> {
    let pixels = u64::from(info.width) * u64::from(info.height);
    if pixels == 0 || pixels > MAX_SENSOR_PIXELS {
        return Err(JobError::Memory(
            "RAW sensor dimensions exceed the decode limit".to_owned(),
        ));
    }
    Ok(pixels)
}

fn previews_allowed(info: &RawMetadata) -> Result<(), String> {
    let large = "RAW dimensions exceed the memory limit for preview";
    let pixels = sensor_pixels(info).map_err(|_| large.to_owned())?;
    if pixels.saturating_mul(40) > default_budget_bytes() {
        return Err(large.to_owned());
    }
    Ok(())
}

#[derive(Clone)]
pub(super) struct InputFile {
    pub id: String,
    pub path: PathBuf,
}

struct PreviewData {
    metadata: RawMetadata,
    image: RgbImage,
    sharpness: f64,
}

struct CachedPreview {
    path: PathBuf,
    modified: SystemTime,
    len: u64,
    preview: Arc<PreviewData>,
}

#[derive(Default)]
pub(super) struct Session {
    ids: HashMap<PathBuf, String>,
    previews: VecDeque<CachedPreview>,
}

impl Session {
    fn id_for(&mut self, path: &Path) -> Result<String, String> {
        if let Some(id) = self.ids.get(path) {
            return Ok(id.clone());
        }
        if self.ids.len() >= MAX_SOURCES {
            return Err("Too many source files in this session".to_owned());
        }
        let id = self.ids.len().to_string();
        self.ids.insert(path.to_owned(), id.clone());
        Ok(id)
    }

    pub fn is_source(&self, path: &Path) -> bool {
        self.ids.contains_key(path)
    }

    #[cfg(test)]
    pub fn register_source_for_test(&mut self, path: PathBuf) {
        let id = self.ids.len().to_string();
        self.ids.insert(path, id);
    }

    fn preview(&mut self, path: &Path, metadata: &Metadata) -> Result<Arc<PreviewData>, String> {
        let modified = metadata.modified().ok();
        let len = metadata.len();
        let cached = self.previews.iter().position(|entry| {
            entry.path == path && Some(entry.modified) == modified && entry.len == len
        });
        if let Some(entry) = cached.and_then(|index| self.previews.remove(index)) {
            let preview = Arc::clone(&entry.preview);
            self.previews.push_back(entry);
            return Ok(preview);
        }
        let info =
            raw::probe(path).map_err(|error| format!("Could not read RAW metadata: {error}"))?;
        previews_allowed(&info)?;
        let preview_dim = (info.width.max(info.height) / 2).clamp(1, PREVIEW_DIM as u32);
        let preview = raw::preview(path, preview_dim, &Control::default())
            .map_err(|error| format!("Could not decode RAW: {error}"))?;
        preview
            .image
            .validate()
            .map_err(|error| error.to_string())?;
        let sharpness = view::preview_sharpness(&preview.image);
        let preview = Arc::new(PreviewData {
            metadata: preview.metadata,
            image: preview.image,
            sharpness,
        });
        if let Some(modified) = modified {
            self.previews.retain(|entry| entry.path != path);
            self.previews.push_back(CachedPreview {
                path: path.to_owned(),
                modified,
                len,
                preview: Arc::clone(&preview),
            });
            if self.previews.len() > PREVIEW_CACHE {
                self.previews.pop_front();
            }
        }
        Ok(preview)
    }

    pub fn add_files(&mut self, paths: Vec<String>) -> Response {
        let mut accepted = Vec::with_capacity(paths.len());
        let mut rejected = Vec::new();
        let mut seen = HashSet::new();
        let mut best = 0.0_f64;
        for original in paths {
            let entry = (|| {
                let (path, metadata) = raw_path(&original)?;
                if !seen.insert(path.clone()) {
                    return Ok(None);
                }
                let preview = self.preview(&path, &metadata)?;
                let sharpness = preview.sharpness;
                let name = Path::new(&original)
                    .file_name()
                    .ok_or("File has no name")?
                    .to_string_lossy();
                let frame = json!({
                    "id": self.id_for(&path)?,
                    "path": path,
                    "name": name,
                    "width": preview.metadata.width,
                    "height": preview.metadata.height,
                    "thumbnail": view::preview_url(&preview.image, 160)?,
                    "preview": view::preview_url(&preview.image, PREVIEW_DIM)?,
                    "sharpness": sharpness,
                });
                best = best.max(sharpness);
                Ok::<_, String>(Some(frame))
            })();
            match entry {
                Ok(Some(frame)) => accepted.push(frame),
                Ok(None) => {}
                Err(reason) => rejected.push(json!({"path": original, "reason": reason})),
            }
        }
        for frame in &mut accepted {
            let sharpness = frame["sharpness"].as_f64().unwrap_or(0.0);
            frame["blurry"] = json!(best > 0.0 && sharpness < default_blur_threshold() * best);
        }
        Ok(json!({"frames": accepted, "rejected": rejected}))
    }

    pub fn resolve_paths(
        &mut self,
        paths: &[String],
        exclude: &[String],
    ) -> Result<Vec<InputFile>, String> {
        let known_ids: HashSet<_> = self.ids.values().cloned().collect();
        let literal: HashSet<_> = exclude.iter().map(String::as_str).collect();
        let mut seen = HashSet::new();
        let mut items = Vec::new();
        for (index, original) in paths.iter().enumerate() {
            let (path, _) = raw_path(original).map_err(|error| format!("{original}: {error}"))?;
            let existing = self
                .ids
                .get(&path)
                .is_some_and(|id| literal.contains(id.as_str()));
            let fallback = literal.contains(original.as_str())
                || literal.iter().any(|id| {
                    !known_ids.contains(*id)
                        && id.parse::<usize>().is_ok_and(|number| number == index)
                });
            if existing || fallback || !seen.insert(path.clone()) {
                continue;
            }
            items.push(InputFile {
                id: self.id_for(&path)?,
                path,
            });
        }
        if items.is_empty() {
            return Err("All frames were excluded".to_owned());
        }
        Ok(items)
    }

    pub fn quality(&mut self, request: QualityRequest) -> Response {
        let scores: Vec<_> = request
            .paths
            .iter()
            .map(|path| {
                raw_path(path)
                    .and_then(|(path, metadata)| self.preview(&path, &metadata))
                    .map_or(0.0, |preview| preview.sharpness)
            })
            .collect();
        let best = scores.iter().copied().fold(0.0, f64::max);
        let flags: Vec<_> = scores
            .iter()
            .map(|score| best > 0.0 && *score < request.threshold_ratio * best)
            .collect();
        Ok(json!({"flags": flags, "scores": scores}))
    }

    pub fn analyze(&mut self, request: AnalyzeRequest) -> Response {
        let count = request.paths.len();
        let mut previews = Vec::new();
        for (index, path) in request.paths.iter().enumerate() {
            let Ok((path, metadata)) = raw_path(path) else {
                continue;
            };
            if let Ok(preview) = self.preview(&path, &metadata) {
                let size = view::fit_size(preview.image.width, preview.image.height, ANALYZE_DIM);
                let image = view::reduced_rgb(&preview.image, size);
                previews.push((index, preview.metadata.clone(), image));
            }
        }
        let Some((_, metadata, reference)) = previews.first() else {
            return Ok(json!({
                "motion": {
                    "avg_shift": 0.0, "max_shift": 0.0, "sufficient": false,
                    "message": "No decodable frames.", "shifts": vec![[0.0; 2]; count],
                },
                "sr_ratio": {
                    "requested": request.sr_ratio, "achievable": 1.0,
                    "coverage_fraction": 0.0, "message": "No frames.",
                },
                "usable_frames": 0, "total_frames": count, "per_frame_usable": vec![false; count],
            }));
        };
        let [width, height] = [reference.width, reference.height];
        let [sx, sy] = [
            metadata.width as f64 / width as f64,
            metadata.height as f64 / height as f64,
        ];
        let px = |[x, y, w, h]: Rect| [x as f64 / sx, y as f64 / sy, w as f64 / sx, h as f64 / sy];
        let roi = request
            .target_roi
            .map_or([0.0, 0.0, width as f64, height as f64], px);
        let search = request.search_area.map(px);
        let common_w = previews
            .iter()
            .map(|(_, _, image)| image.width)
            .min()
            .unwrap_or(width);
        let common_h = previews
            .iter()
            .map(|(_, _, image)| image.height)
            .min()
            .unwrap_or(height);
        let shifts = if previews.len() > 1 && common_w >= 2 && common_h >= 2 {
            let frames: Vec<_> = previews
                .iter()
                .map(|(_, info, image)| analysis_frame(info.clone(), image, common_w, common_h))
                .collect();
            let options = AlignmentOptions {
                mode: Registration::Translation,
                reference_index: Some(0),
            };
            let result = alignment::register(&frames, &options, &Control::default())
                .map_err(|error| error.to_string())?;
            if result.frames.len() != previews.len() || result.reference_index != 0 {
                return Err("Alignment returned invalid analysis data".to_owned());
            }
            result
                .frames
                .into_iter()
                .map(|frame| frame.shift.map(|v| -v))
                .collect::<Vec<_>>()
        } else {
            vec![[0.0; 2]; previews.len()]
        };
        let mut source_shifts = vec![[0.0; 2]; count];
        let mut usable = vec![false; count];
        let mut total_src = 0.0;
        let mut max_src = 0.0_f64;
        let mut total_preview = 0.0;
        for (position, ((index, _, image), &[dx, dy])) in previews.iter().zip(&shifts).enumerate() {
            let shift = [dx * sx, dy * sy];
            source_shifts[*index] = shift;
            let magnitude = dx.hypot(dy);
            if position != 0 {
                total_preview += magnitude;
                let distance = shift[0].hypot(shift[1]);
                total_src += distance;
                max_src = max_src.max(distance);
            }
            let size = [image.width as f64, image.height as f64];
            usable[*index] = magnitude <= 0.5 * size[0].min(size[1])
                && overlap(roi, size, [dx, dy]) >= 0.5
                && search.is_none_or(|area| overlap(area, size, [dx, dy]) >= 0.5);
        }
        let comparisons = previews.len().saturating_sub(1).max(1) as f64;
        let avg = total_src / comparisons;
        let preview_avg = total_preview / comparisons;
        let suffix = if preview_avg < 0.1 {
            "too small for subpixel SR (need ≥0.1px)"
        } else if preview_avg > 5.0 {
            "too large, frames may be misaligned"
        } else {
            "suitable for subpixel SR"
        };
        let (achievable, coverage) = subpixel_coverage(&shifts, request.sr_ratio);
        let sr_suffix = if achievable >= request.sr_ratio * 0.8 {
            ""
        } else {
            " (insufficient subpixel diversity)"
        };
        Ok(json!({
            "motion": {
                "avg_shift": avg,
                "max_shift": max_src,
                "sufficient": (0.1..=5.0).contains(&preview_avg),
                "message": format!("Average inter-frame shift: {avg:.2}px — {suffix}"),
                "shifts": source_shifts,
            },
            "sr_ratio": {
                "requested": request.sr_ratio, "achievable": achievable, "coverage_fraction": coverage,
                "message": format!(
                    "Requested SR: {:.1}x — measurement-supported achievable: ~{achievable:.1}x{sr_suffix}",
                    request.sr_ratio,
                ),
            },
            "usable_frames": usable.iter().filter(|&&used| used).count(),
            "total_frames": count,
            "per_frame_usable": usable,
        }))
    }
}

fn analysis_frame(
    mut metadata: RawMetadata,
    image: &RgbImage,
    width: usize,
    height: usize,
) -> RawFrame {
    let cfa = CfaPattern {
        width: 0,
        height: 0,
        channels: Vec::new(),
    };
    metadata.width = width as u32;
    metadata.height = height as u32;
    metadata.cfa = cfa.clone();
    metadata.white_balance = [1.0; 4];
    metadata.camera_to_rgb = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut mosaic = Vec::with_capacity(width * height * 3);
    for row in image.pixels.chunks_exact(image.width).take(height) {
        mosaic.extend_from_slice(row[..width].as_flattened());
    }
    RawFrame {
        roi: Roi::full(metadata.width, metadata.height),
        metadata,
        mosaic,
        saturation: Vec::new(),
        cfa,
        demosaic_context: None,
    }
}

pub(super) fn overlap([x, y, w, h]: [f64; 4], [fw, fh]: [f64; 2], [dx, dy]: [f64; 2]) -> f64 {
    let iw = ((x + w).min(fw.min(fw + dx)) - x.max(dx.max(0.0))).max(0.0);
    let ih = ((y + h).min(fh.min(fh + dy)) - y.max(dy.max(0.0))).max(0.0);
    iw * ih / (w * h)
}

pub(super) fn subpixel_coverage(shifts: &[[f64; 2]], ratio: f64) -> (f64, f64) {
    if shifts.len() < 2 {
        return (1.0, 0.0);
    }
    let bins = ratio.ceil() as usize;
    let covered: HashSet<_> = shifts
        .iter()
        .map(|&shift| shift.map(|v| ((v.rem_euclid(1.0) * bins as f64) as usize).min(bins - 1)))
        .collect();
    let coverage = covered.len() as f64 / (bins * bins) as f64;
    let achievable = (shifts.len() as f64)
        .sqrt()
        .min(ratio)
        .min(coverage * ratio)
        .max(1.0);
    (achievable, coverage)
}

pub(super) struct WorkPlan {
    pub items: Vec<InputFile>,
    pub roi: Roi,
    pub roi_clipped: bool,
    pub max_output_pixels: usize,
    pub memory_warning: Option<String>,
}

impl WorkPlan {
    pub fn new(
        items: Vec<InputFile>,
        request: &ProcessRequest,
        token: &CancellationToken,
    ) -> Result<Self, JobError> {
        let mut width = u32::MAX;
        let mut height = u32::MAX;
        let mut largest_sensor = 0;
        let mut largest_file = 0;
        for item in &items {
            if token.is_cancelled() {
                return Err(JobError::Cancelled);
            }
            let (_, metadata) = raw_path(&item.path.to_string_lossy()).map_err(JobError::Other)?;
            let info = raw::probe(&item.path)?;
            largest_sensor = largest_sensor.max(sensor_pixels(&info)?);
            largest_file = largest_file.max(metadata.len());
            width = width.min(info.width);
            height = height.min(info.height);
        }
        let ratio = request.sr_ratio;
        let (roi, roi_clipped) = resolve_roi(width, height, request.target_roi, ratio);
        let output = [
            (f64::from(roi.width) * ratio).round_ties_even() as u64,
            (f64::from(roi.height) * ratio).round_ties_even() as u64,
        ];
        let output_pixels = output[0] * output[1];
        let per_pixel = 160 + 12 * items.len().saturating_sub(9) as u64;
        let budget = request
            .memory_budget_bytes
            .unwrap_or_else(default_budget_bytes);
        let roi_pixels = u64::from(roi.width) * u64::from(roi.height);
        let decode_peak = largest_file + largest_sensor * 8 + roi_pixels * items.len() as u64 * 15;
        let peak = (output_pixels * per_pixel).max(decode_peak);
        let detail = format!(
            "HR output {}x{} = {output_pixels} px at ratio {ratio} (ROI {}x{}, {} frames); estimated peak {:.2} GiB, budget {:.2} GiB",
            output[0], output[1], roi.width, roi.height, items.len(),
            peak as f64 / GIB as f64, budget as f64 / GIB as f64,
        );
        let limit = (budget / per_pixel).min(MAX_HR_PIXELS);
        if output_pixels > limit || peak > budget {
            return Err(JobError::Memory(format!(
                "Not enough memory for this request: {detail}. Reduce the SR ratio or the ROI and try again, or raise the memory budget (memory_budget_bytes)."
            )));
        }
        let memory_warning =
            (peak > budget - budget / 4).then(|| format!("{detail} — close to the memory limit."));
        Ok(Self {
            items,
            roi,
            roi_clipped,
            max_output_pixels: limit as usize,
            memory_warning,
        })
    }

    pub fn decode(
        &self,
        token: &CancellationToken,
        mut progress: impl FnMut(usize),
    ) -> Result<Vec<RawFrame>, JobError> {
        let mut frames = Vec::with_capacity(self.items.len());
        let ignore_progress = |_| {};
        let control = Control::new(token, &ignore_progress);
        for item in &self.items {
            progress(frames.len() + 1);
            let frame = raw::decode(&item.path, Some(self.roi), &control)?;
            if frame.roi != self.roi {
                return Err(JobError::Other(
                    "RAW dimensions changed while processing".to_owned(),
                ));
            }
            frames.push(frame);
        }
        Ok(frames)
    }
}

pub(super) fn resolve_roi(width: u32, height: u32, rect: Option<Rect>, ratio: f64) -> (Roi, bool) {
    let [x, y, w, h] =
        rect.map(|rect| rect.map(i64::from))
            .unwrap_or([0, 0, i64::from(width), i64::from(height)]);
    let cap = (MAX_ROI_PIXELS as f64).min(MAX_HR_PIXELS as f64 / (ratio * ratio));
    let area = w as f64 * h as f64;
    let scale = (cap / area).sqrt().min(1.0);
    let [mut rw, mut rh] = [
        (w as f64 * scale).floor().max(1.0) as i64,
        (h as f64 * scale).floor().max(1.0) as i64,
    ];
    rw = rw.min(i64::from(width));
    rh = rh.min(i64::from(height));
    while (rw * rh) as f64 > cap
        || (rw as f64 * ratio).round_ties_even() * (rh as f64 * ratio).round_ties_even()
            > MAX_HR_PIXELS as f64
    {
        if rw >= rh {
            rw -= 1;
        } else {
            rh -= 1;
        }
    }
    let x = (x + (w - rw) / 2).clamp(0, i64::from(width) - rw);
    let y = (y + (h - rh) / 2).clamp(0, i64::from(height) - rh);
    (
        Roi {
            x: x as u32,
            y: y as u32,
            width: rw as u32,
            height: rh as u32,
        },
        rw != w || rh != h,
    )
}

fn default_budget_bytes() -> u64 {
    let available = fs::read_to_string("/proc/meminfo").ok().and_then(|report| {
        report.lines().find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
                .map(|value| value.saturating_mul(1024))
        })
    });
    let memory_limit = fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok());
    let mut budget = available.map_or(2 * GIB, |bytes| (bytes / 5 * 3).clamp(2 * GIB, 6 * GIB));
    if let Some(limit) = memory_limit {
        budget = budget.min(limit / 5 * 3);
    }
    budget
}
