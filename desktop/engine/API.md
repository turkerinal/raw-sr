# raw-sr-engine: Rust integration contract

Cargo path dependency: `raw-sr-engine = { path = "../engine" }` (from `desktop/src-tauri`). Import as `raw_sr_engine`. The default `gpu` feature enables wgpu; `default-features = false` builds a CPU-only engine. Calls are synchronous; run them on a blocking worker. File IDs, job storage, base64 and renderer DTOs belong to the caller.

## Shared types

- `EngineError`, `Result<T>`: errors implement `std::error::Error`. Match `EngineError::Cancelled` and `EngineError::Memory` to distinguish cancellation or a size guard from other failures.
- `CancellationToken::default()`, `.clone()`, `.cancel()`, `.is_cancelled()`: shared atomic cancellation.
- `Control::new(&token, &callback)` with `callback: impl Fn(Progress) + Sync`; `Control::default()` for no callbacks or cancellation. `Progress { fraction: f32, stage: Stage }` uses fractions 0–1 within the operation. `Stage` variants: `Decode`, `Align`, `Fuse`, `Refine`, `Solve`, `Complete`.
- `Roi { x: u32, y: u32, width: u32, height: u32 }`: oriented source pixel rectangle, half-open on right/bottom.
- `RgbImage { width: usize, height: usize, pixels: Vec<[f32; 3]> }`: interleaved linear RGB in row-major order, generally normalized to 0–1.

## `raw`: file information, previews, and linear sensor samples

- `raw::probe(path: impl AsRef<Path>) -> Result<RawMetadata>`
- `raw::decode(path: impl AsRef<Path>, roi: Option<Roi>, control: &Control) -> Result<RawFrame>`
- `raw::preview(path: impl AsRef<Path>, max_dim: u32, control: &Control) -> Result<Preview>`
- `RawMetadata { width: u32, height: u32, orientation: u16, make: String, model: String, iso: Option<u32>, exposure_seconds: Option<f64>, aperture: Option<f64>, focal_length_mm: Option<f64>, cfa: CfaPattern, black_levels: [f32; 4], white_levels: [f32; 4], white_balance: [f32; 4], camera_to_rgb: [[f32; 3]; 3] }`. Dimensions are full, oriented output dimensions; orientation is the original EXIF orientation (1–8).
- `RawFrame { metadata: RawMetadata, roi: Roi, mosaic: Vec<f32>, saturation: Vec<bool>, cfa: CfaPattern }`; `cfa` is indexed in ROI-local coordinates, `mosaic` is black-subtracted and channel-normalized camera-linear data before WB/colour conversion. `CfaPattern { width: usize, height: usize, channels: Vec<u8> }` uses 0=R, 1=G, 2=B. `RawFrame::linear_rgb(&self) -> Result<RgbImage>` demosaics and converts colour.
- `Preview { metadata: RawMetadata, image: RgbImage, sharpness: f64 }`; `image` is linear and fits within `max_dim`.

## `alignment`: standalone burst registration

- `alignment::register(frames: &[RawFrame], options: &AlignmentOptions, control: &Control) -> Result<AlignmentResult>`; use previews for display and the RAW frames for registration.
- `AlignmentOptions { mode: Registration, reference_index: Option<usize> }`, `Default`. `Registration` is `Translation` or `Homography`.
- `AlignmentResult { reference_index: usize, frames: Vec<FrameAlignment> }`. `FrameAlignment { matrix: [[f64; 3]; 3], shift: [f64; 2], zncc: f64, residual: f64, overlap: f64, used: bool }`. Per-frame order matches input. `matrix` maps reference to moving frame in ROI-local LR coordinates, pixel centres at integer coordinates; shift is measured at the ROI centre in source pixels. `overlap` is a fraction in [0,1].

## `sr`: job entry points and outputs

- `sr::process(paths: &[PathBuf], options: &ProcessOptions, control: &Control) -> Result<ProcessResult>`
- `sr::reconstruct(frames: &[RawFrame], options: &ProcessOptions, control: &Control) -> Result<ProcessResult>` uses already-decoded, same-size, same-origin ROI frames.
- `ProcessOptions`, `Default`: `Solver` is `PreciseMap`, `DrizzleIbp` or `Wp13`; `Acceleration` is `Auto`, `Cpu` or `Gpu`; `RobustFusion` is `Auto`, `On` or `Off`. Ratio range is 1–4 inclusive.
- `Solver::Wp13` uses the public CPU measurement operator and projected L-BFGS solver. It currently requires an explicit `lens_sigma: Some([r, g, b])`, matching unsaturated Bayer frames and `RobustFusion::Off`. Explicit GPU requests fail; `Auto` runs on CPU. Saturation masks, robust motion and automatic PSF estimation are not implemented in this mode. The existing `PreciseMap` path is separate and is not yet Python-equivalent.
- `sr::reconstruct_with_inputs` accepts a `KnownInputs` reference containing a linear RGB initial image, reference-to-frame transforms, positive frame weights and first-pass iteration limit. It is intended for controlled comparisons; registration is not run.
- `sr::wp13::solve` exposes the CPU solver with explicit mosaics, transforms, weights, colour matrix and lens PSF. Its current public options implement Huber-TV, chroma and Nyquist priors without saturation masks, local fields, envelope bounds or discrepancy adaptation. `sr::operator::MeasurementOperator` separately exposes forward, adjoint and PSF kernels.
- `sr::precise_map::solve` provides controlled CPU precise reconstruction with explicit inputs. `Solver::PreciseMap` selects it for matching unsaturated Bayer frames with an explicit lens PSF and robust fusion disabled; otherwise the existing approximate path remains in use. Controlled fixture parity does not establish parity for other options or the default desktop path.
- `ProcessResult { image: RgbImage, reference: RgbImage, roi: Roi, roi_clipped: bool, ratio: f64, alignment: AlignmentResult, metrics: Metrics }`; `reference` is the selected source ROI on the LR grid.
- `Metrics { used_frames: usize, total_frames: usize, hf_gain_db: f64, sharpness_ratio: f64, mean_shift_px: f64, max_shift_px: f64, mean_zncc: f64, coverage: f64, robust_fusion: bool, iterations: usize, backend: Backend, backend_reason: String }`. `Backend` is `Cpu` or `Gpu`; a CPU fallback is reported explicitly.
- `sr::gpu_adapter() -> Option<String>` probes whether a usable hardware compute adapter can be opened (excluding software, virtual and unclassified adapters).

## `export`: rendering and TIFF

- `ViewTransform { gamma: f32, brightness: f32, contrast: f32 }`, `Default` (2.2, 0, 1).
- `export::render_rgb8(image: &RgbImage, view: ViewTransform) -> Result<Vec<u8>>`: packed RGB bytes; `export::render_png(image: &RgbImage, view: ViewTransform) -> Result<Vec<u8>>`: encoded PNG bytes.
- `export::write_tiff(path: impl AsRef<Path>, image: &RgbImage, kind: TiffKind) -> Result<()>`. `TiffKind::Linear` preserves the linear master; `TiffKind::Baked(ViewTransform)` applies the display adjustment before 16-bit quantization.
