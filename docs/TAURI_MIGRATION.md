# Tauri 2 migration: parity fixtures and historical interface inventory

The Python reference is revision `e294d9e9dccf3316110929d62c4a0901c78873b4`.
The intended application keeps the existing React/TypeScript renderer and calls Rust
through Tauri 2 IPC. The four engine boundaries are RAW, alignment, SR and TIFF.
The production Python engine is the reference for this phase.

## Run the Rust parity suite

```sh
cargo test --locked --manifest-path desktop/parity/Cargo.toml -- --nocapture
```

The independent test crate depends on `../engine` with GPU features disabled.
It reads the checked-in NPZ and DNG files directly and does not need Python, a
Tauri build, a GPU, or external RAW files. Each pixel or numeric comparison
prints the maximum absolute error, the limit and the number of values outside
the limit. A tolerance violation fails the test.

The Rust tests use the engine's public decode, registration, reconstruction,
processing, PNG and TIFF entry points. They report missing outputs for the
controlled MAP forward/adjoint, the per-channel PSFs, WP13, the pipeline's
per-pixel coverage and its frame weights. The engine's precise integration
case uses the frozen CFA observations and compares its resulting image,
homographies and projected points. It cannot inject the fixture's initial
image, poses, weights, PSFs or first-pass limit into `sr::reconstruct`.
Pipeline coverage is also compared as the fraction of pixels with support.

The pipeline compares the LR reference and uses the historical 2× bicubic
sampling grid to render the reference into before-panel PNGs. The historical
preview blur diagnostics, `/api/analyze` decisions and alignment verdict and
heatmap are application-layer outputs replayed by the Python generator.

## Replay or regenerate the historical Python fixtures

Run the generator against the historical Python implementation even after it
has been removed from the main checkout. Use Python 3.14.10 and the package
versions in [the fixture manifest](../tests/fixtures/tauri_parity/manifest.json).
LibRaw and OpenCV builds can affect demosaic and registration results.

```sh
root="$(git rev-parse --show-toplevel)"
scratch="$(mktemp -d)"
legacy="$scratch/python-reference"
git worktree add --detach "$legacy" e294d9e9dccf3316110929d62c4a0901c78873b4
cp "$root/scripts/generate_tauri_parity_fixtures.py" "$legacy/scripts/"
python3.14 -m venv "$scratch/venv"
"$scratch/venv/bin/python" -m pip install \
    numpy==2.5.5 scipy==1.18.1 rawpy==0.28.0 opencv-python==5.1.0.95 \
    tifffile==2026.12.12 fastapi==0.168.4 starlette==1.11.2 \
    httpx==0.29.0 uvicorn==0.58.0
(cd "$legacy" && "$scratch/venv/bin/python" -m scripts.generate_tauri_parity_fixtures \
    --fixtures "$root/tests/fixtures/tauri_parity" --check)
```

`--check` regenerates the inputs and replays the production functions against the
frozen data, using the checked-in DNGs for the actual decode and process calls.
Replace `--check` with `--write` to replace the reference files using synthetic
inputs only. For an optional private smoke run, use the same checkout and pass
`--real-raw-dir "$RAW_BURST_DIR"` in place of `--fixtures … --check`. This mode
takes the first four DNGs in sorted order, resolves a
centered ROI up to 160×128, and exercises load, analyze, process, render and TIFF
export with the actual files. Its outputs are temporary; the reference
directory contains only synthetic data.

The generator sets BLAS/OpenMP and OpenCV to one thread, disables CUDA visibility
and OpenCV OpenCL, and seeds OpenCV explicitly. Standalone MAP forces CPU
execution; the real `process` handler executes its native CPU auto-selection.
The integrated test uses FastAPI's in-process transport and the real job
manager, RAW decoder and SR engine. It does not call `/api/dev/synthetic`.

| Reference | Inputs and executed Python stages | Frozen outputs |
| --- | --- | --- |
| `capture-{0..3}.dng`, `capture-oriented.dng`, `raw.npz` | Analytic RGB chart sampled at four distinct subpixel phases and quantized to an uncompressed 96×80 Bayer DNG per capture. The tagged inputs have per-phase black levels, 12-bit white level, unequal WB, and a below-black/saturated sample pair outside the processing ROI. The oriented copy of the first capture carries EXIF orientation 6 (90° clockwise). `rawpy.imread`, `load_raw_linear`, `load_cfa_frame`, `orient_mosaic`. | Exact raw sensor codes, Bayer phase and normalized mosaics for all four files; full DCB RGB/green/calibrated mosaic/saturation for capture 0; odd-origin RGB/mosaic crop and CFA with/without WB; oriented RGB, sensor mosaic and phase at full resolution and after an odd crop, plus a Python-only in-memory check of the eight LibRaw orientation bit fields. |
| `alignment.npz` | Seeded textured 80×96 green plane and two warps with known motion (fractional translation and genuinely projective). `estimate_translation`, `estimate_homography`, `_alignment_score`, `_alignment_residual_px`, `to_drizzle_matrix`. | Green planes, true and estimated transforms, shifts, ZNCC, registration residuals, reference points and projected frame points, and frame-to-HR deposit matrices at 2.5×. |
| `solver.npz` | Four 18×24 Bayer observations with unequal weights and a BGGR pattern, a 36×48 RGB start image, non-identity colour matrix, and per-channel PSFs. `MAPForwardModel.forward` supplies the observations before a deterministic perturbation; `MAPForwardModel.adjoint` is independently checked with a dot-product identity. `map_super_resolution` runs CPU `wp13` and `precise` with fixed limits. | Inputs, PSF kernels, forward samples, adjoint, both solved linear images, and the transforms and projected points after precise pose refinement. The controlled precise case disables cross-validation, local fields and rejection. Both solutions improve MSE against synthetic truth. |
| `tiff.npz`, `master.tiff`, `baked.tiff` | A 2×4 RGB array with negative values, over-range values, rounding ties and distinct values in each channel. `Exporter.export_linear`, `Exporter.export_baked`, `ViewTransform` and the legacy preview quantizer. | Two real TIFFs and their decoded unsigned RGB16 code values, plus 8-bit preview values for an identity view. The code also checks that export leaves its source image intact. |
| `pipeline.npz` | The same four DNGs through the historical `/api/session/files`, `/api/analyze`, `/api/process`, job polling, result, render and both export types. Homography, 2×, ROI `(9, 11, 64, 52)`, OpenCL and ghost suppression set to off. | Four kept frames, selected reference, pipeline transforms/projected points/weights, 104×128 linear HR and coverage, the LR reference, source-space analysis shifts, alignment scores and map, preview pixels under both view transforms and both TIFF pixel arrays. This small ROI takes the ECC registration and CPU drizzle + one IBP route. |

NPZ members are ordinary little-endian NumPy arrays with no pickled objects;
Rust can read them with a compressed NPZ reader such as `ndarray-npy`. Image
axes are `(height, width[, RGB])`, stacked frames precede those axes, and
orientation matrices, transforms and colours are in row-major order. The
manifest carries request/options, expected decisions, Bayer metadata, frame
order and each array's maximum absolute per-element error. The pipeline's
`analyze_ratios` is `[requested, achievable, coverage_fraction]`;
`alignment_summary` is `[score, mean_zncc, min_zncc]`. Transforms and weights
follow the kept-frame order; the per-frame alignment arrays are in request
order.

Compare keys, shapes and dtypes before values. The declared tolerances use
`rtol = 0`; unlisted arrays and manifest decisions are exact. Values must be
finite. Exact TIFF checks cover one contiguous RGB page at 16 bits per sample
and the decoded linear codes. Baked export permits one code value in the
isolated case for float32 power differences; PNGs and TIFFs in the pipeline
allow small downstream changes from registration and fusion. Compare decoded
pixels rather than requiring identical codec metadata or compression bytes.
Compare projected points (0.06 LR px) in standalone alignment, the pipeline,
and after precise pose refinement, since comparing matrix entries alone can
hide perspective errors. Representative limits are
one 16-bit step for DCB RGB, `2e-6` for MAP forward/adjoint, `8e-4` for the WP13
output and `0.002` for the precise output. The limits are initial parity
thresholds for these inputs, not bounds on GPU error or performance.

The recorded external smoke run kept 4/4 camera frames, reported `ok` with
`robust_cpu` registration, and exported a 256×320 RGB result. The synthetic
references do not cover every proprietary RAW format, full-scene memory
pressure, the OpenCL/CUDA paths, or the precise depth/motion branches.

## Historical Electron and HTTP inventory

At the reference revision above, the data contract lives in
`desktop/src/renderer/src/api/types.ts`, the transport in
`desktop/src/renderer/src/api/client.ts`, and the consumers in
`desktop/src/renderer/src/App.tsx`. This inventory describes the Python and
Electron interfaces at that revision; the Rust integration contract lives in
[`desktop/engine/API.md`](../desktop/engine/API.md).

| Operation | Historical HTTP route | Inputs, outputs and use at the Python reference revision |
| --- | --- | --- |
| `health` | `GET /api/health` | `status`, `version`; checked immediately and every 5 s for the engine badge. |
| `capabilities` | `GET /api/capabilities` | Startup-only probe; UI reads CPU count, GPU availability/name and gate decision/reason. `python_executable`, `pyopencl` and OpenCL labels are legacy diagnostics. The Rust UI needs real wgpu adapter and fallback information. |
| `addFiles` | `POST /api/session/files` | Paths → accepted frame IDs, paths, source dimensions, thumbnail and preview PNG data URLs, blur score/flag, and per-file rejections. `session/preview` can re-render a path at 16–2048 px but has no renderer call. |
| `analyze` | `POST /api/analyze` | Active paths, nullable target/search rectangles, ratio → debounced motion, achievable ratio and per-frame usability. Rectangles and returned shifts are in source pixels. Feasibility internally uses downscaled preview pixels. |
| `process` | `POST /api/process` | Active paths, optional target ROI, ratio, registration, excluded IDs, GPU and ghost Auto/On/Off as `null`/`true`/`false`. Python additionally accepts a memory budget. Returns an ID immediately; full-resolution processing uses a background job. The search area is analysis-only. |
| `jobStatus`, `cancel`, `result` | `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `GET /api/jobs/{id}/result` | Poll at 400 ms for queued/running/done/error/cancelled, progress 0–100, message and optional memory classification. Result includes report, alignment/frame IDs/map, both images, dimensions and current view. Cancel is cooperative; result is available on `done`. |
| `render` | `POST /api/jobs/{id}/render` | Job ID and gamma/brightness/contrast → both matched PNG previews and dimensions; remembers the view, leaving linear pixels intact. |
| `export` | `POST /api/export` | Job ID, kind, save-dialog path, optional baked view → returned output path. React uses `master`/`baked`; HTTP additionally accepts `enhanced`/`enhanced_baked` and strength/preset. |
| `quality` | `POST /api/quality` | Paths and threshold → flags/scores; exposed in TS but unused in the React app. Development-only `/api/dev/synthetic` has no renderer contract. |

The reference revision's `desktop/src/shared/ipc.ts`,
`desktop/src/preload/index.ts` and `desktop/src/main/index.ts` expose the
native bridge.
`openRawFiles` selects multiple RAWs (`[]` on cancel;
`dng cr2 cr3 nef nrw arw srf sr2 raf rw2 orf pef raw tif tiff`); `saveFile`
selects TIFF (`null` on cancel, `.tiff` appended when no suffix);
`showItemInFolder` reveals the export. `setLanguage` and `showAbout` cover EN/TR
dialogs and the project link. `menuEntryMissing`/`installMenuEntry` own the
Linux AppImage menu prompt. `customFrame`, `windowAction`, `isMaximized` and
`onMaximizedChange` drive the custom window frame outside macOS and its
maximize/restore events. The existing shell also owns application icon,
external-link behavior, shortcuts and zoom/fullscreen. `backendPort` and
`backendToken` exist for Python HTTP discovery; direct IPC needs neither.

Job behavior to preserve at the transport boundary: a 24-path cap per batch;
an HR/ROI memory pre-check and an actionable job-time memory error; one process
job at a time; release the single-flight guard at or before terminal status;
only the latest heavy result remains exportable but older results still
render. Translate command errors into `Error` messages the existing toasts can
read. `exclude`/results must join on stable frame IDs: Python assigns batch-local
string indices, so separate add-file calls can currently collide. Direct IPC
needs session-stable IDs across repeated additions for that join to work.

The React ratio field accepts fractional values and clamps only the minimum
to 1×. FastAPI admits `0 < ratio <= 8`; the Rust API draft's `1..=4` would reject
some current UI inputs. Align frontend/command validation and backend support
before changing that range. GPU Auto/On/Off and ghost suppression Auto/On/Off
are separate settings and must remain separate when replacing the old OpenCL
request field.

## Engine inventory by Rust module

| Boundary | Python reference and invariants |
| --- | --- |
| **RAW** | `desktop/backend/session.py`: extension and decode validation, `_decode_scaled` cache keyed by `(path, mtime, max_dim)`, half-size default LibRaw preview, Laplacian blur flags, `load_reference_linear` for the honest comparison. `raw_sr/core/superres.py`: `load_raw_linear` performs DCB linear RGB, camera WB and no auto-brightening, sensor orientation, ROI crop, distinct channel black/white normalization, saturation marking before normalization, and per-channel matching of mosaic to RGB scale. `cfa_drizzle.load_cfa_frame` reads the raw pattern before postprocess; it rounds odd crop origins down to keep CFA phase, while `load_raw_linear` keeps the exact origin and shifts the pattern. The linear RGB path can merge LibRaw's second-green code; the diagnostic CFA path retains it. In Python `load_raw_linear`, reading `raw_pattern` after `postprocess` merges G2 into G1 and therefore mistakenly subtracts `black[1]` from G2 sites instead of `black[3]`. The Rust engine retains the correct per-channel black subtraction for all four Bayer phases; the `raw` parity test reconstructs Python's G2 black choice solely when comparing the RGB-matched mosaic against the frozen fixture. |
| **Alignment** | `estimate_translation` uses phase correlation, a window, and a low-response template fallback. Its displacement is a resampling shift (`moving(x) ≈ reference(x + dx)`), opposite the forward translation in ref→moving matrices. `estimate_homography` evaluates ECC seed/affine/projective fits with ZNCC and residuals. `robust_register.register_burst` combines RootSIFT matching, MAGSAC homography estimation, phase starts and robust pixel refinement; `SuperResolution._register_robust` uses it on eligible ROIs with both dimensions ≥128 px, with ECC fallback. `MotionAnalyzer`, `SRRatioAnalyzer` and `session.analyze` provide preview-domain motion/phase coverage and target/search overlap checks. The final report's translation is anchored to input frame 0; its projection matrices are anchored to the chosen reference. An ROI-center displacement from the chosen reference is a different quantity. |
| **SR solver** | `SuperResolution.run` resolves HR guards, exposure rejection/normalization, blur weighting, reference choice, registration acceptance, noise-weighted frame fusion and ghost-mode policy. Demosaic drizzle uses `_scatter_frames`/`drizzle` for support-weighted deposition and `iterative_back_projection` for refinement; `cfa_drizzle` also exposes direct CFA deposition/kernel regression. Geometry is pixel-centered: LR `(x,y)` maps to HR `(r*x+(r-1)/2, r*y+(r-1)/2)`; `to_drizzle_matrix` applies the inverse of the ref→frame homography first. `map_sr` supplies calibrated CFA warp/splat adjoints, per-channel PSF, colour matrix, noise model, priors and CPU/GPU optimizers; `map_precise.solve_precise` adds multi-pass pose/photometric refinement, optional local flow, rejection and held-out parameter tuning. Python auto selects precise MAP at integer 2×/3×/4× when CUDA and memory permit; otherwise it uses demosaic drizzle+IBP. `local_align`, `reg_refine`, `cfa_heldout`, `pnp_sr` and `enhance` cover optional local alignment/refinement, evaluation and enhancement, outside this phase's measured cases. |
| **TIFF / rendering** | `Exporter.export_linear` clamps then rounds float32 ×65535 to nearest-even `uint16`, with no gamma. Baked export clips, applies inverse gamma, contrast about 0.5, brightness, then clips and quantizes with the same ties-even rule. PNG preview quantization uses half-up rounding (`floor(255*x + 0.5)` for `x` in `[0, 1]`). `desktop/backend/imaging.py` handles display-only exposure, resizing, PNG and the Turbo alignment heatmap. The before image is the selected reference re-decoded with the preview pipeline and bicubically resampled to the HR grid. |

The Rayon implementation can parallelize independent frame work and image
tiles while preserving result order and deterministic accumulation for CPU
reference runs. Current OpenCV OpenCL scatter and CuPy/CUDA paths are separate;
the wgpu implementation should report the selected path and use the frozen
CPU operator and image fixtures to check forward/adjoint, fusion and CPU
fallback. A passing Python replay validates the reference; Rust CPU and GPU
parity require their own executions against the same fixture set.

## Earlier status on 2026-12-28

At that point the parity suite had 8 passes and 3 failures. The entries below
are historical; later sections record fixes and further measurements. The
Python engine stays until parity is settled.

- `pipeline::dng_burst_to_drizzle_ibp_png_and_tiff`: frame 2 is about 0.18 px from the Python pose and
  carries into `linear_hr`, coverage and TIFF. The working hypothesis, not independently confirmed, is that
  OpenCV ECC does not converge on this 64×52 ROI. Check both poses against the synthetic truth first.
  `linear_before` now matches all 9984 samples after the AHD rounding correction.
- `solver::precise_sr_and_refined_projected_points`: poses are up to 1.45 px off and the image up to 0.138.
- `solver::controlled_map_operator_and_wp13_need_public_engine_entry_points`: the forward/adjoint operator,
  PSF kernels and WP13 solver need public engine entry points.
- Not measured at that point: wgpu against CPU, `robust_register` on ROIs of at least 128 px, automatic ghost gate,
  a full application run with the native save dialog.
- Demosaic provenance was open at that point; it is settled under the licence position below.

## Investigation on 2026-12-28

The pipeline's third synthetic capture has a known reference-to-frame displacement
of approximately `(0.51, -0.31)` LR pixels. At ROI center Python's homography gives
`(0.4556, -0.3401)` and Rust's gives `(0.4619, -0.3076)`. The discrepancy is
therefore not a 0.18 pixel translation at the ROI center, and non-convergence has
not been established. The differences include affine and projective components.

The precise solver fixture is not an end-to-end registration fixture: Python receives
the known transforms and the supplied initial HR image, whereas the Rust test calls
`reconstruct`, which estimates both from the mosaics. Measuring before refinement
already shows a large mismatch; for frame 1, Rust's initial translation coefficients
are `(0.7567, 1.9855)` versus the supplied `(-0.44, 0.61)`. This does not establish
a shared cause with the pipeline discrepancy. A controlled solver API must accept
the same transforms, initial image, weights and options before solver parity can be
measured independently of registration.

The public CPU `sr::operator::MeasurementOperator` now exposes per-channel PSF
kernels and forward/adjoint operations. The frozen fixture independently verifies
the kernels, all forward and adjoint samples, and the adjoint identity. This is not
yet wired into the production MAP solver; WP13 and precise parity remain open.

The precise parity test now passes the same initial image, input homographies,
frame weights and first-pass iteration count as Python, through
`sr::reconstruct_with_inputs`. A zero-iteration test verifies those inputs are
retained. Standalone registration is measured separately and its maximum error on
the fixture's five points is 2.279 px. With the known inputs, precise output error
is 0.06596, refined transform coefficient error is 0.02680 and maximum per-coordinate
projected point error is 0.08994, all still above the existing tolerances. The
current approximate precise solver still differs in PSF, objective, optimization
and pass schedule, so supplying poses alone does not establish full input equivalence.

The WP13 CPU solver now uses the verified measurement operator, matched per-channel
PSFs, Huber-TV/chroma/Nyquist priors and projected L-BFGS. The frozen controlled
WP13 fixture passes both the standalone interface (maximum error `8.94e-7`) and
the `Solver::Wp13` reconstruction path (`5.99e-6`, limit `8e-4`). This path
currently requires unsaturated Bayer data, an explicit lens PSF and robust fusion
disabled. It does not implement GPU execution, saturation masks, local fields,
envelope bounds or discrepancy adaptation. The desktop still selects the older
`PreciseMap` or `DrizzleIbp` paths; WP13 parity must not be conflated with precise
or end-to-end parity.

The controlled precise MAP fixture now passes with the same initial image,
poses, weights and explicit PSF as Python. The standalone and reconstruction
paths use the measurement operator, WP13 passes, photometric and pose refinement,
and a blind-frequency prior. The reconstruction path selects this implementation
only for an explicit PSF, matching unsaturated Bayer frames and robust fusion
off; the default desktop precise path still uses the older implementation.
The end-to-end drizzle test remains failing; stage-by-stage isolation is not
yet complete.

Supplying the frozen Python registration matrices to the Rust drizzle/IBP path
isolates the major downstream difference: maximum `linear_hr` error becomes
`3.40e-5` (limit `1.5e-3`) and coverage error becomes `9.62e-5` (limit `1.5e-2`).
The reference AHD image discrepancy was independent of injected poses and has
since been fixed by matching LibRaw's diagonal interpolation rounding.

The opt-in parity `gpu` feature runs the older MAP path on CPU and wgpu with
the same synthetic burst and two solve iterations. On the NVIDIA GeForce RTX
3050 Laptop GPU using Vulkan, the maximum RGB difference was `8.94e-8`; this
does not verify the new CPU-only WP13/precise paths or other devices and inputs.

License position (approval #408): the Rust AHD implementation, which closely
tracked LibRaw's LGPL-2.1/CDDL-1.0 code, has been removed, and so has its
`NOTICE` entry. `raw/dcb.rs` is the only demosaicer. It follows LibRaw's DCB
code at revision `e082a6e54497959d758c9fa94c12b0c3bad3c3aa`, which carries
Jacek Gozdz's BSD-3-Clause notice; the full notice stays in `NOTICE`, which the
Tauri bundle includes with `LICENSE`. This is an engineering record, not legal
advice. Commits that contain `raw/ahd.rs` remain in this branch's history.

The Python engine still renders "Before" with LibRaw's AHD, so the Rust
"Before" now departs from it deliberately. The parity fixture keeps Python's
AHD arrays as a record and adds `linear_before_dcb`, `default_before_dcb_rgb`
and `rendered_before_dcb_rgb`, made by Python with LibRaw's DCB, the same
bicubic enlargement and the same view. The Rust tests compare against those
arrays with the limits the AHD arrays had.

Measured effect of the change: registration and both solvers already used DCB,
so on all four real bursts the Drizzle and MAP outputs were bit-identical with
either choice. Only the single-frame reference of a `DrizzleIbp` result changed.
Bicubically enlarged and scored against a held-out frame's CFA it gave:

| Series | AHD PSNR | DCB PSNR | Chroma noise ×1000, AHD → DCB | AHD–DCB PSNR |
| --- | ---: | ---: | ---: | ---: |
| 0919 | 31.41 | 31.43 | 8.05 → 8.92 | 40.9 |
| 0382 | 40.48 | 40.20 | 2.69 → 3.28 | 42.0 |
| 33TJ | 52.64 | 52.64 | 3.07 → 3.55 | 54.6 |
| 6G7M | 31.47 | 31.36 | 18.43 → 20.06 | 37.8 |

DCB costs at most 0.29 dB and 9–22% more chroma noise in "Before" only.

The ECC convergence check now applies the current iteration's update before
stopping, as OpenCV does. This changes the failing pipeline's maximum pose
coefficient error by less than `5e-6`; it does not resolve that failure. A
separate 192x160 textured synthetic translation test measured center error
`0.0021 px` and ZNCC `0.9998` for the existing ECC homography path; it does not
test Python's feature-based `robust_register` path.

OpenCV 5.1's `warpPerspective(..., INTER_LINEAR | WARP_INVERSE_MAP)` was
measured at fractional positions on a 6x6 float image and agrees with continuous
bilinear interpolation here. Forcing a 1/32-pixel interpolation grid reduced
one fixture's pose coefficient error but does not match this OpenCV behavior,
so it was not retained.

On a separate 64x52 analytic pair the first ECC homography update matches
OpenCV 5.1 within `2.5e-6` in coefficients, and the initial correlation differs
by less than `8e-8`. The remaining burst discrepancy must be investigated in
later iterations, masks, candidate selection or input differences; first-step
agreement alone does not establish the final cause.

For the pipeline burst, all four cropped Rust green planes were compared
directly with Python's `load_raw_linear` green planes: the maximum float
difference was zero. Feeding those Python planes into Rust registration gave
the same Rust pose, so the former AHD RGB discrepancy did not explain this
registration failure. For frame 2 at half scale, the initial ECC correlation
and the first three affine updates and first five homography updates agree with
OpenCV 5.1 to approximately `5e-6` in matrix coefficients, but the eventual
half-scale candidates differ substantially. Casting the Rust warp to float32
after each update alone did not materially change the final pipeline error.
The precise source of the later divergence and candidate selection remains
unresolved; no fixture or tolerance was changed.

OpenCV's own half-scale result is sensitive to the measured phase-correlation
seed on this burst: changing the seed by `2.26e-6` horizontally and `1.26e-6`
vertically changed the affine candidate's horizontal translation by `0.306 px`
and the homography candidate's by `0.554 px` (full-resolution coordinates).
This demonstrates sensitivity, not the sole cause of the final mismatch.

OpenCV 5.1's ECC implementation also preprocesses a supplied input mask and
zeros the input gradients outside it before warping. With no template mask,
warped pixels outside the validity mask can still contribute to the Hessian
and image projection. An experiment retaining these contributions without
changing mask preprocessing increased the pipeline's pose error to about
`0.25 px`; it is not a complete masked-path port and was not retained.

Historical: LibRaw's AHD opposite-color diagonal interpolation adds one before shifting by
two; the Rust implementation omitted that rounding term. Restoring it makes
the pipeline reference AHD image bit-identical to the Python fixture, verified
independently of the still-failing registration and end-to-end test.

The remaining end-to-end failure is now isolated to one ill-conditioned pose.
Frames 1 and 3 match Python. For frame 2, `scripts/measure_ecc_stability.py`
multiplies Python's own inputs by `1 ± 6e-8` noise, about one float32 rounding
step, and Python's pose then moves by a median `0.238 px` and up to `0.309 px`.
Rust is `0.279 px` from Python there. Against the synthetic truth the maximum
point errors are `0.275 px` for Python and `0.293 px` for Rust. Rendering those
perturbed Python poses exceeded the `0.0015` image limit in 29 of 30 trials,
while Rust at the unperturbed Python poses differs by `3.4e-5`
(`reference_poses_isolate_drizzle_and_ibp_from_registration`). Comparison with
the OpenCV 5.1 source found the same mask, gradient and border rules in the Rust
port. OpenCV forms and inverts the normal equations in float32, Rust in float64.
Matching this frame would need bit-identical OpenCV arithmetic.

### Replacement pipeline burst (approval #408)

The pipeline case now uses `textured-0..3.dng`. The old `capture-*.dng` burst
stays as the raw-decoding fixture and as the known unstable example that
`scripts/measure_ecc_stability.py` reports next to the new one. No tolerance
changed; the image limit is still `0.0015`.

The burst was not chosen by looking at Rust. The generator tries seeds 0, 1, 2…
of one textured scene and keeps the first whose Python poses all move at most
`0.006 px` (a tenth of the projected-point limit) in 30 trials of `6e-8`
relative noise. Seeds 0 and 1 failed with 0.95 and 3.24 px; seed 2 moved by less
than `1e-5 px` and is used. The criterion tests stability, not accuracy:
Python's own corner errors from the truth on it are 0.32, 0.55 and 0.85 px.

Rust first failed on it although the poses agreed within `0.0042 px`, which
exposed a real bug. Rust clipped samples to the white level before demosaicing;
LibRaw clips them after white-balance scaling. A second green site with a
higher black level then reached 65274 instead of 65535. The demosaic input now
keeps values above white, and the camera RGB of all four frames is
bit-identical to LibRaw. The burst holds 13–17 such samples per frame because
the scene's few negative values wrap in the generator's `uint16` conversion.
They were kept: removing them after seeing the Rust result would have hidden
the bug.

With that fix the pipeline test passes: `linear_hr` differs by at most
`1.417e-3` (limit `1.5e-3`, so the margin is small), pose coefficients by
`7.2e-7`, and "Before" by zero. The parity package has 17 passes and no failures.

On real DNGs the Rust and Python linear RGB crops are identical for 33TJ and
6G7M. For 0919 and 0382 they differ by a mean of `0.0013` and `0.0011`, because
LibRaw rounds the fractional DNG black level (about 51.86) down to 51 and Rust
keeps it. This is a deliberate departure.

## Closed tests run on 2026-12-29 (approval #408)

All three ignored Tauri tests were run unchanged on the RTX 3050 machine.

| Test | Result |
| --- | --- |
| Default request on a real burst with hardware GPU | Passed: automatic MAP, GPU backend, 8 of 8 frames, TIFF written |
| Default request matches Python default | Failed: maximum linear difference `0.1107`, limit `0.0015` |
| Default request improves on a single frame | Failed: `45.96 dB`, bicubic `46.20 dB` |

Both failures were followed up under approval #417.

### Quality test

Passes unchanged with `49.09 dB` against `46.20 dB`. The cause was the fixed MAP
colour smoothing; see the alignment document.

### Python comparison

The old test asked for the default on both sides, so it compared Rust MAP with
Python Drizzle. Solver and burst were separated (maximum linear RGB difference):

| Burst | Drizzle with Drizzle | MAP with CPU MAP |
| --- | --- | --- |
| Old `capture-*`, unstable pose | 0.0347 | 0.228 |
| Stable `textured-*` | 0.00142 | 0.775 |

The parity test now runs the application's Drizzle path against Python's Drizzle
default on the stable burst, with the same `0.0015` limit, and passes. The
automatic MAP choice is covered by
`automatic_map_requires_hardware_and_memory_and_respects_explicit_solver`.
A second test prints the four numbers above without a limit.

MAP does not match Python MAP and is not claimed to. The Rust solver has a
different step size, runs its priors in linear sRGB, weights colour differently
and tunes its settings per burst. The two results were checked against the known
scene instead, where Python CPU MAP scored `36.43 dB` on the old burst.

## Linux packages opened on 2026-12-29 (approval #417)

`NO_STRIP=true npx tauri build --bundles deb,appimage` in `desktop/` writes both
packages under `desktop/src-tauri/target/release/bundle/`.

| Package | Size | Checked |
| --- | --- | --- |
| AppImage | 117.3 MiB | Extracted and started with an empty home, a cleared environment and its own D-Bus session, on a virtual display |
| deb | 10.7 MiB | Built only; not installed. Depends on `libwebkit2gtk-4.1-0` and `libgtk-3-0` |

No library was missing on the build machine. Both the program and the bundled
libraries need glibc 2.44, so older distributions cannot run this build; a
release needs an older build system. No other distribution was tried.

The first package opened an empty window: WebKit reported `Failed to create GBM
buffer`. The application now sets `WEBKIT_DISABLE_DMABUF_RENDERER=1` on Linux
unless the variable already exists, and the window draws. This was seen under
Xwayland; a native Wayland session was not tried.

| Interface step, burst 0919, four frames | Result |
| --- | --- |
| File dialog, frame list and preview | Works |
| Target selection by dragging | Works, 634x423 |
| Progress and cancel | Work; cancel was pressed during registration |
| Processing on the RTX 3050 | Works; reports the MAP solver on the GPU, 1268x846 output |
| Before and after view, metrics, quality map | Shown |
| Start without `/dev/dri` and `/dev/nvidia*` | Window opens, but the header still says `GPU ✓` |
| Processing with GPU off, saving | Not tried |

Four progress messages had no Turkish text and now do.

## GPU indicator fix, save and CPU-only trials, and Ubuntu 22.04 bundles (approval #418)

### GPU indicator bug and fix

When `/dev/dri` and `/dev/nvidia*` were hidden, `wgpu` fell back to Mesa's GL
software rasterizer `llvmpipe (LLVM 23.1.7, 256 bits) (Gl)` (`DeviceType::Cpu`).
When Vulkan ICDs and `/dev/nvidia*` were hidden while `/dev/dri` remained
visible, `wgpu` opened `AMD Radeon Graphics (radeonsi, renoir, ...) (Gl)` as
`DeviceType::Other`. In both cases `map_gpu_memory_fits()` rejected the adapter
because `hardware` was `false`, while `sr::gpu_adapter()` returned its name
anyway and `App.tsx` checked legacy `capabilities.opencl` instead of the
engine's usable-adapter decision, leaving `GPU ✓` in the header.

`desktop/engine/src/sr/gpu.rs` now enumerates adapters, filters strictly to
usable hardware adapters (`DiscreteGpu` or `IntegratedGpu` and not a software
renderer such as `llvmpipe`, `lavapipe`, `softpipe`, `swrast`, `swiftshader`,
`mesa offscreen`, or `microsoft basic render driver`), prefers native backends
(`Vulkan`/`Metal`/`Dx12`) and discrete GPUs, and opens only an adapter that
passes the engine's compute limits and WGSL pipeline build. `sr::gpu_adapter()`,
`sr::map_gpu_memory_fits()`, `Runner`, `capabilities` and the React header
(`App.tsx`) all share this single gate.

### Ubuntu 22.04.5 LTS Linux packages

Built from commit `cc7f6b8` inside a rootless `unshare -r --map-auto` container
using the official `ubuntu-base-22.04.5-base-amd64.tar.gz` image (`libc6` 2.35,
`libwebkit2gtk-4.1-dev` 2.50.4, Rust 1.101.0, Node 22.24.0). The earlier host
glibc 2.44 packages under `desktop/src-tauri/target/release/bundle/` were left
in place.

| Package | Path | Size | Max GLIBC | Clean Ubuntu 22.04.5 container check |
| --- | --- | ---: | --- | --- |
| AppImage | `desktop/src-tauri/target/ubuntu-22.04/release/bundle/appimage/raw-sr_0.4.0_amd64.AppImage` | 84.35 MiB | 2.35 (main binary and all 174 bundled ELF files) | Started in a bare Ubuntu 22.04.5 container without `libwebkit2gtk-4.1-0` or `libgtk-3-0` installed; 1400×900 window drew with `GPU —` and `Engine ready` |
| deb | `desktop/src-tauri/target/ubuntu-22.04/release/bundle/deb/raw-sr_0.4.0_amd64.deb` | 10.66 MiB | 2.35 | Installed via `apt-get` (`Depends: libwebkit2gtk-4.1-0, libgtk-3-0`), `ldd` found no missing libraries, 1400×900 window drew with `GPU —` and `Engine ready`, then removed cleanly with `dpkg -r raw-sr` |

### Linux `0.5.0-beta.1` prerelease packages and licence compliance (approvals #422, #429, #432)

All desktop manifests (`desktop/package.json`, `desktop/package-lock.json`,
`desktop/src-tauri/Cargo.toml`, `desktop/src-tauri/tauri.conf.json`,
`desktop/engine/Cargo.toml`, `desktop/parity/Cargo.toml` and their lockfiles)
were aligned to `0.5.0-beta.1` (`Apache-2.0`). Verbatim third-party licence
texts (`LICENSES/LGPL-2.1.txt`, `LICENSES/MPL-2.0.txt`,
`LICENSES/Unicode-3.0.txt`, `LICENSES/BSD-3-Clause-Dropbox.txt`), `NOTICE`, and
`THIRD-PARTY-NOTICES.md` (covering static `rawler 0.8.0` under `LGPL-2.1`,
static `option-ext 0.2.0` under `MPL-2.0`, BSD-3-Clause DCB, and full runtime
crate/frontend inventories with `[patch.crates-io]` relinking instructions) are
bundled into `/usr/lib/raw-sr/` in both packages, and the runtime About dialog
displays the `rawler` (`LGPL-2.1`) and `option-ext` (`MPL-2.0`) copyright and
licence references. Relinking `raw-sr` against a locally modified copy of
`rawler-0.8.0-source.tar.gz` via `[patch.crates-io]` was verified end-to-end.

The Ubuntu 22.04.5 LTS (`libc6` 2.35, `libwebkit2gtk-4.1-dev` 2.50.4,
`libgtk-3-dev` 3.24.33, Rust 1.101.0, Node 22.14.0) AppImage excludes GTK's
unused TIFF pixbuf loader (`libpixbufloader-tiff.so`, `libtiff.so.5`, and
GPL-2+ `libjbig.so.0`), includes `/usr/share/common-licenses/*` and
`usr/lib/raw-sr/APPIMAGE-UBUNTU-PACKAGES.txt`, and is paired on the release page
with `rawler-0.8.0-source.tar.gz`, `option-ext-0.2.0-source.tar.gz`, and the
exact-version archive of all 38 bundled Ubuntu 22.04 copyleft source packages
(`raw-sr_0.5.0-beta.1_amd64.AppImage.ubuntu-22.04-lgpl-sources.tar`).

| Package | Path | Size | Max GLIBC | Clean Ubuntu 22.04.5 container check |
| --- | --- | ---: | --- | --- |
| AppImage | `desktop/src-tauri/target/ubuntu-22.04/release/bundle/appimage/raw-sr_0.5.0-beta.1_amd64.AppImage` | 84.23 MiB | 2.35 (main binary and all 171 bundled ELF files) | Started in a clean Ubuntu 22.04.5 container without `libwebkit2gtk-4.1-0` or `libgtk-3-0` installed (only desktop baseline X11/GL/fontconfig libs); 1400×900 window drew cleanly with `GPU —`, `Engine ready`, and the AppImage menu banner |
| deb | `desktop/src-tauri/target/ubuntu-22.04/release/bundle/deb/raw-sr_0.5.0-beta.1_amd64.deb` | 10.68 MiB | 2.35 | Installed via `apt-get` (`Version: 0.5.0-beta.1`, `Depends: libwebkit2gtk-4.1-0, libgtk-3-0`), `ldd` found no missing libraries, all bundled licence files verified, 1400×900 window drew cleanly with `GPU —` and `Engine ready`, then removed cleanly with `dpkg -r raw-sr` |

### Packaged interface trials on an isolated virtual display

Run with the Ubuntu 22.04.5 AppImage inside a private `kwin_wayland --virtual
--xwayland` session with an empty home and its own D-Bus session (burst `0919`,
four frames):

| Trial step | Result |
| --- | --- |
| TIFF save (Master Linear and Baked) | Saved 1294×972 RGB16 TIFFs (`7,546,882` bytes, `BitsPerSample=[16, 16, 16]`, `SamplesPerPixel=3`, `Photometric=2`, non-empty pixels; baked hash differs from linear master) |
| Overwrite confirmation (no `.tiff` suffix -> `Confirm TIFF replacement`) | Clicking `No` kept the existing sentinel file unchanged; clicking `Yes` replaced it with a verified 1294×972 RGB16 TIFF |
| Overwrite confirmation (explicit `.tiff` -> GTK native dialog) | Clicking `Cancel` kept the existing sentinel file unchanged; clicking `Replace` replaced it with a verified 1294×972 RGB16 TIFF |
| No-GPU run (`/dev/dri`, `/dev/nvidia*`, `/usr/share/vulkan/icd.d` hidden via `bwrap`) | Header shows `GPU —` (not `GPU ✓`); mid-run cancel on 1128×850 ROI stopped processing with `Processing cancelled.` and no result; 723×546 ROI auto run switched to `Drizzle` (`1 sweep` / `1 tur`), produced 1446×1092 output, and displayed `auto: no compatible hardware GPU` (`otomatik: uygun ekran kartı yok`); explicit GPU Off displayed `otomatik: ekran kartı kapalı` |

Not release-ready until these are done:

1. Build the Windows and macOS packages. The files under `desktop/release` and
   `desktop/bundle` are from the old Electron build.
2. Install and remove a built package on a clean system for Windows and macOS
   (Linux Ubuntu 22.04.5 clean install/remove and bare AppImage launch are done).
3. Squash the branch before publishing, because the removed AHD source is still
   in its history; see below.

### Publishing without the AHD history

Not done yet. When publishing is approved, build one commit from the finished
tree on top of the public main branch and push only that:

```
git fetch origin
git switch -c release/tauri origin/main
git read-tree -u --reset migration/tauri-rust
git commit -m "Move the desktop application to Tauri and Rust"
git diff --exit-code migration/tauri-rust
git log --oneline origin/main..HEAD
git log -G "ahd_" --oneline origin/main..HEAD -- desktop/engine
```

The first check must be empty, the second must show one commit, and the third
must show nothing. Do not push `migration/tauri-rust` or a tag that points into it.

## Latest verification

Remaining work (approval #396):

1. Validate and complete robust registration, including feature seeds, cost,
   candidate selection and large-ROI integration; close the separate ECC gap.
2. Keep the already implemented one-step drizzle default and verify its
   adapter-independent desktop regression test.
3. Pass the existing pipeline and actual desktop default parity checks.
4. Measure Python's actual CUDA MAP route and the Rust default against
   independently evaluated scene truth.
5. Demosaic provenance is settled by the removal of AHD; see the licence position.

Historical count at #396: the offline parity suite had 16 passes and one failing
end-to-end pipeline test; it now has 17 passes.
At that time the engine suite had 12 passes and Tauri 18, with two ignored
reference/quality tests; they now have 27 and 22 (with four ignored), plus 12
passing frontend tests. The opt-in legacy MAP GPU
comparison passes on the Vulkan device identified above. The default desktop
solver and Python's robust feature-based registration remain unverified for
parity, as do other GPU devices and the automatic ghost gate.

The explicit input-mask path now blurs and thresholds the mask and masks input
gradients before warping, matching OpenCV's masked ECC preprocessing. An
analytic masked pair matches OpenCV 5.1 after one and five homography updates.
The unmasked path also includes OpenCV's full-image boundary contributions.
With identical input planes and seed, the first divergence in the low-scale
affine solve moved from iteration 4 (`0.00121` coefficient difference) to
later than iteration 20 (under `8e-6`), and the homography stayed under
`4e-5` through iteration 20. This fixes a measured boundary-semantics error,
but increases the final pipeline pose coefficient difference from `0.1795`
to `0.2506`; seed sensitivity and later numerical differences still prevent
end-to-end parity. A separate out-of-bounds first-step test pins OpenCV 5.1
behavior, and the existing synthetic registration accuracy test still passes.
Phase-correlation window construction now follows OpenCV's float product
then square-root order; sampled window entries match OpenCV 5.1 exactly.
The change did not materially change the failing pipeline pose difference.
A further experiment using float32 Jacobians, inversion and residual projection
changed the pipeline pose difference to `0.1900`, but failed the existing
out-of-bounds OpenCV first-step assertion; it was discarded rather than
relaxing that assertion. It was not a complete reproduction of OpenCV's
numeric implementation.

An actual Python desktop backend request with only paths, 64x52 ROI and ratio
2.0 selected `demosaic_drizzle` because no CUDA GPU was available, even though
OpenCL selected the NVIDIA device. In contrast, the current Tauri desktop code
selects the older `PreciseMap` whenever a wgpu adapter is available at 2x.
Thus default-path parity is demonstrably not achieved on this machine; OpenCL,
CUDA and wgpu availability must not be treated as interchangeable. This
selection differs. A diagnostic comparison of the Python backend's linear
output against the Rust engine with the same default options chosen by Tauri
measured maximum RGB absolute difference `0.10225` on this machine. This is not
a permanent parity test and does not isolate selection from registration or
other differences.

User approval #404 temporarily returned automatic 2× to `DrizzleIbp` after a
blind comparison. The MAP defects behind it were found and fixed; causes,
measurements and the repeated blind reading are in `TAURI_ALIGNMENT_400.md`.
User approval #406 then restored the #402 policy below. The result view shows
the solver used and the reason for the choice.
The ignored test `default_request_uses_map_on_a_real_burst_with_hardware_gpu`
runs the desktop job and TIFF export on the burst in `RAW_SR_BURST`. On 0919
(8 frames, 384×384 ROI) it selected MAP on the NVIDIA GeForce RTX 3050 Laptop
GPU (Vulkan).

User approval #402 superseded the earlier read-only Opus decision to use
`DrizzleIbp` regardless of the adapter. Desktop
automatic requests at 2× select `PreciseMap` when all inputs are Bayer, GPU processing is enabled,
the wgpu adapter is classified as discrete or integrated, and the memory
guards pass. Otherwise they use `DrizzleIbp` with one iteration. Explicit
solver selections bypass this policy. A GPU or memory failure during
automatic MAP retries on CPU with drizzle, and the result reports both
the solver used and the fallback reason. Cancellation is propagated.

The policy uses Python's host limit of `3072² × 9` HR pixels times frame
count. wgpu has no portable CUDA `memGetInfo` or reusable CuPy pool counter.
The Rust preflight instead estimates buffers for the Rust solver, checks
device storage/buffer limits and uses 78% of the engine's GPU allocation
ceiling. This is not a measurement of free VRAM; actual GPU allocations
remain guarded at dispatch. CPU, virtual and unclassified adapters are
ineligible for automatic MAP. Python's auto policy also covers 3× and 4×;
approval #402 changes only 2×. Python CUDA MAP quality parity remains open.

An initial independent analytic-scene check is reproducible with
`scripts/measure_migration_quality.py`. On the synthetic DNG burst, excluding an
8-HR-pixel border and approximating the two green black levels by their mean,
linear-RGB PSNR was 46.20 dB for single-frame bicubic, 44.41 dB for Python
drizzle and 36.43 dB for explicitly selected Python MAP on CPU. The scene is
evaluated analytically, not through the MAP forward operator. This one scene
does not establish visible improvement, CUDA MAP quality, Rust output quality,
or generalize to other sensors; in particular drizzle is worse than bicubic
on this PSNR measurement. These results do not satisfy the required quality
evidence for the CUDA-default divergence.

The opt-in Tauri test
`default_request_improves_on_single_frame_against_analytic_scene` measures the
actual Rust default on the same analytic scene. Rust obtained `44.42 dB`
against `46.20 dB` for bicubic and therefore fails the test's improvement
assertion. The approximation, single-scene scope, and lack of CUDA reference
remain limitations; the test is ignored in the regular suite rather than
reported as an accepted quality result.

The follow-up [burst quality investigation](TAURI_BURST_QUALITY.md) reproduces
the original deficit with known poses and no IBP, and tests six additional
scenes at two noise levels and two frame counts. It identifies a shared
drizzle reconstruction deficit on the original smooth scene and separate
registration/retention limitations on aliased inputs. Solver policy is unchanged.

The robust-registration port has an independent CPU implementation of the
stationary hot-pixel repair stage. Synthetic tests verify moving spikes remain
and dense texture is not repaired, with the same results observed from Python.
On a separate seeded noisy 4x32x32 burst with stationary and moving spikes,
all 4096 resulting samples matched Python exactly.
It is not wired into desktop registration: RootSIFT/MAGSAC feature matching,
robust pixel refinement, selection, performance and full-pipeline parity
remain unfinished.
The pixel-refinement pyramid now has isolated area-halving and pixel-centre
transform primitives, tested for odd dimensions and projective transform
round-tripping; it is not yet connected to a refiner or production.
A read-only Claude Opus low consultation identified `precise_map::Fit`, rather
than `precise::Fit`, as a possible starting point for a separate single-plane
refiner. An isolated prototype reuses that fit with fixed residual-derived
sigma, ten steps and a 0.002 px stopping criterion. Its one-level result for
an analytic shifted image with gain and offset drift matches CPU Python within
0.002 px at the corners and centre. This does not verify multi-level behavior,
moving objects, or large-ROI precision, and is not wired into production.
After the refactor, the controlled precise solver remains passing and the
unchanged end-to-end suite remains at 16 passes and one failing ECC pipeline.
The median-filtered, percentile/asinh-stretched 8-bit feature view is also
ported and checked at representative pixels against Python; it does not yet
extract or match SIFT features.
RootSIFT normalization and the nearest-neighbor ratio filter are available as
separate tested primitives, but SIFT extraction, robust geometric estimation
and end-to-end comparison remain outstanding.
Two candidate pure-Rust SIFT crates were inspected but not added:
`sift-features` 0.1.0 fixes its contrast threshold at `0.04`, while Python
uses `0.015`; `sift-wgpu` 0.1.0 permits configuring the threshold but brings
wgpu 25 and other dependencies alongside this engine's wgpu 24. Neither has
been demonstrated to reproduce Python keypoints, matching or registration.
The latter also documents its `edge_threshold` field as unused in the
published source, which is a further mismatch with OpenCV SIFT's defaults.
Adding either requires a compatibility, performance and licensing review rather
than silently substituting it for the reference implementation.

`default_request_matches_python_default_linear_output` runs actual default
requests through the Python backend and Tauri job path, asserting the existing
`0.0015` linear RGB maximum-error tolerance. It is explicitly ignored in the
ordinary suite because the known registration mismatch makes it fail: after
the boundary correction, the measured difference is `0.034713805`. The Python half requires the project
virtual environment and the test currently targets no-CUDA Python.
