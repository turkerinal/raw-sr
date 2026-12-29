# 2× burst reconstruction quality

Approval #397. Reproduce from the repository root with
`PYTHONPATH=. venv/bin/python scripts/measure_burst_quality.py docs/TAURI_BURST_QUALITY.json`.
The script builds the Rust parity example, creates temporary DNGs, and
records image metrics only. It requires the existing Python reference
environment and Rust dependencies. No CUDA Python run was made: CuPy is
absent. The measured Rust MAP is the engine's CPU `PreciseMap` path without
an explicit PSF, not controlled WP13, the calibrated precise fixture path,
or the Python CUDA default.

## Controls

Six independent analytic scenes, each captured at two noise levels and two
burst lengths (24 cases). Sampling uses a box-integrated continuous scene,
RGGB, a 12-bit code range, a pedestal, Poisson shot noise and Gaussian read
noise (70,000 electrons/3 read electrons; 1,800/7). Each 4-frame set is the
first four exposures of the 12-frame set. Truth independently integrates at
half-pixel pitch; neither observations nor truth use a solver's forward
model. The 4-frame grid has the four half-pixel phases; the 12-frame set
adds irregular offsets. These are simulated captures with known motion and
no extra lens PSF or moving objects.

All methods use the same frame-0 reference and coordinate grid, in linear
RGB with no display gamma. New scenes use equal black levels and neutral WB.
The script checks CFA, black level, WB, and Python/Rust camera-matrix
agreement. RGB outputs are compared to camera-matrix-developed truth.
The HR center is `(i+0.5)/2−0.5` in LR coordinates; executable checks pin
OpenCV's resize grid and the forward deposit of a known translated point.
Metrics discard a 12-HR-pixel border (8 for the original scene). On the
original scene, injecting ±1 HR pixel of shift or ±2% scale raises the
bicubic MSE from `2.40e-5` to at least `1.53e-4`. This detects the tested
grid mistakes independently of output ranking. The original scene retains
the previous approximation that averages the two green black levels.

PSNR is computed on linear RGB. SSIM uses linear luminance and an 11×11
Gaussian window. Slanted-edge sharpness is the 10–90% rise distance in LR
pixels; overshoot includes undershoot and is relative to the truth step.
Flat-area noise is the luminance error standard deviation, with bias
reported separately. Luminance SSIM can hide chroma errors, as the colour
case illustrates.

## Original 44.42 dB symptom

| Variant | PSNR dB |
| --- | ---: |
| Single-frame bicubic | 46.20 |
| Python CPU default | 44.41 |
| Rust default | 44.42 |
| Rust, known shifts | 44.50 |
| Rust, known shifts, no IBP | 44.74 |
| Direct CFA drizzle, known shifts | 35.29 |
| Rust CPU MAP | 47.14 |
| Ideal noiseless RGB samples, bicubic | 53.72 |
| Same ideal RGB samples, known-shift Python drizzle, no IBP | 46.92 |

The original deficit primarily arises before IBP in the drizzle
reconstruction; it persists with correct shifts and without Bayer
demosaicing in the ideal-RGB control. This control replaces each demosaiced
frame with exact scene samples and applies the standard Python deposit with
uniform weights. It isolates a limitation of the finite footprint and
resampling/normalization chain on this smooth scene, without separating
individual parts of that chain. One IBP step further costs about 0.24 dB
with known shifts, while exact alignment alone recovers only 0.08 dB.
The nearly identical Python default deficit is evidence of a shared
method limitation here. It does not resolve the separate per-pixel
Python/Rust equivalence failure.

## New scene results

Arithmetic mean PSNR in dB over the four noise/count conditions per scene.
Exact per-condition PSNR, SSIM, edge and flat metrics, frame counts,
iteration counts, and CFA support are in `TAURI_BURST_QUALITY.json`.

| Scene | Bicubic | Python CPU | Rust default | Rust known shifts | Direct CFA known shifts | Rust MAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 37.90 | 42.95 | 43.00 | 43.38 | 36.52 | 40.16 |
| Star | 23.77 | 22.37 | 23.64 | 27.76 | 25.62 | 18.58 |
| Texture | 25.50 | 26.37 | 26.03 | 28.77 | 27.66 | 16.82 |
| Slanted edge | 35.10 | 38.46 | 38.68 | 40.32 | 33.80 | 28.10 |
| Flat field | 39.23 | 44.78 | 44.84 | 46.66 | 40.38 | 40.01 |
| Colour | 22.53 | 21.17 | 21.39 | 24.11 | 29.73 | 18.58 |

- **Smooth and flat:** burst noise reduction beats bicubic despite the
  original chart's result. On the high-noise 12-frame flat region,
  luminance noise falls from `0.0122` to `0.0047`.
- **Star:** 27.6% of windowed truth energy is above LR Nyquist on either
  axis. Rust keeps just one frame at four exposures; changing only pose on
  those retained frames cannot help. At 12 low-noise exposures, the score
  rises from 23.93 to 26.14 dB with the same selection and known poses,
  then to 29.10 dB with all inputs. The latter change includes different
  confidence weighting as well as restored frames.
- **Texture:** 24.4% of truth energy is above LR Nyquist. Default PSNR rises
  modestly, but average luminance SSIM falls from `0.618` to `0.428`.
  Known shifts bring it to `0.675`; 12 low-noise frames with direct CFA
  reach `0.855`. PSNR alone misses the default's structural degradation.
- **Edge:** at low noise and four frames the default narrows the rise
  from `1.16` to `1.02` LR pixels and reduces overshoot from `3.96%` to
  `1.35%`. MAP narrows it further to `0.46` pixels but overshoots by
  `15.37%`. With known poses the one-step IBP tightens the edge, so its
  removal is not a general quality fix.
- **Colour:** known poses recover part of the loss; direct CFA with known
  shifts recovers much more. At 12 low-noise frames the scores are
  21.76 dB (default), 24.83 dB (known-pose RGB), and 34.78 dB (direct CFA).
  This tests Bayer-channel aliasing even though the scene is below the
  full LR-grid Nyquist limit. Direct CFA is the Python implementation
  with uniform weights and its own coverage/fill behavior, so the gain
  cannot be assigned to demosaicing alone. At four frames its interior
  channel support can be only two-thirds; at 12 it reaches full support.

## Recommendation

Keep the current default until a change is validated. Prioritize registration
and frame retention on genuinely aliased inputs, then evaluate a coverage-
gated direct-CFA route on colour/texture and camera bursts. Compare
footprint tuning or a single-frame fallback on smooth low-noise inputs
against the full matrix before changing solver policy. Removing IBP or
switching to the current MAP path globally is not supported by these
results. No production solver, fixture, or tolerance was changed.
