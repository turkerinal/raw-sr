# RAW registration closure and desktop MAP comparison

Comparison base: `26ff005`; same engine entry points and solver settings.
No Python parity fixture or acceptance threshold was changed.

## Registration

An independent seed comes from localized patches around high-structure points
in a low-pass RAW mosaic. This uses native samples for registration only;
it does not change RGB demosaicing or reconstruction. In a homography burst
with high-frequency content and at least one suspect pose, estimate the
reference-to-target shift directly, then independently match through another
frame. A path votes only if `A→B + B→C` agrees with `A→C` within 0.55 LR px.
We require more corroboration to replace a previously accepted modest shift
or reject a large false lock. The resulting translation still has to meet
the original ZNCC ≥0.20 and overlap ≥0.25. If two independent paths contradict
a large shift but the alternate also fails that gate, omit the frame.
Purely periodic scenes can still produce mutually consistent false matches.

| Case | Retained | PSNR, dB | Change in luminance SSIM |
| --- | ---: | ---: | ---: |
| Star, low noise, 4 | 1 → 4 | 23.38 → 26.79 | +0.083 |
| Star, high noise, 4 | 1 → 4 | 22.50 → 25.71 | +0.070 |
| Texture, low noise, 4 | 4 → 3 | 25.84 → 27.50 | +0.192 |
| Texture, high noise, 4 | 3 → 3 | 24.25 → 26.50 | +0.286 |
| Star, low noise, 12 | 6 → 12 | 27.53 → 28.88 | +0.032 |
| Star, high noise, 12 | 4 → 12 | 24.76 → 27.72 | +0.128 |
| Texture, low noise, 12 | 12 → 9 | 27.82 → 29.38 | +0.152 |
| Texture, high noise, 12 | 10 → 10 | 26.23 → 27.96 | +0.146 |

The three 17.35, 38.14 and 9.09 px false locks in the 12-frame low-noise
texture case are rejected: corroborated alternate poses did not pass the
ordinary gate. Other wrong poses are replaced; for instance frame 5 maximum
corner error drops from 8.77 px to 0.10 px. The new
[`TAURI_ALIGNMENT_CLOSURE_FRAMES.csv`](TAURI_ALIGNMENT_CLOSURE_FRAMES.csv)
records poses and gates frame by frame. One lesser false lock remains on
texture frame 4 (2.90 px maximum corner error).

Smooth, edge, flat and both 12-frame star conditions show no regression in
the measured metrics. The two earlier spiral seeds are unchanged. A new
4-frame weave scene with independent seeds 4813 and 6209 gives respectively
21.61 → 21.61 and 21.55 → 21.75 dB; both retain all four frames. The
engine suite has 16 passes. The unchanged Python parity suite has 16
passes and the prior end-to-end error (0.03471 versus a 0.0015 tolerance).
The desktop drizzle-default regression test passes.

## Real alignment check

Real files were read from the existing HDR+ archive, with the last frame
excluded from both reconstructions. The common CFA prediction mask excludes
saturation and border support. The held-out CFA is scaled to reference
exposure using DNG shutter time and ISO; this matters particularly for 33TJ
and 6G7M, whose holdouts are 3.72× and 2.57× brighter by exposure metadata.
The reference and HR crop are identical between methods.

| Series | Retained before → after | CFA PSNR bicubic / before / after | Green edge MTF50 before → after |
| --- | ---: | ---: | ---: |
| 0919 | 7 → 7 | 31.43 / 34.38 / 34.38 | 0.320 → 0.320 |
| 0382 | 7 → 7 | 40.44 / 41.45 / 41.45 | 0.338 → 0.338 |
| 33TJ | 9 → 9 | 52.64 / 56.72 / 56.66 | 0.348 → 0.339 |
| 6G7M | 9 → 9 | 19.97 / 20.11 / 20.11 | 0.131 → 0.131 |

0919, 0382 and 6G7M before/after linear outputs are byte-identical. On 33TJ
the after result loses 0.06 dB and 0.008 cycles/LR pixel, and estimated
flat-region noise increases from `0.000204` to `0.000213`. The overshoot
statistic, measured relative to the same bicubic local plateau, is zero
for all eight burst outputs. These real crops show no verified new quality
gain. Panels are local only, under `raw-sr-400-results/registration/`.

## Read-only review of the 2× solver decision

The memory entry `2026-11-24-raw-sr-master-fb08095-f8931c0` confirms the
user's November 24 choice: `fusion=auto` meant MAP when CUDA **and** the
memory gate pass; otherwise demosaic drizzle. The later Tauri migration
uses one-step drizzle regardless of wgpu adapters. The two policies differ
on CUDA-eligible requests. The present change does not modify solver
policy or imply that a wgpu adapter is equivalent to CUDA eligibility.

The separate solver panels use the same centered 96×96 LR crop for every
method within each burst. A pose fitted in the larger registration ROI is
conjugated into that crop. Python MAP was explicitly forced to CPU; CuPy
is absent, so these are not comparisons against the production CUDA route.
The Rust MAP variant is the existing CPU path with no supplied PSF. The
two paths can keep different frames (0919: Rust 5, Python 7), so image RMSE
includes registration and filtering differences as well as reconstruction.

| Series | Bicubic CFA PSNR | Rust Drizzle+IBP | Rust MAP | Python CPU MAP | Rust/Python MAP linear RGB RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0919 | 26.79 | 26.88 | 31.80 | 33.07 | 0.06664 |
| 0382 | 33.52 | 34.21 | 38.58 | 38.14 | 0.01933 |
| 33TJ | 52.86 | 56.66 | 55.41 | 55.72 | 0.00219 |
| 6G7M | — | — | — | — | 0.01077 |

6G7M had only 3,663 supported unsaturated sites in the solver crop, below
the 4,608 minimum, so no held-out score is reported. Its panel is available.
No solver crop had a validated slanted edge under the edge-selection rule;
the edge figures above come from the larger registration crops. Rust MAP
has higher CFA PSNR than Rust drizzle on two scored crops and lower on
one. Against CPU Python MAP it ranges from −1.27 to +0.45 dB on those
three crops; the images are not interchangeable. The local panels are
under `raw-sr-400-results/map-calibrated/`. The solver decision remains open.

## MAP divergence found and fixed (#404)

The numbers above predate this section. `scripts/compare_map_stages.py` runs
the Rust and Python solvers on the same frames, poses and crop. Demosaic
input, CFA model, initial image and frame weights did not explain the visible
artifacts; three solver stages did:

1. **Step size.** The Rust MAP step ignored the curvature of its own prior, so
   it was unstable and produced the checkerboard and the border band. The
   diagonal now includes `prior_curvature`; the border needs no special case.
2. **Colour space.** Rust regularized and bounded the image in camera RGB,
   Python in linear RGB. Running Python's prior in camera RGB reproduced the
   Rust chroma noise. The Rust solver now works in linear sRGB and applies the
   camera matrix inside the measurement model.
3. **Blur and smoothing strength.** Both were fixed constants. They are now
   chosen per burst by predicting held-out Bayer cells inside the richest
   192×192 LR window. A burst without enough held-out samples keeps the defaults.

CPU and wgpu use the same equations. On the four bursts their maximum
difference was `5.8e-5`, with the wgpu run on an NVIDIA GeForce RTX 3050 Laptop
GPU (Vulkan), as reported by the engine.

Values are held-out CFA PSNR and, for the artifact measures of
`scripts/map_artifacts.py`, 1000 times the raw value. Lower artifacts are better.

| Series | Drizzle PSNR | MAP before | MAP after | Chroma noise before → after (Drizzle) | Border before → after (Drizzle) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0919 | 34.38 | 36.75 | 37.19 | 117 → 7.83 (2.81) | 58.4 → 1.20 (1.31) |
| 0382 | 41.14 | 43.89 | 43.93 | 3.89 → 1.59 (0.79) | 23.1 → 1.23 (1.61) |
| 33TJ | 56.66 | 55.28 | 56.01 | 2.05 → 0.64 (0.87) | 53.1 → 0.06 (0.29) |
| 6G7M | 31.77 | 31.29 | 31.50 | 11.17 → 5.47 (3.78) | 70.9 → 1.71 (2.19) |

MAP still trails Drizzle on held-out PSNR for 33TJ (−0.65 dB) and 6G7M
(−0.27 dB), and has more chroma noise than Drizzle on three of four bursts.

On synthetic scenes not used while choosing the method (`spiral`, `weave`,
`smooth`, `flat` with different noise and frame counts), MAP exceeded Drizzle in
all 12 runs, by 0.7 to 11.1 dB. On the low-noise 12-frame edge its overshoot is
6.9% without lens blur and 5.7% with it, down from about 15% without lens blur
before the held-out choice.

### Fine saturated colour (#406)

The `colour` scene had fallen from 33.68 dB to 22.28 dB with lens blur
(Drizzle 23.36 dB). Two causes were separated by supplying the true poses:

- The chroma prior relaxed only across luma edges, so fine colour at nearly
  constant luma was smoothed away. Its edge weight now also uses the red-green
  and blue-green differences of the initial image, but only the part above three
  times the existing luma edge scale. Below that they are treated as noise.
- Registration fails on this scene because its green channel has little
  texture: corner errors reach 1.6 px without lens blur and 0.9 px with it.
  This is unchanged and limits the scene without lens blur.

| `colour` scene | Drizzle | MAP before | MAP after |
| --- | ---: | ---: | ---: |
| lens blur, 12 frames | 23.36 | 22.28 | 24.27 |
| lens blur, 9 noisier frames | 23.14 | 22.17 | 23.01 |
| no lens blur, 12 frames | 21.76 | 20.79 | 20.73 |
| no lens blur, 9 noisier frames | 24.10 | 22.68 | 22.91 |

PSNR and artifact measures of the four real bursts were unchanged at the
reported precision. The threshold was chosen using `weave`, `smooth` and `flat`,
so a second set with a new seed, noise levels and frame counts was run
afterwards: outside `colour`, the largest loss in its 14 runs was 0.02 dB.

Rejected alternatives: the same weight without a threshold reached 25.57 dB but
lost up to 1.7 dB on `weave` and 1.2 dB on `flat`; choosing the chroma strength
by held-out prediction raised 0919 chroma noise from 7.0 to 13.9. Recovering
the remaining loss needs registration that also uses red and blue texture.

Deliberate differences from Python: the chroma edge weight above, a curvature-bounded diagonal step instead
of its step rule, no `lens_sigma` input, and the two-parameter held-out choice
above instead of Python's `tune`.

### Red and blue texture in registration (#408)

Registration used only the green channel. When green has little texture in one
direction, the pose is weak there even if red or blue has a clear pattern. Rust
now checks the reference mosaic: for each CFA colour it sums squared same-site
differences, divided by that site's noise, into a 2x2 positional-information
matrix. If red plus blue carry more than twice the information of green in some
direction, every pose is refined on the raw samples of all three colours,
starting from the green pose. A neutral scene gives a ratio near 1. This check
and refinement do not exist in Python and are a deliberate departure.

The ratio is 3.05 to 22.4 on the colour scene, except at the strongest noise
(300 electrons), where it is 1.4 to 1.5 and the green pose is kept. It is 0.91 to
1.19 on every other synthetic scene, 0.26 to 1.47 on five crops of each real
series, and 1.76 on the Python parity burst. All of those keep the previous
path; the measured ones gave identical scores.

PSNR in dB before and after, over all channels in camera space:

| Colour scene | Drizzle | MAP | Median worst-corner error, px |
| --- | --- | --- | --- |
| No lens, 12 frames | 21.70 -> 24.54 | 20.72 -> 24.96 | 0.81 -> 0.21 |
| No lens, 9 frames, noisy | 24.07 -> 23.90 | 22.90 -> 23.09 | 0.22 -> 0.29 |
| Lens, 12 frames | 23.34 -> 23.97 | 24.25 -> 24.42 | 0.34 -> 0.18 |
| Lens, 9 frames, noisy | 23.11 -> 23.50 | 22.97 -> 23.14 | 0.39 -> 0.27 |

Eight further colour bursts with other seeds, noise and frame counts, not used
while designing this, changed by -0.50 to +2.82 dB for Drizzle and -0.08 to
+3.39 dB for MAP. Drizzle gained on six and lost on two; MAP gained on seven and
lost on one. The losses come from bursts whose green pose was already good. The
refined pose has an error floor of roughly 0.2 to 0.4 px, because the reference
image it is compared with is itself demosaiced.

Held-out MAP PSNR on the four real series is unchanged (0919 37.19, 0382 43.93,
33TJ 56.01, 6G7M 31.50), and CPU and GPU still differ by at most `4.2e-7`.

Rejected alternatives: registering on fixed colour mixtures helped some scenes
and hurt others. Refining every burst lost 0.13 dB on 33TJ and 1.3 to 2.1 dB on
the periodic weave scene. Choosing by leave-one-frame-out prediction error did
not prevent the weave loss.

### Colour smoothing chosen from held-out samples (#417)

The single-frame quality test failed because of the MAP settings, not because
the burst lacked information. On that scene, away from the border:

| Cause checked | Finding |
| --- | --- |
| Pose error | None: with exact poses MAP scored 45.90 dB, with estimated ones 45.96 dB |
| Information in the frames | A plain local quadratic fit of the raw samples with exact poses reached 53.4 dB from four frames and at most 48.3 dB from one |
| Point samples instead of pixel areas | Small: 46.0 dB against 45.8 dB |
| Unequal black levels in the reference scale | Moves single-frame bicubic by 1.3 dB and MAP by 0.06 dB; not the cause |
| Colour smoothing | Main cause: a tenth of the fixed weight gave 47.4 dB, and 51.2 dB together with no assumed lens blur |

MAP already tuned lens blur and luma smoothing on held-out raw samples. It now
also tries weaker colour smoothing and stronger checkerboard damping. It leaves
the fixed weights only when the held-out error drops by more than 10 % and by
more than three standard errors. Python keeps fixed weights, so this is a
deliberate departure.

| Scene, MAP PSNR in dB | Before | After |
| --- | --- | --- |
| Quality-test scene, pixel-area samples | 45.83 | 49.82 |
| Two random scenes not used for the design | 40.78, 43.02 | 44.14, 46.99 |
| Colour, no lens, 12 and 9 frames | 24.99, 23.09 | 29.90, 26.76 |
| Colour, lens, 12 and 9 frames | 24.45, 23.15 | 28.59, 25.94 |
| Star, 12 frames | 40.48 | 41.22 |
| 0919, held-out frame | 37.19 | 37.39 |

0382, 33TJ and 6G7M are unchanged, as are the edge, smooth, texture, weave and
spiral scenes. One noisy flat scene lost 0.08 dB. On 0919 the high-frequency
colour variation rose from 7.0e-3 to 10.4e-3; the held-out score improved, but
part of that may be noise. The first version, without the 10 % rule, lost 0.36 dB
on 6G7M and 2.9 dB on weave and was rejected. CPU and GPU differ by at most
`4.8e-7`.

### Faster template search (#417)

When phase correlation is weak, registration searches for a central template in
the whole frame. The search summed every pixel for every offset; it now uses an
FFT and running sums. The unit test compares it with the direct sum to `1e-8`.
On the synthetic four-frame colour burst the whole run fell from 23.6 s to 2.9 s
at 512x512, and from over 120 s to 4.6 s at 1000x800.

### Blind visual reading

One external vision model read unlabelled, shuffled crops of Drizzle, Rust CPU
MAP, Rust GPU MAP and Python CPU MAP in two rounds. Drizzle was never ranked
first, and Rust CPU MAP ranked above it in all eight comparisons. No
checkerboard, coloured speckle or smearing was attributed to Rust MAP on 0919.
Python MAP was marked down for a colour cast that is measurable: its channel
means differ from Drizzle by up to 27% on 33TJ, against 0.3% for Rust.

The reader failed the twin control: it treated two identical images as
different in both rounds, and twice ranked the CPU and GPU images far apart
although they differ by at most one 8-bit level. Only the large, repeated gap
to Drizzle is usable; the order among MAP variants is not. This is one
model's reading, not a user preference. The user later approved automatic 2×
MAP on a hardware GPU (#406).
