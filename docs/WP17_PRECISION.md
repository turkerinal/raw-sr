# WP17: precise registration and MAP (`map_mode="precise"`, 2026-12)

This is the default since WP17. `map_mode="wp13"` still gives the previous
solver, and `fusion="demosaic_drizzle"` the classical path.

## What changed

**Registration** (`raw_sr/core/robust_register.py`, used by the default path)

- Feature, star and phase-correlation candidates are each refined on the green
  pixels and compared by one robust misfit that also fits gain and offset. The
  best refined candidate wins, not the best starting guess.
- A pixel that spikes at the same *sensor* position in most frames is a hot
  pixel and is repaired before matching. Stars move across the sensor, so their
  cores are left alone.
- A low correlation (< 0.7) triggers a second opinion from ECC, judged by the
  same misfit.

**MAP solve** (`raw_sr/core/map_precise.py`)

1. Where a frame's homography visibly misfits, look for the one most textured
   blocks agree on (`dominant_pose`). Without it, drifting clouds pulled the pose
   of one burst into a compromise that left the horizon up to 1.7 px off.
2. Solve once, re-register every frame against that solution through the forward
   model (Bayer sites, PSF), and solve again. Local deformation and dense,
   forward-backward-checked flow are used only in the areas that do not follow
   the homography; everything else keeps the exact pose.
3. Pixels that disagree with the model (motion, occlusion, reflections) are
   rejected per frame. Where too few frames see an area, the reference decides.
4. Regularisation strength is chosen by cross-validation on the burst itself.

**GPU**: registration refinement, the forward/adjoint operators and the
optimiser's vector operations run in CUDA. The adjoint accumulates in fixed
point, so repeated runs give identical bits. `fusion="auto"` now picks MAP at
2x, 3x and 4x when a CUDA GPU is present and the region fits; fractional ratios
and machines without CUDA use drizzle. If MAP was chosen automatically and
video memory runs out, the run falls back to drizzle and says so instead of
moving to a CPU solve that takes minutes.

**EXIF orientation**: the Bayer mosaic is rotated together with the image. The
two disagreed before, which ruined MAP on portrait shots (upright vs. rotated
result: 38 dB before, 73.9 dB now).

## Measurements

RTX 3050 Laptop (4 GB). Held-out numbers: a frame not used in the fusion is
predicted from the result; the figure is the improvement in squared error over
drizzle, in dB. Each method is scored with its own best lens width and its own
registration, saturated pixels excluded (`scripts/eval_precise.py`).

### Real bursts, 2x, ROI 512

| Burst | wp13 | precise |
|---|---|---|
| HDR+ 0382 | +1.70 | **+2.73** |
| HDR+ 0919 | +1.02 | **+1.48** |
| Pixel 4a | +0.68 | **+0.83** |
| Samsung (14 frames) | +0.07 | +0.15 |
| own9 | +0.10 | **-1.78** |

### own9 taken apart

The burst contains things that move, and the score punishes showing them once,
at the reference frame's moment, instead of averaging all positions.

| Region (LR origin) | Part | precise vs. drizzle |
|---|---|---|
| 1906,1496 | everything | -1.78 |
| 1906,1496 | without the box around the walking person (12 % of the area) | +0.04 |
| 1650,1240 | static ground, five held-out frames | -0.18 to +0.16 |
| 1650,1240 | foreground tree in the wind | worse |
| 1650,1240 | clouds, as scored | -2.6 to +1.5 |
| 1650,1240 | clouds, after removing their drift from the prediction | +0.65 to +1.24 |

So on this burst's static parts the gain is about zero: the frames are
noise-limited there. In the picture, drizzle shows the person as a dotted ghost
and precise shows them once and clean.

### 3x and 4x, ROI 384, precise vs. drizzle

| Burst | 3x | 4x |
|---|---|---|
| HDR+ 0382 | +2.26 | +2.15 |
| HDR+ 0919 | +2.55 | +2.48 |
| Pixel 4a | +1.05 | +0.99 |
| Samsung | -0.01 | -0.03 |

### Synthetic scenes with known truth, PSNR in dB (two noise seeds)

| Scene | before | precise |
|---|---|---|
| natural | 34.83 / 34.53 | 35.63 / 36.04 |
| natural, noisy | 34.51 / 34.45 | 34.98 / **33.35** |
| local deformation | 34.17 / 34.02 | 36.22 / 36.67 |
| moving object | 21.8 / 21.3 | 33.43 / 34.13 |
| star field | 41.65 / 42.09 | 47.50 / 51.12 |
| star field, rotating | 41.74 / 42.24 | 48.06 / 51.06 |

Registration error against the truth is 0.005-0.026 px, except in the local
deformation scene (0.16-0.21 px), where one homography cannot describe the true
motion and the local field takes over. The synthetic data uses the same kind of
forward model as the solver, which flatters it; the real bursts are the better
evidence.

## Where it is not better

- **own9**: no measurable gain on static parts and a clearly lower raw score
  because of moving content (table above).
- **Noisy synthetic scene**: one of two seeds is 1.1 dB worse than before.
- **Samsung burst**: practically no gain at any ratio.
- **Time**: about 10 s for a 512 px region and 40 s for 1024 px (9 frames, 2x);
  drizzle needs about 8.5 s for the latter.
- **Not tiled**: above 3072 x 3072 output pixels x 9 frames, drizzle is used.
