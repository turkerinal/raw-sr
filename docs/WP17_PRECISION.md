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
5. A pattern whose period is exactly one sensor pixel averages to zero inside
   every pixel, so no frame can see it and cross-validation cannot judge it. It
   is penalised directly (`blind_weight`).
6. Moiré differs from frame to frame just as motion does. The two green sites of
   the Bayer pattern tell them apart: they disagree where the texture aliases
   and agree where something really moved. Aliased areas get a higher tolerance
   before a frame is rejected or a local flow is used.

Points 5 and 6 fix a defect in the first public version of this solver
(published 2026-12-25, replaced the same day): on fine louvres it drew a mesh
one sensor pixel wide and yellow/blue patches. The held-out scores did not show
it, for the reason given in point 5. The mesh amplitude in the test region went
from 76.6 to 0.9 (units of 1e-4).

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
| HDR+ 0382 | +1.70 | **+2.76** |
| HDR+ 0919 | +1.02 | **+1.56** |
| Pixel 4a | +0.68 | **+0.90** |
| Samsung (14 frames) | +0.07 | +0.15 |
| own9 | +0.10 | **-1.71** |

### own9 taken apart

(Measured before points 5 and 6 were added; the total is -1.71 now.)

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
| HDR+ 0382 | +2.30 | +2.29 |
| HDR+ 0919 | +2.50 | +2.47 |
| Pixel 4a | +1.15 | +0.99 |
| Samsung | -0.02 | -0.04 |

### Synthetic scenes with known truth, PSNR in dB (two noise seeds)

| Scene | before | precise |
|---|---|---|
| natural | 34.83 / 34.53 | 35.70 / 36.05 |
| natural, noisy | 34.51 / 34.45 | 35.16 / **33.76** |
| local deformation | 34.17 / 34.02 | 35.20 / 36.45 |
| moving object | 21.8 / 21.3 | 33.52 / 33.95 |
| star field | 41.65 / 42.09 | 48.42 / 51.81 |
| star field, rotating | 41.74 / 42.24 | 48.82 / 51.76 |

Registration error against the truth is 0.005-0.026 px, except in the local
deformation scene (0.16-0.21 px), where one homography cannot describe the true
motion and the local field takes over. The synthetic data uses the same kind of
forward model as the solver, which flatters it; the real bursts are the better
evidence.

## Where it is not better

- **own9**: no measurable gain on static parts and a clearly lower raw score
  because of moving content (table above).
- **Noisy synthetic scene**: one of two seeds is 0.7 dB worse than before.
- **Finest louvres** (HDR+ 0919): a ripple with a period of two sensor pixels
  remains, about 4 % of the line contrast. It is the residue of Bayer aliasing.
  In that burst's flat test patch the noise is higher than drizzle's (standard
  deviation 0.0025 against 0.0016; a single frame has 0.0037).
- **Local deformation scene**: cross-validation switches between two nearly
  equal smoothing settings, which moves the score by about 1 dB either way.
- **Samsung burst**: practically no gain at any ratio.
- **Time**: about 10 s for a 512 px region and 40 s for 1024 px (9 frames, 2x);
  drizzle needs about 8.5 s for the latter.
- **Not tiled**: above 3072 x 3072 output pixels x 9 frames, drizzle is used.
