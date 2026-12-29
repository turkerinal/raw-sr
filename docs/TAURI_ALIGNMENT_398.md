# Fine-pattern alignment and real RAW check

Baseline: `07b7208`. The synthetic driver
`scripts/measure_burst_quality.py` accepts `--binary`, `--holdout`, and
`--alignment`. Build `quality_burst` against each engine revision and run
with the same Python environment, seeds and inputs. The per-frame output
for star, texture and held-out spiral cases is in
[`TAURI_ALIGNMENT_FRAMES.csv`](TAURI_ALIGNMENT_FRAMES.csv).

## Diagnosis

- **Star, four frames:** the three moving inputs have 2.08–4.30 LR px of
  seed error and ECC leaves those poses unchanged. Overlap remains
  0.93–0.95, but ZNCC is −0.09 to −0.02, below the existing 0.20 gate.
  With known shifts, Python's independently evaluated ZNCC is 0.67–0.73.
  The immediate rejection is correct; its cause is the registration
  seed, not an overly strict threshold. A radial pattern has different
  local periods, so these shifts cannot all be called one-period misses.
- **Texture, 12 low-noise frames:** frames 3, 8 and 10 have seed errors
  17.35, 38.14 and 9.09 px and survive the gate at ZNCC 0.71, 0.55 and
  0.42. At the true poses their ZNCC is 0.17, 0.11 and 0.09. Here aliasing
  and repeated structure can make the wrong branch score higher; simply
  raising or lowering the gate cannot distinguish a correct pose.
  A secondary issue is ECC amplifying smaller errors: frame 5 goes from
  a 1.46 px seed error to 8.77 px maximum corner error.

The earlier Opus recommendation to reuse `precise_map::Fit` was validated
only for same-seed, single-plane refinement. Tested here as a fit on heavily
blurred planes, it did not recover the four-frame star and worsened some
texture results. Unrestricted local replacement and rejecting the distant
low-band conflicts also degraded texture PSNR/SSIM. Those experiments were
discarded. SIFT/MAGSAC and the Python candidate-selection port are still
open. Previous ECC border and convergence-order changes are untouched.

## Retained change and validation

Rust homography registration now tests a small translation candidate on
high-frequency-dominated reference planes. A bounded search combines
interior ZNCC on Gaussian-smoothed and full-band green. A candidate must
beat the original fit with corroboration on both bands and cannot win at
the search boundary. Accepted candidates still go through the unchanged
full-resolution ZNCC and overlap gates. This is an intentional extra
candidate relative to Python ECC. No fixtures or Python tolerances changed.

| Scene and condition | Retained before → after | PSNR before → after | SSIM before → after |
| --- | ---: | ---: | ---: |
| Star, low noise, 12 | 3 → 6 | 23.93 → 27.53 | 0.583 → 0.759 |
| Colour, high noise, 4 | 3 → 4 | 20.87 → 21.33 | 0.964 → 0.968 |
| Colour, high noise, 12 | 11 → 12 | 20.94 → 21.57 | 0.985 → 0.989 |
| Held-out spiral, seed 1409 | 12 → 12 | 32.21 → 32.21 | 0.902 → 0.902 |
| Held-out spiral, seed 2603 | 12 → 12 | 32.34 → 32.34 | 0.902 → 0.902 |

The newly kept star frames (4, 5 and 9) have 0.25, 0.15 and 0.24 LR px
maximum corner error versus 4.59, 3.20 and 3.65 px before. A retained false
lock on frame 11 drops from 1.69 to 0.33 px. The four-frame star, other star
noise/count cases, and the texture cases are unchanged; the large texture
false matches remain open. Smooth, edge and flat controls are unchanged.
The independent spiral used a new angular pattern, irregular offsets and
noise seeds; it demonstrates no observed regression but did not exercise
the recovery. An independent unit test explicitly starts one period away
and checks recovery to within 0.2 px and preservation of the correct pose.

Engine tests: 15 passed. Python parity fixture suite: 16 passed, the same
end-to-end case failed at maximum linear RGB difference 0.03471 versus
0.0015. The registration change leaves that discrepancy unchanged.

## Real RAW evaluation

`scripts/compare_raw_alignment.py` uses the read-only HDR+ 0919 and 0382
series and `real_alignment` binaries linked against each Rust engine.
The last exposure (`payload_N007.dng`) is excluded from both reconstructions.
All comparisons share frame 0, the same ROI, an independently estimated
held-out pose, CFA color conversion and support/saturation masks. The
held-out score predicts the excluded frame's measured Bayer values; no
ground-truth HR claim is made. Scores depend on the held-out alignment
and camera model. The real edge and flat patches were selected from the
shared bicubic reference. The overshoot metric uses its local plateaus.

| Burst | Method | Held-out CFA PSNR | Green edge MTF50 (cycles/LR px) | Edge overshoot | Flat green noise |
| --- | --- | ---: | ---: | ---: | ---: |
| 0919 | Bicubic | 31.43 | 0.292 | 0% | 0.000152 |
| 0919 | Before and after | 34.38 | 0.320 | 0% | 0.000582 |
| 0382 | Bicubic | 40.44 | 0.542 | 0% | 0.000088 |
| 0382 | Before and after | 41.45 | 0.338 | 0% | 0.000304 |

Each run retains 7/7 inputs. Before and after images are byte-identical in
these ROIs, so the real series do not demonstrate a benefit of the new
candidate. Both bursts have better CFA prediction than bicubic but more
measured flat-region variation; 0382 also has lower MTF50. These numbers
do not decide visual preference. The side-by-side panels use the same crop
and display curve and are stored only in the local results directory.

Next, compare alternative seeds on independently captured highly repetitive
bursts and validate against measured poses or frame-pair consistency. Keep
direct-CFA reconstruction as a separate experiment. No new model
consultation was needed for this change.
