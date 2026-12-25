"""Real bursts: drizzle vs one-pass MAP (wp13) vs two-pass MAP (precise).

Truth-free check: the middle frame is left out, every method reconstructs from
the rest, and each result has to predict the Bayer samples of the frame nobody
used. Each result gets its own best lens blur (scanned) and its own sub-pixel
registration of the held frame, so neither a fixed PSF nor a fixed pose favours
one of them; saturated samples do not count.

``dMSE`` counts everything (a moving subject included: a method that shows it
once, sharply, at the reference's place is punished for it); ``chi2`` caps each
sample at 5 sigma and is the fairer number for such scenes. Scenes with strong
parallax cannot be scored this way at all: no single pose fits the held frame.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from raw_sr.core import superres as S  # noqa: E402
from raw_sr.core.gpu import gpu_available  # noqa: E402
from raw_sr.core.map_precise import (_Engine, _gradients, _hr_matrix,  # noqa: E402
                                     dominant_pose, register_frame)
from raw_sr.core.map_sr import (build_psf_kernels_rgb, estimate_colour_matrix,  # noqa: E402
                                estimate_poisson_gaussian_noise)
from raw_sr.core.robust_register import register_burst  # noqa: E402
from scripts.eval_wp13 import BURSTS  # noqa: E402

METHODS = {
    "drizzle": dict(fusion="demosaic_drizzle"),
    "wp13": dict(fusion="map", map_mode="wp13"),
    "precise": dict(fusion="map", map_mode="precise"),
}


def score(hr, held, C, W0, ratio, gpu):
    """(mse, chi2, lens sigma) of the best prediction of ``held`` from ``hr``."""
    y = held.mosaic
    sat = (np.zeros(y.shape, bool) if held.saturated is None else
           cv2.dilate(held.saturated.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    eng = _Engine(gpu, held.pattern, y.shape, hr.shape[:2])
    xp = eng.xp
    a, b, s = estimate_poisson_gaussian_noise(y, held.pattern)
    yg, satg = xp.asarray(y), xp.asarray(sat)
    inner = xp.zeros(y.shape, bool)
    inner[24:-24, 24:-24] = True
    best = None
    for lens in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
        z = eng.blur_cam(hr, build_psf_kernels_rgb(ratio, lens_sigma_lr=lens,
                                                   compensate_warp=True), C)
        zx, zy = _gradients(xp, z, ratio)
        f, _ = eng.sampler(_hr_matrix(W0, ratio))
        sg = xp.sqrt(xp.maximum(a + b * xp.clip(f(z), 0, 1), s * s * 0.25)).astype(xp.float32)
        q = register_frame(eng, z, zx, zy, yg, W0, ratio, sg, satg)
        f, valid = eng.sampler(_hr_matrix(q["W"], ratio))
        use = valid & inner & ~satg
        r = (q["gain"] * f(z) + q["offset"] - yg)[use]
        got = (float((r ** 2).mean()), float(xp.minimum((r / sg[use]) ** 2, 25).mean()), lens)
        if best is None or got[1] < best[1]:
            best = got
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bursts", nargs="+", choices=list(BURSTS))
    ap.add_argument("--roi", type=int, default=512)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--max-frames", type=int, default=9)
    a = ap.parse_args()
    gpu = gpu_available()
    for name in a.bursts:
        d, (rx, ry), _, _ = BURSTS[name]
        files = sorted(glob.glob(d + "/*.dng") + glob.glob(d + "/*.DNG"))[:a.max_frames]
        off = max(1024 - a.roi, 0) // 2
        roi = ((rx + off) // 2 * 2, (ry + off) // 2 * 2, a.roi, a.roi)
        fr = [S.load_raw_linear(f, roi=roi) for f in files]
        held = fr.pop(len(fr) // 2)
        C, _ = estimate_colour_matrix(fr[0].rgb, fr[0].mosaic, fr[0].pattern)
        dx, dy = S.estimate_translation(fr[0].green, held.green)
        W0 = register_burst(fr[0].green, [held.green], [(-dx, -dy)], gpu)[0]
        W0 = dominant_pose(fr[0].mosaic, held.mosaic, W0, estimate_poisson_gaussian_noise(
            fr[0].mosaic, fr[0].pattern), fr[0].pattern)
        base = None
        for m in a.methods.split(","):
            t = time.time()
            r = S.SuperResolution(ratio=a.ratio, blur_threshold_ratio=0.0,
                                  **METHODS[m]).run(fr, reference_index=0)
            t = time.time() - t
            g = score(r.hr, held, C, W0, a.ratio, gpu)
            base = base or g
            x = r.metrics
            print(f"{name:13s} {a.ratio:g}x {m:8s} dMSE {10 * np.log10(base[0] / g[0]):+.2f} dB  "
                  f"chi2 {g[1]:.3f}  lens {g[2]}  {t:.0f}s  "
                  f"psf {x.get('cfa_kr_psf_sigma_rgb')}  rejected {x.get('cfa_kr_rejected_fraction')}",
                  flush=True)


if __name__ == "__main__":
    main()
