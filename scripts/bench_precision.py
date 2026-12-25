"""Precision benchmark: registration error and MAP quality against ground truth.

Independent of the solver's own model on purpose: the scene is rendered at 4x
LR with a Moffat lens PSF (the solver assumes a Gaussian), box pixel
integration and Lanczos sampling, then warped by hand-held homographies and
sampled as a noisy Bayer mosaic. Every case is reconstructed twice, with the
estimated and with the exact transforms ("oracle"): the PSNR difference is what
better registration could still buy.

    venv/bin/python scripts/bench_precision.py --cases natural,stars
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from raw_sr.core import superres as S  # noqa: E402

OS = 4            # scene samples per LR pixel
RGGB = np.array([[0, 1], [3, 2]], dtype=np.int8)


def moffat(fwhm_lr: float, beta: float = 3.0) -> np.ndarray:
    fw = fwhm_lr * OS
    a = fw / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    r = int(np.ceil(4 * fw)) | 1
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    k = (1.0 + (x * x + y * y) / (a * a)) ** (-beta)
    return (k / k.sum()).astype(np.float32)


def natural_scene(n_hi: int, seed: int) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(ROOT, "test_data", "*.dng")))
    if not files:
        raise SystemExit("natural scene needs test_data/*.dng")
    pos = [(1300, 1100), (400, 1300), (1700, 900)][seed % 3]
    f = S.load_raw_linear(files[2], roi=(pos[0], pos[1], 2 * n_hi, min(2 * n_hi, 3000 - pos[1])))
    im = cv2.resize(f.rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    if im.shape[0] < n_hi:
        im = cv2.copyMakeBorder(im, 0, n_hi - im.shape[0], 0, 0, cv2.BORDER_REFLECT)
    im = im[:n_hi, :n_hi]
    return np.clip(im * (0.6 / np.percentile(im, 99)), 0, 0.95).astype(np.float32)


def star_scene(n_hi: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 100)
    im = np.full((n_hi, n_hi, 3), 0.02, np.float32)
    g = cv2.GaussianBlur(rng.random((n_hi, n_hi)).astype(np.float32), (0, 0), n_hi / 12)
    im += 0.03 * ((g - g.min()) / np.ptp(g))[..., None]
    n = int(350 * (n_hi / 1400) ** 2)
    flux = np.minimum(0.25 * (rng.pareto(1.3, n) + 1) * OS * OS, 25 * OS * OS)
    for (x, y), fl in zip(rng.uniform(6, n_hi - 7, (n, 2)), flux):
        c = rng.uniform(0.7, 1.0, 3)
        x0, y0 = int(x), int(y)
        fx, fy = x - x0, y - y0
        for dy, dx, w in ((0, 0, (1-fx)*(1-fy)), (0, 1, fx*(1-fy)), (1, 0, (1-fx)*fy), (1, 1, fx*fy)):
            im[y0 + dy, x0 + dx] += (fl * w * c).astype(np.float32)
    return im


def simulate(kind: str, lr: int = 320, n: int = 9, seed: int = 0, fwhm: float = 1.3,
             full_well: float = 4000.0, read: float = 3.0, local: float = 0.0,
             rot_deg: float = 0.6, trans: float = 6.0, moving: bool = False):
    """Return frames, exact ref->mov transforms, 2x ground truth."""
    pad = 24
    n_hi = (lr + 2 * pad) * OS
    scene = (star_scene if kind == "stars" else natural_scene)(n_hi, seed)
    img = cv2.filter2D(scene, -1, moffat(fwhm), borderType=cv2.BORDER_REFLECT)
    b = np.array([0.5] + [1.0] * (OS - 1) + [0.5], np.float32) / OS   # centred box, 1 LR px wide
    img = cv2.sepFilter2D(img, -1, b, b, borderType=cv2.BORDER_REFLECT)
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(lr, dtype=np.float64), np.arange(lr, dtype=np.float64))
    c = (lr - 1) / 2
    frames, Ws = [], []
    for k in range(n):
        if k == 0:
            W = np.eye(3)
        else:
            a = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
            s = 1 + rng.uniform(-1e-3, 1e-3)
            t = rng.uniform(-trans, trans, 2)
            A = np.array([[s*np.cos(a), -s*np.sin(a), 0], [s*np.sin(a), s*np.cos(a), 0],
                          [rng.uniform(-4e-6, 4e-6), rng.uniform(-4e-6, 4e-6), 1]])
            T = np.array([[1, 0, c], [0, 1, c], [0, 0, 1.0]])
            W = T @ np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1.0]]) @ A @ np.linalg.inv(T)
            W /= W[2, 2]
        Wi = np.linalg.inv(W)
        d = Wi[2, 0]*xs + Wi[2, 1]*ys + Wi[2, 2]
        rx = (Wi[0, 0]*xs + Wi[0, 1]*ys + Wi[0, 2]) / d
        ry = (Wi[1, 0]*xs + Wi[1, 1]*ys + Wi[1, 2]) / d
        if local and k:
            ph = rng.uniform(0, 2*np.pi, 4)
            rx = rx + local*np.sin(2*np.pi*ry/(0.8*lr) + ph[0])*np.cos(2*np.pi*rx/(1.1*lr) + ph[1])
            ry = ry + local*np.sin(2*np.pi*rx/(0.9*lr) + ph[2])*np.cos(2*np.pi*ry/(1.2*lr) + ph[3])
        mx = ((rx + pad + 0.5)*OS - 0.5).astype(np.float32)
        my = ((ry + pad + 0.5)*OS - 0.5).astype(np.float32)
        rgb = cv2.remap(img, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        if moving:                       # a textured subject crossing the scene
            x0, y0 = int(lr*0.35 + 9*k), int(lr*0.4)
            tex = 0.5 + 0.3*np.sin(np.arange(44)*0.9)[None, :, None] * np.array([1, .8, .5])
            rgb[y0:y0+44, x0:x0+44] = tex.astype(np.float32)
            tex0 = tex
            if k == 3:                   # satellite trail in one frame
                cv2.line(rgb, (0, 30), (lr, 80), (0.9, 0.9, 0.9), 2, cv2.LINE_AA)
            hot = rng.integers(0, lr, (40, 2))
            rgb[hot[:, 0], hot[:, 1]] = 0.9
        mos = np.empty((lr, lr), np.float32)
        for r in range(2):
            for q in range(2):
                ch = {0: 0, 1: 1, 2: 2, 3: 1}[int(RGGB[r, q])]
                mos[r::2, q::2] = rgb[r::2, q::2, ch]
        mos = (rng.poisson(np.clip(mos, 0, 1)*full_well) + rng.normal(0, read, mos.shape)) / full_well
        mos = np.clip(mos, 0, 1).astype(np.float32)
        dem = cv2.cvtColor((mos*65535 + 0.5).astype(np.uint16), cv2.COLOR_BayerBG2RGB_EA)
        dem = dem.astype(np.float32) / 65535
        frames.append(S.RawFrame(name=str(k), rgb=dem, green=dem[..., 1].copy(), mosaic=mos, pattern=RGGB,
                                 saturated=(mos >= 0.999) if (mos >= 0.999).any() else None))
        Ws.append(W)
    p = pad * OS
    gt = scene[p:p + lr*OS, p:p + lr*OS]
    if moving:                # truth shows the subject where the reference frame has it
        x0, y0 = (int(lr*0.35))*OS, int(lr*0.4)*OS
        gt = gt.copy()
        gt[y0:y0+44*OS, x0:x0+44*OS] = np.repeat(tex0, OS, 1).astype(np.float32)
    if kind == "stars":       # points have no finite-pixel truth: compare at a 1.2 HR px core
        gt = cv2.GaussianBlur(gt, (0, 0), 1.2 * OS / 2)
    gt = cv2.resize(gt, (2*lr, 2*lr), interpolation=cv2.INTER_AREA)
    return frames, Ws, np.clip(gt, 0, 1)


def reg_error(W, Wt, lr):
    g = np.linspace(8, lr - 9, 9)
    p = np.stack([*[a.ravel() for a in np.meshgrid(g, g)], np.ones(81)])
    a, b = W @ p, Wt @ p
    return float(np.sqrt(np.mean(np.sum((a[:2]/a[2] - b[:2]/b[2])**2, 0))))


def psnr(a, b, m=24):
    return float(-10*np.log10(np.mean((a[m:-m, m:-m] - b[m:-m, m:-m])**2)))


def oracle_run(frames, Ws, **kw):
    orig = S._register_frame
    it = iter(Ws)          # serial, every frame kept: called once per frame, in order

    def fake(*a, **k):
        W = next(it)
        return 0.0, 0.0, W, 1.0, 0.0
    S._register_frame = fake
    try:
        return S.SuperResolution(ratio=2.0, max_exposure_ratio=None, registration_workers=1, registration_engine="ecc",
                                 blur_threshold_ratio=0.0, **kw).run(frames, reference_index=0)
    finally:
        S._register_frame = orig


CASES = {
    "natural": dict(kind="natural"),
    "natural_noisy": dict(kind="natural", full_well=400.0, read=4.0),
    "natural_local": dict(kind="natural", local=0.5),
    "moving": dict(kind="natural", moving=True),
    "stars": dict(kind="stars"),
    "stars_rot": dict(kind="stars", rot_deg=3.0, trans=15.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--fusion", default="auto")
    ap.add_argument("--kw", default="{}", help="JSON SuperResolution kwargs")
    ap.add_argument("--json")
    a = ap.parse_args()
    kw = dict(fusion=a.fusion, **json.loads(a.kw))
    out = []
    for name in a.cases.split(","):
        for seed in range(a.seeds):
            fr, Ws, gt = simulate(seed=seed, **CASES[name])
            t = time.perf_counter()
            r = S.SuperResolution(ratio=2.0, max_exposure_ratio=None, blur_threshold_ratio=0.0,
                                  **kw).run(fr, reference_index=0)
            dt = time.perf_counter() - t
            o = oracle_run(fr, Ws, **kw)
            errs = [reg_error(np.asarray(W, float), Ws[i], fr[0].green.shape[0])
                    for i, W in zip(r.kept_indices, r.transforms) if i]
            row = dict(case=name, seed=seed, used=r.used_frames, reg_rms=float(np.mean(errs)) if errs else None,
                       reg_max=max(errs) if errs else None, psnr=psnr(r.hr, gt), psnr_oracle=psnr(o.hr, gt),
                       psnr_bicubic=psnr(cv2.resize(fr[0].rgb, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), gt),
                       fusion=r.metrics["fusion"], engine=r.metrics.get("opencl_scatter"), sec=dt,
                       **{k: r.metrics.get("cfa_kr_" + k) for k in ("refine_max_px", "local_frames", "rejected_fraction", "risk_fraction", "rms_u_final", "psf_sigma_rgb", "cv_luma_scale", "seconds")})
            out.append(row)
            print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
