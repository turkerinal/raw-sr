"""Precise MAP, robust registration and orientation: the failures they fix.

Each scene has a known truth; each assertion compares with a number the older
path measurably missed (see docs/WP17_PRECISION.md).
"""
import cv2
import numpy as np
import pytest

from raw_sr.core import gpu as gpu_mod
from raw_sr.core import map_precise as P
from raw_sr.core import map_sr as M
from raw_sr.core.robust_register import register_burst
from raw_sr.core.superres import (RawFrame, SuperResolution, orient_mosaic)

RGGB = np.array([[0, 1], [3, 2]])
needs_gpu = pytest.mark.skipif(not gpu_mod.gpu_available(), reason="needs CuPy + CUDA")


def _texture(n, seed, sigmas=((8, 1.0), (3, 0.6), (1.2, 0.35))):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n), np.float32)
    for s, a in sigmas:
        g = cv2.GaussianBlur(rng.random((n, n)).astype(np.float32), (0, 0), s)
        out += a * (g - g.mean()) / g.std()
    out = (out - out.min()) / np.ptp(out)
    return 0.1 + 0.7 * out


def _view(img, dx, dy, n):
    """n x n view of a larger image, shifted by a sub-pixel (dx, dy)."""
    off = (img.shape[0] - n) / 2.0
    A = np.float32([[1, 0, off + dx], [0, 1, off + dy]])
    return cv2.warpAffine(img, A, (n, n), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)


def _frame(name, g, noise, rng):
    rgb = np.repeat(np.clip(g + rng.normal(0, noise, g.shape), 0, 1)[..., None], 3, 2)
    rgb = rgb.astype(np.float32)
    return RawFrame(name=name, rgb=rgb, green=rgb[..., 1].copy(), mosaic=rgb[..., 1].copy(), pattern=RGGB)


# --------------------------------------------------------------------------- #
# Orientation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("flip,k", [(0, 0), (3, 2), (5, 1), (6, 3)])
def test_mosaic_is_turned_with_its_colour_pattern(flip, k):
    h, w = 6, 8
    colour = np.tile(RGGB, (h // 2, w // 2))
    value = np.arange(h * w).reshape(h, w)
    m, pat = orient_mosaic((value * 10 + colour).astype(np.float32), RGGB, flip)
    assert np.array_equal(m, np.rot90(value * 10 + colour, k))
    # the value's last digit is the colour the sample was taken with
    assert np.array_equal(m.astype(int) % 10,
                          np.tile(pat, (m.shape[0] // 2, m.shape[1] // 2)))


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #

def _shift_errors(movs, truth, ref, gpu=False):
    Ws = register_burst(ref, movs, [(0.0, 0.0)] * len(movs), gpu)
    c = np.array([ref.shape[1] / 2, ref.shape[0] / 2, 1.0])
    return [float(np.hypot(*((W @ c)[:2] / (W @ c)[2] - c[:2] + t))) for W, t in zip(Ws, truth)]


def test_bright_moving_subject_does_not_pull_the_registration():
    big, rng = _texture(320, 1), np.random.default_rng(0)
    shifts, imgs = [(0, 0), (2.3, -1.4), (-3.6, 2.2)], []
    for i, (dx, dy) in enumerate(shifts):
        g = _view(big, dx, dy, 256) * 0.5
        cv2.rectangle(g, (60 + 25 * i, 90), (120 + 25 * i, 170), 1.0, -1)
        imgs.append((g + rng.normal(0, 0.003, g.shape)).astype(np.float32))
    assert max(_shift_errors(imgs[1:], np.array(shifts[1:]), imgs[0])) < 0.05


def test_star_field_with_hot_pixels():
    rng = np.random.default_rng(2)
    stars = rng.uniform(-20, 276, (90, 2))
    flux = rng.pareto(1.5, 90) * 0.05 + 0.03
    hot = rng.integers(0, 256, (60, 2))
    yy, xx = np.mgrid[:256, :256]
    shifts, imgs = [(0, 0), (4.4, 7.7), (-6.3, 2.6)], []
    for dx, dy in shifts:
        g = np.full((256, 256), 0.02)
        for (x, y), f in zip(stars, flux):
            g += f * np.exp(-((xx - x + dx) ** 2 + (yy - y + dy) ** 2) / (2 * 1.2 ** 2))
        g = np.clip(g + rng.normal(0, 0.002, g.shape), 0, 1)
        g[hot[:, 1], hot[:, 0]] = 0.9          # fixed to the sensor, not the sky
        imgs.append(g.astype(np.float32))
    assert max(_shift_errors(imgs[1:], np.array(shifts[1:]), imgs[0])) < 0.1


# --------------------------------------------------------------------------- #
# Per-place frame selection and depth
# --------------------------------------------------------------------------- #

NOISE = (4e-6, 0.0, 2e-3)


def test_area_outside_a_frame_is_no_vote():
    # The subject is at the left edge, where shifted frames end. Filling the
    # missing part with the reference used to count as "agrees" and let border
    # samples of the wrong content through.
    big = _texture(320, 3) * 0.3
    ys, Ws = [], []
    for i, dx in enumerate((0, 5, 6, 7, 8)):
        g = _view(big, dx, 0, 256)
        g[90:170, :50] = 0.9 - 0.12 * i        # no two frames agree there
        ys.append(g.astype(np.float32))
        Ws.append(np.array([[1, 0, -dx], [0, 1, 0], [0, 0, 1.0]]))
    w, solo = P.motion_weights(ys, Ws, 0, NOISE, RGGB, (256, 256))
    assert w[0][100:160, 2:40].min() > 0.99
    for k in range(1, 5):
        assert w[k][100:160, :40].max() < 0.05, k


def _two_layers(shift_far, shift_near, n=256):
    far, near = _texture(400, 4), _texture(400, 5) * 0.4
    g = _view(far, *shift_far, n)
    x = int(round(110 - shift_near[0]))
    g[:, :x] = _view(near, *shift_near, n)[:, :x]
    return g.astype(np.float32)


def test_depth_flow_aligns_both_layers_and_ignores_one_subject():
    ref, mov = _two_layers((0, 0), (0, 0)), _two_layers((9, 3), (1, 0))
    W = np.array([[1, 0, -9.0], [0, 1, -3.0], [0, 0, 1]])          # right for "far"
    fl, area = P.depth_flow(ref, mov, W, NOISE, RGGB, ref.shape)
    assert fl is not None
    # Only the layer that leaves the homography is handed to the flow.
    assert area[40:-40, 25:80].min() > 0.95 and np.median(area[40:-40, 170:-30]) < 0.05
    d = fl.to_mov - np.stack(np.meshgrid(np.arange(256), np.arange(256)), -1)
    assert np.abs(np.median(d[40:-40, 25:80], axis=(0, 1)) - (-1, 0)).max() < 0.3
    assert np.abs(np.median(d[40:-40, 150:-30], axis=(0, 1)) - (-9, -3)).max() < 0.3

    g = _view(_texture(400, 4), 0, 0, 256).astype(np.float32)
    h = g.copy()
    h[100:150, 100:150] = 0.95                                     # 4 % of the frame
    fl, area = P.depth_flow(g, h, np.eye(3), NOISE, RGGB, g.shape)
    assert fl is None and area[110:140, 110:140].min() > 0.95 and area[:30].max() < 0.05


def test_pose_follows_the_ground_not_the_drifting_clouds():
    # Clouds fill 60 % of the picture, smooth and low in contrast, and drift.
    # A pose between both layers is what a plain pixel misfit settles for.
    n = 384
    clouds = 0.6 + 0.05 * (_texture(n + 80, 11, ((25, 1.0), (12, 0.5))) - 0.5)
    ground = _texture(n + 80, 12, ((8, 1.0), (3, 0.8)))                    # hard edges, like roofs
    ground = cv2.GaussianBlur(0.15 + 0.4 * (ground > np.median(ground)).astype(np.float32), (0, 0), 0.8)
    def shot(cloud, dx, dy):
        g = _view(ground, dx, dy, n).copy()
        g[:230 - dy] = _view(clouds, *cloud, n)[:230 - dy]
        return (g + np.random.default_rng(dx + 5).normal(0, 2e-3, g.shape)).astype(np.float32)
    ref, mov = shot((0, 0), 0, 0), shot((9, 1), 4, 2)
    true = np.array([[1, 0, -4.0], [0, 1, -2.0], [0, 0, 1]])
    start = np.array([[1, 0.015, -9.2], [0, 1, -1.8], [0, 0, 1]])   # near fits, horizon does not
    W = P.dominant_pose(ref, mov, start, NOISE, RGGB)
    pts = np.array([[40.0, 250], [340, 250], [40, 350], [340, 350]])
    assert np.hypot(*(P._apply(start, pts) - P._apply(true, pts)).T).max() > 0.8
    assert np.hypot(*(P._apply(W, pts) - P._apply(true, pts)).T).max() < 0.25
    assert P.dominant_pose(ref, mov, true, NOISE, RGGB) is true            # nothing to win


def _louvres(shift, n=256, period=2.13, slope=0.012):
    """Lines finer than the sensor resolves, box-sampled: pure moire."""
    y, x = np.mgrid[0:n, 0:n * 1.0]
    sub = [(y + o + shift + slope * x) for o in np.linspace(-0.45, 0.45, 10)]
    g = 0.4 + 0.25 * np.mean([np.sin(2 * np.pi * q / period) for q in sub], axis=0)
    return (g + np.random.default_rng(int(shift * 10)).normal(0, 2e-3, g.shape)).astype(np.float32)


def test_moire_is_not_mistaken_for_motion(monkeypatch):
    # The moire of louvres drifts between frames; taking that for depth threw
    # the other frames away exactly where they add resolution (false colours).
    ys = [_louvres(s) for s in (0.0, 0.4, 0.9, 1.3)]
    Ws = [np.array([[1, 0, 0], [0, 1, -s], [0, 0, 1.0]]) for s in (0.0, 0.4, 0.9, 1.3)]

    def area():
        return max(P.depth_flow(ys[0], y, W, NOISE, RGGB, ys[0].shape)[1].mean()
                   for y, W in zip(ys[1:], Ws[1:]))
    weights, _ = P.motion_weights(ys, Ws, 0, NOISE, RGGB, ys[0].shape)
    assert area() < 0.02
    assert min(w[20:-20, 20:-20].mean() for w in weights) > 0.95
    monkeypatch.setattr(P, "_ALIAS_GAIN", 0.0)
    assert area() > 0.5                                      # the scene is a real trap


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("ratio", [2.0, 3.0, 4.0])
def test_blind_filter_passes_only_the_pixel_period(ratio):
    f = M._blind_filter(ratio)
    k = np.arange(len(f)) - len(f) // 2
    gain = lambda period: abs(float((f * np.cos(2 * np.pi * k / period)).sum()))   # noqa: E731
    assert abs(gain(ratio) - 1.0) < 1e-5 and abs(float(f.sum())) < 1e-6
    assert gain(2 * ratio) < 0.01                            # what one frame resolves
    assert gain(1.5 * ratio) < 0.12                          # what the burst adds


def test_no_mesh_at_the_period_no_pixel_can_see():
    # Cross-validation cannot notice this pattern, so weak smoothing let it grow.
    frames, _ = _burst(size=96)
    f = M._blind_filter(2.0)

    def mesh(weight):
        r = SuperResolution(ratio=2.0, fusion="map", use_gpu=False, blur_threshold_ratio=0.0,
                            map_kwargs=dict(precise_kwargs=dict(blind_weight=weight, cross_validate=False),
                                            luma_weight=0.02)).run(frames, reference_index=0)
        g = r.hr[24:-24, 24:-24, 1]
        return float(cv2.sepFilter2D(g, -1, f, np.ones(1, np.float32)).std())
    assert mesh(0.2) < 0.55 * mesh(0.0)

def _burst(n=6, noise=0.003, size=160):
    rng = np.random.default_rng(6)
    hr = _texture(2 * size + 80, 7, ((8, 1.0), (2.5, 0.8), (1.0, 0.7)))
    frames, cut = [], 40
    for i in range(n):
        dx, dy = (0, 0) if i == 0 else rng.uniform(-3, 3, 2)
        A = np.float32([[1, 0, cut + 2 * dx], [0, 1, cut + 2 * dy]])
        v = cv2.warpAffine(hr, A, (2 * size, 2 * size),
                           flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
        frames.append(_frame(f"f{i}", cv2.resize(v, (size, size), interpolation=cv2.INTER_AREA),
                             noise, rng))
    return frames, hr[cut:cut + 2 * size, cut:cut + 2 * size]


def _psnr(hr, truth):
    e = (hr[..., 1] - truth)[24:-24, 24:-24]
    return -10 * np.log10(float(np.mean(e ** 2)))


@needs_gpu
def test_precise_beats_the_one_pass_solver_and_repeats_exactly():
    frames, truth = _burst()
    run = lambda **k: SuperResolution(ratio=2.0, fusion="map", blur_threshold_ratio=0.0,  # noqa: E731
                                      **k).run(frames, reference_index=0)
    a, b, old = run(), run(), run(map_mode="wp13", registration_engine="ecc")
    assert np.array_equal(a.hr, b.hr)
    assert a.metrics["registration_engine"] == "robust_cupy"
    assert a.metrics["gpu_stages"] == ["registration", "map"]
    assert _psnr(a.hr, truth) > _psnr(old.hr, truth) + 0.3


@needs_gpu
def test_without_vram_auto_uses_drizzle_and_says_why(monkeypatch):
    frames, _ = _burst(n=4)
    monkeypatch.setattr(gpu_mod, "gpu_fits_vram", lambda *a, **k: False)
    m = SuperResolution(ratio=2.0, blur_threshold_ratio=0.0).run(frames).metrics
    assert m["fusion"] == "demosaic_drizzle"
    assert "VRAM" in m["fusion_reason"]
    assert m["gpu_stages"] == [] and m["registration_engine"] == "robust_cpu"


@needs_gpu
def test_rgb_blur_and_its_adjoint_match_the_cpu():
    import cupy as cp
    rng = np.random.default_rng(8)
    x, y = (rng.random((61, 74, 3)).astype(np.float32) for _ in range(2))
    k = M.build_psf_kernels_rgb(2.0, lens_sigma_lr=(0.3, 0.6, 0.9), compensate_warp=True)
    f = M._blur_forward_rgb_gpu(cp, cp.asarray(x), k).get()
    a = M._blur_adjoint_rgb_gpu(cp, cp.asarray(y), k).get()
    assert np.abs(f - M.blur_forward_rgb_cpu(x, k)).max() < 2e-6
    assert np.abs(a - M.blur_adjoint_rgb_cpu(y, k)).max() < 2e-6
    assert np.vdot(f.astype(float), y) == pytest.approx(np.vdot(x.astype(float), a), rel=1e-5)
