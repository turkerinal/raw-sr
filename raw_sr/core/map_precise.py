"""Two-pass MAP: solve, re-register against the solution, reject, solve again.

The single-pass solver (``mode='wp13'``) judged inter-frame disagreement on its
blurry *initial* image. Sharp detail sampled at different sub-pixel phases then
looks like disagreement even when registration is perfect, and the anti-ringing
envelope clamped exactly the detail the burst resolves. Here every judgement is
made against a converged solution instead, in the order an astrophotography
stack uses:

1. an unconstrained MAP solve;
2. joint registration of **all** frames, the reference included, against that
   solution through the full forward model (PSF, colour matrix, Bayer sites).
   The reference's own correction is then divided out, which removes the common
   error a reference-only gauge would leave in;
3. an optional smooth local displacement field (parallax, rolling shutter),
   kept only for frames where it lowers the error on sites it was not fitted to;
4. per-sample outlier rejection (moving subjects, satellites, hot pixels);
5. a second, warm-started solve, with the envelope only where samples really
   were rejected or the scene is clipped.

All per-pixel work runs on CuPy when the solver does, on NumPy otherwise.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cfa_drizzle import channel_map, pattern_array


class _Engine:
    """Forward sampling and small image filters on one device."""

    def __init__(self, gpu: bool, pattern, lr_shape, hr_shape):
        self.gpu = gpu
        self.lr, self.hr = lr_shape, hr_shape
        cmap = channel_map(pattern_array(pattern), lr_shape)
        if gpu:
            from .gpu import _import_cupy
            from .map_sr import _get_cfa_kernels
            from cupyx.scipy.ndimage import gaussian_filter
            self.xp, _ = _import_cupy()
            self.fwd, _ = _get_cfa_kernels(self.xp)
            self.cmap = self.xp.asarray(cmap, dtype=self.xp.int8)
        else:
            from scipy.ndimage import gaussian_filter
            self.xp = np
            self.cmap = cmap
        self._gauss = gaussian_filter

    def asnumpy(self, a):
        return self.xp.asnumpy(a) if self.gpu else np.asarray(a)

    def gauss(self, a, sigma):
        return self._gauss(a, sigma, mode="reflect", truncate=3.0)

    def blur_cam(self, x, k1d_rgb, C):
        """Camera-space, PSF-blurred image on the HR grid."""
        from . import map_sr as m
        xp = self.xp
        x = xp.asarray(x, dtype=xp.float32)
        z = (m._blur_forward_rgb_gpu(xp, x, k1d_rgb) if self.gpu
             else m.blur_forward_rgb_cpu(x, k1d_rgb))
        return xp.ascontiguousarray(xp.matmul(z, xp.asarray(C.T, dtype=xp.float32)))

    def sampler(self, M, loc=None):
        """Return ``f(z) -> values`` at frame sites, and the validity mask."""
        xp = self.xp
        h, w = self.lr
        if not self.gpu:
            from .map_sr import _precompute_warp_cache, cfa_warp_forward_cpu
            c = _precompute_warp_cache(M, self.lr, self.hr, self.cmap, loc=loc)
            return (lambda z: cfa_warp_forward_cpu(z, c, self.lr)), c.valid
        grid, block = ((w + 15) // 16, (h + 15) // 16), (16, 16)
        extra = () if loc is None else (xp.asarray(loc, dtype=xp.float32), np.int32(1))
        valid = xp.empty((h, w), dtype=xp.uint8)
        margs = tuple(float(v) for v in np.asarray(M, dtype=np.float64).ravel())

        def f(z):
            out = xp.empty((h, w), dtype=xp.float32)
            self.fwd(grid, block, (z, self.hr[0], self.hr[1], self.cmap, h, w,
                                   *margs, out, valid, *extra))
            return out
        f(xp.zeros((self.hr[0], self.hr[1], 3), dtype=xp.float32))
        return f, valid != 0


def _hr_matrix(W: np.ndarray, ratio: float) -> np.ndarray:
    off = 0.5 * (ratio - 1.0)
    T = np.array([[ratio, 0, off], [0, ratio, off], [0, 0, 1.0]])
    M = T @ np.linalg.inv(W)
    return M / M[2, 2]


def _gradients(xp, z, ratio: float):
    """d z / d(reference LR px): 5-point derivative on the HR grid."""
    p = xp.pad(z, ((2, 2), (2, 2), (0, 0)), mode="edge")
    c = xp.float32(ratio / 12.0)
    gx = c * (8 * (p[2:-2, 3:-1] - p[2:-2, 1:-3]) - (p[2:-2, 4:] - p[2:-2, :-4]))
    gy = c * (8 * (p[3:-1, 2:-2] - p[1:-3, 2:-2]) - (p[4:, 2:-2] - p[:-4, 2:-2]))
    return xp.ascontiguousarray(gx), xp.ascontiguousarray(gy)


def _ref_coords(xp, W, lr_shape):
    """Reference-frame LR coordinates of every site of a frame."""
    h, w = lr_shape
    Wi = np.linalg.inv(W)
    x = xp.arange(w, dtype=xp.float64)[None, :]
    y = xp.arange(h, dtype=xp.float64)[:, None]
    d = Wi[2, 0] * x + Wi[2, 1] * y + Wi[2, 2]
    return ((Wi[0, 0] * x + Wi[0, 1] * y + Wi[0, 2]) / d,
            (Wi[1, 0] * x + Wi[1, 1] * y + Wi[1, 2]) / d)


def _corner_shift(A, B, lr_shape) -> float:
    h, w = lr_shape
    c = np.array([[0, w - 1, 0, w - 1], [0, 0, h - 1, h - 1], [1, 1, 1, 1.0]])
    a, b = A @ c, B @ c
    return float(np.max(np.hypot(a[0] / a[2] - b[0] / b[2], a[1] / a[2] - b[1] / b[2])))


# Prior std of a correction (LR px at the frame edge): translation, affine,
# perspective. Only matters where the scene does not constrain the parameter.
_PRIOR_PX = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25)


def register_frame(eng: _Engine, z, zx, zy, y, W0, ratio, sigma, sat=None,
                   iters: int = 8, tol_px: float = 5e-4) -> Dict[str, Any]:
    """Gauss-Newton homography + gain/offset of one frame against the solution.

    ``z``/``zx``/``zy`` are the blurred camera-space solution and its
    derivatives. Cauchy weights on residuals standardised by ``sigma``.
    """
    xp = eng.xp
    h, w = eng.lr
    cx, cy, s = (w - 1) / 2.0, (h - 1) / 2.0, max(h, w) / 2.0
    N = np.array([[1 / s, 0, -cx / s], [0, 1 / s, -cy / s], [0, 0, 1.0]])
    Ni = np.linalg.inv(N)
    W = W0 / W0[2, 2]
    gain, offset = 1.0, 0.0
    best = (np.inf, W, gain, offset)
    prior = np.diag([1.0 / (p / s) ** 2 for p in _PRIOR_PX] + [1 / 0.05 ** 2, 1 / 0.01 ** 2])
    total = np.zeros(8)
    first = None
    for it in range(iters + 1):
        f, valid = eng.sampler(_hr_matrix(W, ratio))
        pred = f(z)
        use = valid if sat is None else (valid & ~sat)
        r = (gain * pred + offset - y) / sigma
        n = int(use.sum())
        if n < 256:
            break
        cost = float((xp.log1p(r * r / 9.0) * use).sum()) * 4.5 / n
        first = cost if first is None else first
        if cost < best[0]:
            best = (cost, W, gain, offset)
        elif it and cost > best[0] * (1 + 1e-6):
            break
        if it == iters:
            break
        wt = use / (1.0 + r * r / 9.0)
        rx, ry = _ref_coords(xp, W, eng.lr)
        u = ((rx - cx) / s).astype(xp.float32)
        v = ((ry - cy) / s).astype(xp.float32)
        gx = f(zx) * xp.float32(gain * s) / sigma
        gy = f(zy) * xp.float32(gain * s) / sigma
        q = gx * u + gy * v
        J = xp.stack([a.ravel() for a in (gx * u, gx * v, gx, gy * u, gy * v, gy,
                                          -q * u, -q * v, pred / sigma,
                                          1.0 / sigma * xp.ones_like(pred))]).astype(xp.float32)
        Jw = J * wt.ravel().astype(xp.float32)
        H = eng.asnumpy(Jw @ J.T).astype(np.float64)
        b = eng.asnumpy(Jw @ r.ravel().astype(xp.float32)).astype(np.float64)
        b[:8] += prior.diagonal()[:8] * total
        b[8] += prior[8, 8] * (gain - 1.0)
        b[9] += prior[9, 9] * offset
        d = -np.linalg.solve(H + prior, b)
        D = np.array([[1 + d[0], d[1], d[2]], [d[3], 1 + d[4], d[5]], [d[6], d[7], 1.0]])
        Wn = W @ np.linalg.inv(Ni @ D @ N)
        Wn /= Wn[2, 2]
        step = _corner_shift(W, Wn, eng.lr)
        if not np.isfinite(step) or step > 3.0:
            break
        W, gain, offset = Wn, gain + d[8], offset + d[9]
        total += d[:8]
        if step < tol_px:
            f, valid = eng.sampler(_hr_matrix(W, ratio))
            use = valid if sat is None else (valid & ~sat)
            r = (gain * f(z) + offset - y) / sigma
            cost = float((xp.log1p(r * r / 9.0) * use).sum()) * 4.5 / max(int(use.sum()), 1)
            if cost < best[0]:
                best = (cost, W, gain, offset)
            break
    cost, W, gain, offset = best
    return {"W": W, "gain": gain, "offset": offset, "cost0": first, "cost": cost,
            "shift": _corner_shift(W0, W, eng.lr)}


def local_field(eng: _Engine, z, zx, zy, y, W, ratio, sigma, weight, *,
                window: float = 10.0, prior_px: float = 0.3, iters: int = 3,
                max_px: float = 2.0, min_gain: float = 0.01, start=None):
    """Dense, Gaussian-windowed displacement of one frame (reference LR px).

    Fitted on half of the 4x4-block checkerboard and scored on the other half:
    returned only when it lowers the held-back error by ``min_gain``; the final
    field is then refitted on all sites. ``None`` = the homography (plus
    ``start``, a field in the same units) is enough.
    """
    xp = eng.xp
    h, w = eng.lr
    M = _hr_matrix(W, ratio)
    yy, xx = xp.mgrid[0:h, 0:w]
    half = (((yy // 4) + (xx // 4)) % 2) == 0
    lam = 1.0 / (4 * np.pi * window ** 2 * prior_px ** 2)
    loc0 = (xp.zeros((h, w, 2), dtype=xp.float32) if start is None
            else xp.asarray(start, dtype=xp.float32))

    def cost(loc, mask):
        f, valid = eng.sampler(M, loc * xp.float32(ratio))
        r = (f(z) - y) / sigma
        m = mask * valid * weight
        return float((xp.log1p(r * r / 9.0) * m).sum() / xp.maximum(m.sum(), 1.0))

    def fit(mask):
        loc = loc0
        for _ in range(iters):
            f, valid = eng.sampler(M, loc * xp.float32(ratio))
            r = (f(z) - y) / sigma
            wt = (mask * valid * weight / (1.0 + r * r / 9.0)).astype(xp.float32)
            gx, gy = f(zx) / sigma, f(zy) / sigma
            a = eng.gauss(wt * gx * gx, window) + lam
            b = eng.gauss(wt * gx * gy, window)
            c = eng.gauss(wt * gy * gy, window) + lam
            p = eng.gauss(wt * gx * r, window) + lam * (loc - loc0)[..., 0]
            q = eng.gauss(wt * gy * r, window) + lam * (loc - loc0)[..., 1]
            det = a * c - b * b
            loc = loc - xp.stack([(c * p - b * q) / det, (a * q - b * p) / det], axis=-1)
            loc = xp.clip(loc, loc0 - max_px, loc0 + max_px).astype(xp.float32)
        return loc

    test = ~half
    before = cost(loc0, test)
    after = cost(fit(half), test)
    if not np.isfinite(after) or after > before * (1.0 - min_gain):
        return None, before, after
    return fit(xp.ones((h, w), dtype=bool)), before, after


_ALIAS_GAIN = 1.0


def _half_green(y, pattern, blur: float):
    """Half-resolution green without hot pixels (pixel i sits at 2i + 0.5)."""
    import cv2
    pat = pattern_array(pattern)
    h, w = y.shape[0] // 2, y.shape[1] // 2
    g = [cv2.medianBlur(np.ascontiguousarray(y[r::2, c::2][:h, :w]), 3)
         for r in range(2) for c in range(2) if int(pat[r, c]) in (1, 3)]
    return cv2.GaussianBlur(sum(g) / len(g), (0, 0), blur).astype(np.float32)


_TO_HALF = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1.0]])


def _green_alias(y, pattern, blur: float, noise):
    """Local energy of aliasing on the half grid, seen inside a single frame.

    The two green sites of a Bayer cell sample the scene one pixel apart, so
    fine repeated texture (louvres, fabric) aliases with a different phase in
    each and their low-passed values disagree; content the sensor resolves
    gives the same value in both, moving or not. The moire itself drifts from
    frame to frame and would otherwise pass for motion.
    """
    import cv2
    P = np.asarray(pattern_array(pattern))
    h, w = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
    sites = [(i, j) for i in (0, 1) for j in (0, 1) if P[i, j] in (1, 3)]
    g0, g1 = (cv2.GaussianBlur(np.ascontiguousarray(y[i:h:2, j:w:2], dtype=np.float32), (0, 0), blur)
              for i, j in sites)
    g1 = g1 * np.float32(np.clip(np.median(g0) / max(float(np.median(g1)), 1e-4), 0.9, 1.1))
    m = 0.5 * (g0 + g1)
    (i0, j0), (i1, j1) = sites
    # what the sites' distance alone explains on resolved content
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, scale=0.125) * (0.5 * (j1 - j0))
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, scale=0.125) * (0.5 * (i1 - i0))
    a, b, _ = noise
    floor = 2.0 * (a + b * np.clip(m, 0, 1)) / (4 * np.pi * blur ** 2) + (0.005 * m) ** 2
    e = np.maximum(cv2.GaussianBlur((g1 - g0 - gx - gy) ** 2, (0, 0), 2.0) - 1.5 * floor, 0.0)
    # Texture fills an area. A lone sharp edge also differs between the sites,
    # but only along a line, and must not excuse a moving subject's outline.
    e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    e = cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((17, 17), np.uint8))
    return cv2.GaussianBlur(e, (0, 0), 2.0)


def _apply(W, p):
    d = W[2, 0] * p[..., 0] + W[2, 1] * p[..., 1] + W[2, 2]
    return np.stack([(W[0, 0] * p[..., 0] + W[0, 1] * p[..., 1] + W[0, 2]) / d,
                     (W[1, 0] * p[..., 0] + W[1, 1] * p[..., 1] + W[1, 2]) / d], axis=-1)


class DepthFlow:
    """Dense alignment of one frame, for scenes no single homography explains.

    ``to_mov``: where each reference pixel lies in the frame; ``to_ref``: where
    each frame pixel lies in the reference (both LR px, own grid);
    ``ok_ref`` / ``ok_mov``: forward and backward flow agree (not occluded).
    """

    def __init__(self, W, e, d, lr_shape, area=None):
        import cv2
        self.area = area                 # reference LR grid, 1 = flow in charge
        H, Wd = lr_shape
        up = lambda f: 2.0 * cv2.resize(f, (Wd, H), interpolation=cv2.INTER_LINEAR)  # noqa: E731
        grid = np.stack(np.meshgrid(np.arange(Wd), np.arange(H)), axis=-1).astype(np.float64)
        Wi = np.linalg.inv(W)
        self.to_mov = _apply(W, grid + up(e)).astype(np.float32)
        self.to_ref = _apply(Wi, grid + up(d)).astype(np.float32)
        self.field = (self.to_ref - _apply(Wi, grid)).astype(np.float32)
        grid = grid.astype(np.float32)

        def ok(there, back):
            q = cv2.remap(back, there, None, cv2.INTER_LINEAR, borderValue=(-1e6, -1e6))
            return (np.hypot(*np.moveaxis(q - grid, -1, 0)) < 1.5).astype(np.float32)
        self.ok_ref, self.ok_mov = ok(self.to_mov, self.to_ref), ok(self.to_ref, self.to_mov)


def _misfit_of(r, m, noise, alias=None):
    """``q -> (misfit in variances, inside)`` of ``m`` sampled at ``q`` against ``r``.

    Tolerances: the noise, 0.15 px of misregistration, 1 % brightness and
    ``alias``, the aliasing energy of both frames (see :func:`_green_alias`).
    """
    import cv2
    a, b, _ = noise
    h, w = r.shape
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, scale=0.125)
    var = ((a + b * np.clip(r, 0, 1)) / (4 * np.pi * 1.44) + 0.075 ** 2 * (gx * gx + gy * gy)
           + (0.01 * r) ** 2 + 1e-9)

    def misfit(q):
        v = ((q[..., 0] >= 0) & (q[..., 0] <= w - 1) & (q[..., 1] >= 0) & (q[..., 1] <= h - 1))
        if v.mean() < 0.25:
            return None
        g = cv2.remap(m, q, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        gain = float(np.clip(np.median(r[v] / np.maximum(g[v], 1e-4)), 0.8, 1.25))
        tol = var
        if alias is not None:
            tol = var + _ALIAS_GAIN * (alias[0] + cv2.remap(
                alias[1], q, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        d = cv2.boxFilter((gain * g - r) ** 2 / tol, -1, (3, 3))
        return np.minimum(d, 25.0), v
    return misfit


def dominant_pose(y_ref, y, W, noise, pattern, *, tol_px: float = 0.5,
                  min_gain: float = 1.1, min_share: float = 0.03):
    """The homography that the most *position information* agrees on.

    A pixel misfit over the whole picture settles between a large area of
    drifting clouds and the ground below it and fits neither (horizon 1.7 px
    off in a real burst). Here every block votes with the precision its texture
    allows, so the consensus is one structure and not an average. Returns
    ``W`` itself unless more than ``min_share`` of the picture misfits it, the
    consensus is ``min_gain`` times stronger, and the pixels confirm it.
    """
    import cv2
    a, b, _ = noise
    r, m = _half_green(y_ref, pattern, 1.2), _half_green(y, pattern, 1.2)
    h, w = r.shape
    if min(h, w) < 64:
        return W
    Wh = _TO_HALF @ W @ np.linalg.inv(_TO_HALF)
    Wh /= Wh[2, 2]
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float64)
    misfit = _misfit_of(r, m, noise,
                        [_green_alias(q, pattern, 1.2, noise) for q in (y_ref, y)])
    before = misfit(_apply(Wh, grid).astype(np.float32))
    # A pose that fits (stars, any ordinary burst) came from a finer method
    # than the block flow below.
    if before is None or float((before[0][before[1]] > 9.0).mean()) < min_share:
        return W
    size, flags = (w, h), cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    g = cv2.warpPerspective(m, Wh, size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    lo, hi = np.percentile(r, (0.5, 99.5))
    view = lambda q: (np.sqrt(np.clip((q - lo) / max(hi - lo, 1e-4), 0, 1)) * 255   # noqa: E731
                      ).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    e = dis.calc(view(r), view(g), None)
    var = (a + b * np.clip(r, 0, 1)) / (4 * np.pi * 1.44) + (0.01 * r) ** 2 + 1e-9
    gx, gy = (cv2.Sobel(r, cv2.CV_32F, i, 1 - i, scale=0.125) for i in (1, 0))
    box = lambda q: cv2.boxFilter(q, -1, (16, 16), normalize=False)[8:-8:8, 8:-8:8]  # noqa: E731
    xx, xy, yy = box(gx * gx / var), box(gx * gy / var), box(gy * gy / var)
    weak = 0.5 * (xx + yy) - np.sqrt(0.25 * (xx - yy) ** 2 + xy ** 2)
    tol = 0.5 * tol_px                                # half-resolution pixels
    # Blocks that cannot place themselves within the tolerance hardly count.
    vote = (1.0 / (1.0 + (4.0 / tol ** 2) / np.maximum(weak, 1e-9))).ravel()
    e = np.stack([cv2.boxFilter(e[..., i], -1, (8, 8))[8:-8:8, 8:-8:8] for i in (0, 1)], -1)
    P = np.stack(np.meshgrid(np.arange(8, w - 8, 8), np.arange(8, h - 8, 8)), -1)
    P = P.reshape(-1, 2).astype(np.float64)
    Q = P + e.reshape(-1, 2)
    inside = _apply(Wh, Q)
    vote = vote * ((inside > 2) & (inside < np.array([w, h]) - 3)).all(axis=1)
    if vote.sum() < 20:
        return W
    c, s = np.array([(w - 1) / 2, (h - 1) / 2]), max(h, w) / 2.0
    p, q = (P - c) / s, (Q - c) / s                   # D maps p to q; W_new = Wh D

    def rows(p, q):
        z, o = np.zeros_like(p[..., 0]), np.ones_like(p[..., 0])
        x, y, u, v = p[..., 0], p[..., 1], q[..., 0], q[..., 1]
        return (np.stack([np.stack([x, y, o, z, z, z, -u * x, -u * y], -1),
                          np.stack([z, z, z, x, y, o, -v * x, -v * y], -1)], -2),
                np.stack([u, v], -1))

    def errors(D):                                    # (k, 3, 3) -> (k, blocks)
        t = np.einsum("kij,nj->kni", D, np.column_stack([p, np.ones(len(p))]))
        z = np.where(np.abs(t[..., 2:]) < 1e-6, 1e-6, t[..., 2:])
        return np.hypot(*np.moveaxis(t[..., :2] / z - q, -1, 0)) * s

    strength = lambda err: (vote * np.maximum(1.0 - (err / tol) ** 2, 0.0)).sum(axis=-1)  # noqa: E731
    now = float(strength(errors(np.eye(3)[None]))[0])
    rng = np.random.default_rng(0)
    pick = rng.choice(len(p), size=(1500, 4), p=vote / vote.sum())
    A, t = rows(p[pick], q[pick])
    A, t = A.reshape(-1, 8, 8), t.reshape(-1, 8, 1)
    good = np.linalg.cond(A) < 1e4
    if not good.any():
        return W
    D = np.linalg.solve(A[good], t[good])[..., 0]
    D = np.concatenate([D, np.ones((len(D), 1))], axis=1).reshape(-1, 3, 3)
    D = D[int(np.argmax(np.concatenate([strength(errors(d)) for d in np.array_split(D, 8)])))]
    A, t = rows(p, q)
    A, t = A.reshape(-1, 8), t.reshape(-1)
    identity = np.eye(3).ravel()[:8]
    prior = np.diag([(s / f) ** 2 for f in _PRIOR_PX]) * 0.01
    for _ in range(10):
        wt = np.repeat(vote * (errors(D[None])[0] < tol), 2) * (s / tol) ** 2
        x = np.linalg.solve((A * wt[:, None]).T @ A + prior, (A * wt[:, None]).T @ t + prior @ identity)
        D = np.append(x, 1.0).reshape(3, 3)
    if not float(strength(errors(D[None]))[0]) > min_gain * now:
        return W
    N = np.array([[1 / s, 0, -c[0] / s], [0, 1 / s, -c[1] / s], [0, 0, 1.0]])
    Wn = Wh @ np.linalg.inv(N) @ D @ N
    after = misfit(_apply(Wn, grid).astype(np.float32))
    if after is None:
        return W
    # Judged where position can be told at all: by gradient energy.
    both = before[1] & after[1]
    energy = np.minimum((gx * gx + gy * gy) / var, 100.0)[both]
    if not (energy * after[0][both]).sum() < 0.95 * (energy * before[0][both]).sum():
        return W
    out = np.linalg.inv(_TO_HALF) @ Wn @ _TO_HALF
    return out / out[2, 2]


def depth_flow(y_ref, y, W, noise, pattern, lr_shape, *, min_share: float = 0.10,
               min_gain: float = 0.5):
    """``(flow or None, area)``: optical flow on top of ``W`` where ``W`` misfits.

    ``area`` (reference LR grid, 0..1) is where the frame does not follow
    ``W``, also when the flow is not used. Elsewhere the flow is zero: static
    ground keeps the exact homography although clouds drift above it.

    Needed when the camera moved between shots of a scene with depth (or the
    sky drifts behind a building): then a large part of the picture is several
    pixels off whatever homography is chosen. Used only if more than
    ``min_share`` of the frame misfits and the flow removes at least
    ``min_gain`` of the misfit; one passing subject does not qualify.
    """
    import cv2
    a, b, _ = noise
    r, m = _half_green(y_ref, pattern, 1.2), _half_green(y, pattern, 1.2)
    h, w = r.shape
    nowhere = np.zeros(lr_shape, dtype=np.float32)
    if min(h, w) < 64:
        return None, nowhere
    Wh = _TO_HALF @ W @ np.linalg.inv(_TO_HALF)
    grid = np.stack(np.meshgrid(np.arange(w), np.arange(h)), axis=-1).astype(np.float32)
    on_ref = _apply(Wh, grid.astype(np.float64)).astype(np.float32)
    misfit = _misfit_of(r, m, noise,
                        [_green_alias(q, pattern, 1.2, noise) for q in (y_ref, y)])

    first = misfit(on_ref)
    if first is None:
        return None, nowhere
    bad = (first[0] > 9.0) & first[1]
    # Density, not single pixels: a noisy sample is no area.
    dense = (cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 4.0) > 0.15).astype(np.uint8)
    dense = cv2.dilate(dense, np.ones((25, 25), np.uint8)).astype(np.float32)
    soft = cv2.GaussianBlur(dense, (0, 0), 4.0)
    area = cv2.resize(soft, (lr_shape[1], lr_shape[0]), interpolation=cv2.INTER_LINEAR)
    if float(bad[first[1]].mean()) < min_share:
        return None, area
    lo, hi = np.percentile(r, (0.5, 99.5))
    view = lambda g: (np.sqrt(np.clip((g - lo) / max(hi - lo, 1e-4), 0, 1)) * 255   # noqa: E731
                      ).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(0)
    border = dict(borderMode=cv2.BORDER_REPLICATE)
    e = dis.calc(view(r), view(cv2.remap(m, on_ref, None, cv2.INTER_CUBIC, **border)), None)
    d = dis.calc(view(m), view(cv2.warpPerspective(r, Wh, (w, h), flags=cv2.INTER_CUBIC, **border)), None)
    e = e * soft[..., None]
    d = d * cv2.warpPerspective(soft, Wh, (w, h), flags=cv2.INTER_LINEAR, **border)[..., None]
    after = misfit(_apply(Wh, (grid + e).astype(np.float64)).astype(np.float32))
    if after is None:
        return None, area
    both = first[1] & after[1]
    if after[0][both].mean() > (1.0 - min_gain) * first[0][both].mean():
        return None, area
    return DepthFlow(W, e, d, lr_shape, area), area


def _warp_to_ref(img, W, flow: Optional[DepthFlow], size, border: float):
    import cv2
    if flow is not None:
        return cv2.remap(img, flow.to_mov, None, cv2.INTER_LINEAR, borderValue=border)
    return cv2.warpPerspective(img, W, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderValue=border)


def _warp_to_mov(img, W, flow: Optional[DepthFlow], size):
    import cv2
    if flow is not None:
        return cv2.remap(img, flow.to_ref, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.warpPerspective(img, W, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def motion_weights(ys, Ws, ref: int, noise, pattern, lr_shape, flows=None, lo: float = 9.0,
                   hi: float = 25.0, quorum: float = 0.6):
    """Which frames show the same thing, per place (reference LR grid).

    Works on half-resolution, low-passed green, where sub-pixel phase and
    aliasing no longer matter; tolerances are the noise, 0.15 px of
    misregistration and 3 % brightness. Where at least ``quorum`` of the burst
    agrees with its median, that majority is used (trails, passing subjects).
    Where it does not (a slow subject covering a place in most frames) there is
    no majority to trust and only frames agreeing with the reference are kept.

    Returns ``(weights, solo)``; ``solo`` marks the reference-judged area.
    """
    import cv2
    a, b, _ = noise
    H, W0 = lr_shape
    h, w = H // 2, W0 // 2
    D = _TO_HALF                                      # full -> half pixel centres
    Di = np.linalg.inv(D)

    stack, alias = [], []
    for k, (y, W) in enumerate(zip(ys, Ws)):
        g = _half_green(y, pattern, 1.2)
        al = _green_alias(y, pattern, 1.2, noise)
        if flows is not None and flows[k] is not None:
            q = 0.5 * cv2.resize(flows[k].to_mov, (w, h), interpolation=cv2.INTER_AREA) - 0.25
            g = cv2.remap(g, q, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=float("nan"))
            al = cv2.remap(al, q, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        elif k != ref:
            g = cv2.warpPerspective(g, D @ W @ Di, (w, h),
                                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
            al = cv2.warpPerspective(al, D @ W @ Di, (w, h),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
        stack.append(g)
        alias.append(_ALIAS_GAIN * al)
    G = np.stack(stack)
    common_alias = np.median(np.stack(alias), axis=0)     # moire is no motion
    seen = np.isfinite(G)                            # outside a frame: no vote
    voters = seen.sum(axis=0)
    med = np.sort(np.where(seen, G, np.inf), axis=0)
    lower, upper = (np.take_along_axis(med, i[None], axis=0)[0]
                    for i in ((voters - 1) // 2, voters // 2))
    med = (0.5 * (lower + upper)).astype(np.float32)
    G = np.where(seen, G, G[ref])

    def agreement(t):
        gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, scale=0.125)
        gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, scale=0.125)
        var = ((a + b * np.clip(t, 0, 1)) / (4 * np.pi * 1.44)
               + 0.075 ** 2 * (gx * gx + gy * gy) + (0.01 * t) ** 2 + 1e-9)
        out = []
        for g, v, al in zip(G, seen, alias):
            v = v.astype(np.float32)
            q = (cv2.boxFilter((g - t) ** 2 / (var + al + common_alias) * v, -1, (3, 3))
                 / np.maximum(cv2.boxFilter(v, -1, (3, 3)), 1e-6))
            out.append(np.clip((hi - q) / (hi - lo), 0.0, 1.0).astype(np.float32))
        return np.stack(out)
    with_med, with_ref = agreement(med), agreement(G[ref])
    solo = ((with_med * seen).sum(axis=0) < quorum * voters).astype(np.uint8)
    solo = cv2.morphologyEx(solo, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if solo.any():
        # A subject is one object: take all of it from the reference, also the
        # edge that the other frames have already left (or not yet reached).
        odd = cv2.dilate(((with_med[ref] < 0.5) | (solo > 0)).astype(np.uint8),
                         np.ones((3, 3), np.uint8))
        _, lab = cv2.connectedComponents(odd)
        hit = np.unique(lab[solo > 0])
        solo = np.isin(lab, hit[hit > 0]).astype(np.uint8)
    # Fewer than three frames have no majority. Where the flow is in charge the
    # frames err together at occlusions, so the reference is the only judge.
    few = voters < 3
    for f in flows or ():
        if f is not None:
            few = few | (cv2.resize(f.area, (w, h), interpolation=cv2.INTER_AREA) > 0.05)
    solo = np.maximum(cv2.dilate(solo, np.ones((9, 9), np.uint8)), few).astype(np.float32)
    weights = []
    for k in range(len(ys)):
        wk = np.where(solo > 0, with_ref[k], with_med[k])
        if seen[k].any() and not seen[k].all():
            # Beyond the frame's edge repeat its last verdict; resampling would
            # otherwise mix an unfounded "agrees" into its border pixels.
            from scipy.ndimage import distance_transform_edt
            wk = wk[tuple(distance_transform_edt(~seen[k], return_distances=False,
                                                 return_indices=True))]
        wk = cv2.erode(cv2.medianBlur(wk, 3), np.ones((5, 5), np.uint8))
        if k == ref:
            wk = np.maximum(wk, solo)
        weights.append(cv2.warpPerspective(wk, Di, (W0, H), flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REPLICATE))
    return weights, cv2.warpPerspective(solo, Di, (W0, H), flags=cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)


def _tuning_window(luma: np.ndarray, size: int, border: int) -> Tuple[int, int, int, int]:
    """Most textured ``size`` window (y, x, h, w; even origin), outliers capped."""
    import cv2
    h, w = luma.shape
    sh, sw = min(size, h) // 2 * 2, min(size, w) // 2 * 2
    g = np.hypot(cv2.Sobel(luma, cv2.CV_32F, 1, 0), cv2.Sobel(luma, cv2.CV_32F, 0, 1))
    g = np.minimum(g, np.percentile(g, 98))
    I = cv2.integral(g)
    ys = np.arange(min(border, (h - sh) // 2), max(h - sh - border, (h - sh) // 2) + 1, 8)
    xs = np.arange(min(border, (w - sw) // 2), max(w - sw - border, (w - sw) // 2) + 1, 8)
    e = I[np.ix_(ys + sh, xs + sw)] - I[np.ix_(ys, xs + sw)] - I[np.ix_(ys + sh, xs)] + I[np.ix_(ys, xs)]
    iy, ix = np.unravel_index(int(np.argmax(e)), e.shape)
    return int(ys[iy]) // 2 * 2, int(xs[ix]) // 2 * 2, sh, sw


def tune(solver, eng_gpu: bool, x0, ys, Ws, ratio, pattern, w_arr, C_mat, sats, common,
         *, size: int, iters: int = 25, hold: float = 0.12, fields=None, weights=None):
    """Pick lens blur and smoothing by cross-validation inside the burst.

    About ``hold`` of the Bayer sites (random 2x2 blocks, all frames) are left
    out of the solve; the setting that predicts them best wins. This is what
    keeps the deconvolution honest: too much assumed blur invents ringing and
    too much smoothing removes detail, and both predict unseen samples worse.
    Returns ``(sigma_rgb, luma_weight, log)``.
    """
    from .map_sr import build_psf_kernels_rgb
    ref = int(common["ref_index"])
    H, W = ys[ref].shape
    y0, xa, h, w = _tuning_window(x0[::int(round(ratio)), ::int(round(ratio)), 1][:H, :W]
                                  if abs(ratio - round(ratio)) < 1e-6 else ys[ref], size, 16)
    r = float(ratio)
    hy, hx = int(round(y0 * r)), int(round(xa * r))
    if abs(hy - y0 * r) > 1e-6 or abs(hx - xa * r) > 1e-6:
        return None                       # window not on the HR lattice
    hh, hw = int(round(h * r)), int(round(w * r))
    To = np.array([[1, 0, xa], [0, 1, y0], [0, 0, 1.0]])
    rng = np.random.default_rng(0)
    cy, cs, cW, cp, held, cl = [], [], [], [], [], []
    for k, y in enumerate(ys):
        # the crop follows the frame's own motion, on even offsets (Bayer phase)
        c = Ws[k] @ np.array([xa + w / 2, y0 + h / 2, 1.0])
        oy = int(np.clip(round((c[1] / c[2] - h / 2) / 2) * 2, 0, (H - h) // 2 * 2))
        ox = int(np.clip(round((c[0] / c[2] - w / 2) / 2) * 2, 0, (W - w) // 2 * 2))
        sl = (slice(oy, oy + h), slice(ox, ox + w))
        cy.append(np.ascontiguousarray(y[sl]))
        cl.append(None if fields is None or fields[k] is None
                  else np.ascontiguousarray(fields[k][sl]))
        cs.append(None if sats[k] is None else np.ascontiguousarray(sats[k][sl]))
        cW.append(np.array([[1, 0, -ox], [0, 1, -oy], [0, 0, 1.0]]) @ Ws[k] @ To)
        out = np.repeat(np.repeat(rng.random((h // 2, w // 2)) < hold, 2, 0), 2, 1)
        cp.append((~out).astype(np.float32))
        wk = None if weights is None else np.ascontiguousarray(weights[k][sl])
        if wk is not None:
            cp[-1] *= wk
        m = np.zeros((h, w), dtype=bool)
        m[8:-8, 8:-8] = True
        m &= out
        if cs[-1] is not None:
            m &= ~cs[-1]
        if wk is not None:
            m &= wk > 0.5
        held.append(m)
    x_init = np.ascontiguousarray(x0[hy:hy + hh, hx:hx + hw])
    eng = _Engine(eng_gpu, pattern, (h, w), (hh, hw))
    xp = eng.xp
    a_var, b_gain, s_med = common["noise"]
    samplers = [eng.sampler(_hr_matrix(M / M[2, 2], ratio), loc) for M, loc in zip(cW, cl)]
    cy_x = [xp.asarray(y) for y in cy]
    held_x = [xp.asarray(m) & v for m, (_, v) in zip(held, samplers)]
    base = np.asarray(common["psf_sigma_rgb"], dtype=np.float64)
    spread = base - base[1]
    warm: Dict[str, np.ndarray] = {}
    log: Dict[Tuple[float, float], np.ndarray] = {}
    # Misfit summed over 16x16 blocks, so two settings can be compared pairwise.
    bh, bw = h // 16 * 16, w // 16 * 16

    def blocks(a):
        a = a[:bh, :bw].astype(xp.float32).reshape(bh // 16, 16, bw // 16, 16)
        return eng.asnumpy(a.sum(axis=(1, 3))).ravel().astype(np.float64)
    count = np.concatenate([blocks(m) for m in held_x])

    def score(sg: float, lw: float) -> np.ndarray:
        key = (round(sg, 3), round(lw, 4))
        if key in log:
            return log[key]
        psf = tuple(float(v) for v in np.clip(sg + spread, 0.0, 1.3))
        k1d = build_psf_kernels_rgb(ratio, lens_sigma_lr=psf, compensate_warp=True)
        res = solver(x_init, cy, cW, ratio, pattern, w_arr, k1d, C_mat,
                     x_start=warm.get("x"), sat_masks=cs, pix_weights=cp, local_fields=cl, max_iter=iters,
                     **dict(common, env_tol=None, luma_weight=lw, psf_sigma_rgb=psf,
                            discrepancy_adapt=False))
        warm.setdefault("x", res.hr)
        z = eng.blur_cam(res.hr, k1d, C_mat)
        parts = []
        for (f, _), y, m in zip(samplers, cy_x, held_x):
            var = xp.maximum(a_var + b_gain * xp.clip(y, 0.0, 1.0), (0.5 * s_med) ** 2)
            r2 = xp.minimum((f(z) - y) ** 2 / var, 50.0)
            parts.append(blocks(r2 * m))
        log[key] = np.concatenate(parts)
        return log[key]

    def choose(options, prefer):
        """Best option, or the preferred one among those not clearly worse."""
        sc = [score(*o) for o in options]
        best = int(np.argmin([v.sum() for v in sc]))
        ok = []
        for o, v in zip(options, sc):
            d = v - sc[best]
            if d.sum() <= np.sqrt(np.sum((d - d.mean()) ** 2)) + 1e-9:   # one standard error
                ok.append(o)
        return min(ok, key=prefer)

    lw0 = float(common["luma_weight"])
    s0 = float(base[1])
    near = lambda o: abs(o[0] - s0)                       # noqa: E731
    smooth = lambda o: -o[1]                              # noqa: E731
    lw = 0.3 * lw0
    sg, _ = choose([(v, lw) for v in (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)], near)
    _, lw = choose([(sg, f * lw0) for f in (0.1, 0.3, 1.0, 3.0)], smooth)
    sg, _ = choose([(max(v, 0.0), lw) for v in (sg - 0.075, sg, sg + 0.075)], near)
    sg = max(sg, 0.0)
    return tuple(float(v) for v in np.clip(sg + spread, 0.0, 1.3)), lw, {k: v.sum() / max(count.sum(), 1.0)
                                                                  for k, v in log.items()}


def solve_precise(solver, x0, mosaics, transforms, ratio, pattern, w_arr,
                  k1d_rgb, C_mat, *, gpu: bool, sat_masks, max_iter: int,
                  common: Dict[str, Any], refine: bool = True, local: bool = True,
                  reject: bool = True, first_iter: int = 40,
                  reg_tol_px: float = 0.1, reject_lo: float = 4.0,
                  reject_hi: float = 9.0, cross_validate: bool = True,
                  tune_size: int = 288, blind_weight: float = 0.2,
                  ref_rgb: Optional[np.ndarray] = None):
    from .map_sr import build_psf_kernels_rgb, estimate_poisson_gaussian_noise
    ref = int(common["ref_index"])
    ratio = float(ratio)
    n = len(mosaics)
    lr_shape = tuple(int(v) for v in mosaics[0].shape)
    hr_shape = tuple(int(v) for v in x0.shape[:2])
    ys = [np.asarray(m, dtype=np.float32) for m in mosaics]
    Ws = []
    for W in transforms:
        W = np.asarray(W, dtype=np.float64)
        W = np.vstack([W, [0, 0, 1.0]]) if W.shape == (2, 3) else W
        Ws.append(W / W[2, 2])
    noise = common.get("noise") or estimate_poisson_gaussian_noise(ys[ref], pattern)
    common = dict(common, noise=noise, blind_weight=blind_weight)
    a_var, b_gain, s_med = noise
    sats = list(sat_masks) if sat_masks is not None else [None] * n
    env_tol = common["env_tol"]

    size = (lr_shape[1], lr_shape[0])
    flows: List[Optional[DepthFlow]] = [None] * n
    fields: List[Optional[np.ndarray]] = [None] * n
    agree = solo = pre = None
    astray = np.zeros(lr_shape, dtype=np.float32)    # not following the homography

    def follow_depth(**limits):
        """Flow, start fields and occlusion weights for the current poses."""
        nonlocal flows, fields, agree, solo, pre, astray
        got = [(None, None) if k == ref else
               depth_flow(ys[ref], ys[k], Ws[k], noise, pattern, lr_shape, **limits)
               for k in range(n)]
        flows = [f for f, _ in got]
        # A frame whose homography explains it (one subject, noise) masks nothing:
        # the robust pose fit copes, and needs the area.
        astray = np.max([np.zeros(lr_shape, dtype=np.float32)]
                        + [a for k, (f, a) in enumerate(got) if f is not None or k in locked],
                        axis=0)
        fields = [None if f is None else (f.field * np.float32(ratio)).astype(np.float32)
                  for f in flows]
        agree = solo = pre = None
        if any(f is not None for f in flows):
            # Occlusions must not enter the first solves: everything else is
            # judged against their result.
            agree, solo = motion_weights(ys, Ws, ref, noise, pattern, lr_shape, flows)
            pre = []
            for k, (fl, a) in enumerate(zip(flows, agree)):
                w = _warp_to_mov(a if fl is None else a * fl.ok_ref, Ws[k], fl, size)
                pre.append((w if fl is None else w * fl.ok_mov).astype(np.float32))

    locked = set()
    if local and reject and n > 2:
        for k in range(n):
            if k != ref and refine:
                W = dominant_pose(ys[ref], ys[k], Ws[k], noise, pattern)
                if W is not Ws[k]:
                    locked.add(k)
                    Ws[k] = W
        follow_depth()
    depth = any(f is not None for f in flows)
    if depth and ref_rgb is not None:
        # The fused start image is smeared by the same misalignment.
        import cv2
        up = [cv2.warpPerspective(np.asarray(im, dtype=np.float32), _hr_matrix(np.eye(3), ratio),
                                  (hr_shape[1], hr_shape[0]), flags=fl,
                                  borderMode=cv2.BORDER_REPLICATE)
              for im, fl in ((ref_rgb, cv2.INTER_CUBIC), (astray, cv2.INTER_LINEAR))]
        m = np.clip(up[1], 0.0, 1.0)[..., None]
        x0 = np.clip((1 - m) * x0 + m * up[0], 0.0, 1.0).astype(np.float32)

    first = solver(x0, ys, Ws, ratio, pattern, w_arr, k1d_rgb, C_mat, sat_masks=sats,
                   local_fields=fields, pix_weights=pre,
                   max_iter=min(first_iter, max_iter), **dict(common, env_tol=None))
    x1 = first.hr

    eng = _Engine(gpu, pattern, lr_shape, hr_shape)
    xp = eng.xp
    z = eng.blur_cam(x1, k1d_rgb, C_mat)
    zx, zy = _gradients(xp, z, ratio)
    sats_x = [None if m is None else xp.asarray(m, dtype=bool) for m in sats]
    ys_x = [xp.asarray(y) for y in ys]

    def noise_sigma(pred):
        return xp.sqrt(xp.maximum(a_var + b_gain * xp.clip(pred, 0.0, 1.0),
                                  (0.5 * s_med) ** 2)).astype(xp.float32)

    info: Dict[str, Any] = {"refine_max_px": 0.0, "refine_mean_px": 0.0,
                            "local_frames": 0, "rejected_fraction": 0.0,
                            "depth_flow_frames": sum(f is not None for f in flows)}
    # Poses are refined on what follows them. Drifting clouds, a large subject or
    # a near object would drag them along (by 4.6 px in one sky scene). When
    # most of the picture is astray there is no common pose; local_field polishes.
    share = float((astray > 0.05).mean())
    info["dominant_pose_frames"] = len(locked)
    info["astray_fraction"] = round(share, 4)
    if refine and n > 1 and share < 0.75:
        fits = []
        for k in range(n):
            f, _ = eng.sampler(_hr_matrix(Ws[k], ratio))
            skip = sats_x[k]
            if share > 0:
                away = xp.asarray(_warp_to_mov(astray, Ws[k], None, size) > 0.05)
                skip = away if skip is None else (skip | away)
            fits.append(register_frame(eng, z, zx, zy, ys_x[k], Ws[k], ratio,
                                       noise_sigma(f(z)), skip))
        # The solution sits at the burst's mean pose; express every pose
        # relative to the reference frame again.
        Rinv = np.linalg.inv(fits[ref]["W"])
        g0, o0 = fits[ref]["gain"], fits[ref]["offset"]
        shifts = []
        for k in range(n):
            W = fits[k]["W"] @ Rinv
            W /= W[2, 2]
            shifts.append(_corner_shift(Ws[k], W, lr_shape))
            Ws[k] = np.eye(3) if k == ref else W
            if k != ref:           # y_k = g_k p + o_k,  y_ref = g0 p + o0
                g = fits[k]["gain"] / g0
                o = fits[k]["offset"] - g * o0
                ys[k] = ((ys[k] - np.float32(o)) / np.float32(g)).astype(np.float32)
                ys_x[k] = xp.asarray(ys[k])
        info["refine_max_px"] = round(max(shifts), 4)
        info["refine_mean_px"] = round(float(np.mean(shifts)), 4)
        info["refine_gains"] = [round(float(f["gain"] / g0), 5) for f in fits]
        if depth:
            follow_depth()               # the flow is relative to the pose
            depth = any(f is not None for f in flows)
            info["depth_flow_frames"] = sum(f is not None for f in flows)
    if cross_validate and n > 2 and not str(common["psf_source"]).startswith("explicit"):
        picked = tune(solver, gpu, x0, ys, Ws, ratio, pattern, w_arr, C_mat, sats, common,
                      size=tune_size if gpu else min(tune_size, 192), fields=fields,
                      weights=pre)
        if picked is not None:
            psf, lw, log = picked
            info["cv_psf_from"] = [round(float(v), 3) for v in common["psf_sigma_rgb"]]
            info["cv_luma_scale"] = round(lw / float(common["luma_weight"]), 3)
            info["cv_chi2"] = round(min(log.values()), 4)
            common.update(psf_sigma_rgb=psf, luma_weight=lw,
                          psf_source=str(common["psf_source"]) + "+cv")
            k1d_rgb = build_psf_kernels_rgb(ratio, lens_sigma_lr=psf, compensate_warp=True)
    if n > 1:
        # Bring the solution onto the refined poses and the chosen PSF.
        x1 = solver(x1, ys, Ws, ratio, pattern, w_arr, k1d_rgb, C_mat, sat_masks=sats,
                    local_fields=fields, pix_weights=pre, max_iter=30, **dict(common, env_tol=None)).hr
        z = eng.blur_cam(x1, k1d_rgb, C_mat)
        zx, zy = _gradients(xp, z, ratio)

    if depth:
        x0 = x1                  # what the final solve may fall back to
    weights: List[Optional[np.ndarray]] = [None] * n
    risk_hr = np.zeros(hr_shape, dtype=np.float32)
    rejected = 0.0
    if local and n > 2:
        for k in range(n):
            if k == ref:
                continue
            f, valid = eng.sampler(_hr_matrix(Ws[k], ratio), fields[k])
            wt = xp.ones(lr_shape, dtype=xp.float32)
            if pre is not None:
                wt = wt * xp.asarray(pre[k])
            if sats_x[k] is not None:
                wt = wt * ~sats_x[k]
            loc, _, _ = local_field(eng, z, zx, zy, ys_x[k], Ws[k], ratio,
                                    noise_sigma(f(z)), wt,
                                    start=None if flows[k] is None else flows[k].field)
            if loc is not None:
                fields[k] = eng.asnumpy(loc * xp.float32(ratio))
                info["local_frames"] += 1
        if info["local_frames"]:
            x1 = solver(x1, ys, Ws, ratio, pattern, w_arr, k1d_rgb, C_mat, sat_masks=sats,
                        local_fields=fields, pix_weights=pre, max_iter=20,
                        **dict(common, env_tol=None, discrepancy_adapt=False)).hr
            z = eng.blur_cam(x1, k1d_rgb, C_mat)
            zx, zy = _gradients(xp, z, ratio)
    if reject and n > 2:
        import cv2
        raw, smooth = [], []
        for k in range(n):
            f, valid = eng.sampler(_hr_matrix(Ws[k], ratio), fields[k])
            pred = f(z)
            # Registration tolerance: a sharp edge may miss by reg_tol_px.
            sg2 = noise_sigma(pred) ** 2 + reg_tol_px ** 2 * (f(zx) ** 2 + f(zy) ** 2)
            r2 = xp.minimum((pred - ys_x[k]) ** 2 / sg2, 1e4) * valid
            if sats_x[k] is not None:
                r2 = r2 * ~sats_x[k]
            raw.append(eng.asnumpy(r2).astype(np.float32))
            m = eng.asnumpy(eng.gauss(xp.minimum(r2, 100.0).astype(xp.float32), 1.5))
            smooth.append(_warp_to_ref(m.astype(np.float32), Ws[k], flows[k], size, np.nan))
        # What the model misses it misses in every frame; only a frame that is
        # far worse than the burst's median at that place is an outlier.
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.maximum(np.nan_to_num(np.nanmedian(np.stack(smooth), axis=0), nan=1.0), 1.0)
        keep = [np.clip((reject_hi - np.nan_to_num(m / med, nan=0.0))
                        / (reject_hi - reject_lo), 0.0, 1.0).astype(np.float32) for m in smooth]
        if agree is None:
            agree, solo = motion_weights(ys, Ws, ref, noise, pattern, lr_shape)
        for k in range(n):
            # In a reference-judged area the fine test has no valid median either.
            w_ref = agree[k] * (keep[k] if depth and k != ref else np.maximum(keep[k], solo))
            if flows[k] is not None:
                w_ref = w_ref * flows[k].ok_ref
            w = _warp_to_mov(w_ref, Ws[k], flows[k], size)
            med_k = _warp_to_mov(med, Ws[k], flows[k], size)
            if flows[k] is not None:
                w = w * flows[k].ok_mov
            # single samples (hot pixel, cosmic ray)
            solo_k = solo if k == ref else 0.0
            w = np.where((raw[k] > 36.0 * med_k) & (solo_k < 0.5), np.float32(0.0), w)
            if k == ref:
                w = np.maximum(w, 0.05)      # never leave a hole
            rejected += float((1.0 - w).mean()) / n
            weights[k] = w.astype(np.float32)
            lost = cv2.GaussianBlur(1.0 - w_ref, (0, 0), 1.0)
            risk_hr += cv2.warpPerspective(
                lost.astype(np.float32), _hr_matrix(np.eye(3), ratio),
                (hr_shape[1], hr_shape[0]), flags=cv2.INTER_LINEAR) / n
        # Half of the burst rejected = fully clamped to the robust initial image.
        risk_hr = np.clip((risk_hr - 0.15) / 0.35, 0.0, 1.0)
        info["rejected_fraction"] = round(rejected, 5)
        info["reference_only_fraction"] = round(float(
            (np.stack([a for k, a in enumerate(agree) if k != ref]).max(axis=0) < 0.05).mean()), 5)
        if ref_rgb is not None and solo.max() > 0 and not depth:
            # The fused start image is a blend there: start from the reference.
            up = [cv2.warpPerspective(np.asarray(im, dtype=np.float32), _hr_matrix(np.eye(3), ratio),
                                      (hr_shape[1], hr_shape[0]), flags=fl,
                                      borderMode=cv2.BORDER_REPLICATE)
                  for im, fl in ((ref_rgb, cv2.INTER_CUBIC), (solo, cv2.INTER_LINEAR))]
            m = np.clip(up[1], 0.0, 1.0)[..., None]
            x0 = np.clip((1 - m) * x0 + m * up[0], 0.0, 1.0).astype(np.float32)
            x1 = np.clip((1 - m) * x1 + m * up[0], 0.0, 1.0).astype(np.float32)

    out = solver(x0, ys, Ws, ratio, pattern, w_arr, k1d_rgb, C_mat, x_start=x1,
                 sat_masks=sats, pix_weights=weights if reject and n > 2 else None,
                 local_fields=fields, risk_hr=risk_hr, max_iter=max_iter,
                 **dict(common, env_tol=env_tol))
    out.metrics["mode"] = "precise"
    out.metrics["iterations_first"] = first.metrics["iterations"]
    out.metrics["risk_fraction"] = round(float(risk_hr.mean()), 5)
    out.metrics.update(info)
    out.transforms = Ws
    return out
