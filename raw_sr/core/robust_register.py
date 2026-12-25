"""Outlier-proof frame-to-frame registration (stars, moving subjects, trails).

ECC maximises a correlation over *every* pixel, so one bright moving subject or
a few hot pixels can pull it tens of pixels away. This follows the
astrophotography recipe instead: match point features (SIFT blobs are stars on
a night sky and corners in daylight), keep the largest geometrically consistent
set (MAGSAC), and polish on all pixels with weights that ignore whatever does
not move with the scene.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def _feature_view(green: np.ndarray) -> np.ndarray:
    """8-bit stretched view; the asinh stretch keeps faint stars visible."""
    g = cv2.medianBlur(green.astype(np.float32), 3)      # hot pixels out
    lo, mid = np.percentile(g[::4, ::4], (1.0, 50.0))
    s = max(float(mid - lo), 2e-3)
    v = np.arcsinh((g - lo) / s)
    top = float(np.percentile(v[::2, ::2], 99.8))
    return np.clip(v * (255.0 / max(top, float(v.max()) * 0.3, 1e-6)), 0, 255).astype(np.uint8)


def _spikes(g: np.ndarray) -> np.ndarray:
    """Isolated extreme pixels: hot pixels, but also the cores of tight stars."""
    med, base = cv2.medianBlur(g, 3), cv2.medianBlur(g, 5)
    spike = np.abs(g - med)
    noise = 1.4826 * float(np.median(spike)) + 1e-5
    k = np.ones((3, 3), np.uint8)
    extreme = (g >= cv2.dilate(g, k)) | (g <= cv2.erode(g, k))
    return extreme & (spike > 0.6 * np.abs(g - base)) & (spike > 12.0 * noise)


def _without_hot_pixels(greens: List[np.ndarray]) -> List[np.ndarray]:
    """Repair pixels that spike at the same sensor place in most frames.

    That is what tells a hot pixel from a star: the sky moves, the sensor's
    defects do not. Left in, they pull a dark frame towards zero shift.
    """
    greens = [g.astype(np.float32) for g in greens]
    count = sum(_spikes(g).astype(np.uint8) for g in greens)
    hot = count > max(len(greens) // 2, 1)
    if not hot.any() or hot.mean() > 0.01:         # that many are texture
        return greens
    # demosaicing spreads a spike into its neighbours: take those along
    near = cv2.dilate(hot.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = []
    for g in greens:
        base = cv2.medianBlur(g, 5)
        noise = 1.4826 * float(np.median(np.abs(g - cv2.medianBlur(g, 3)))) + 1e-5
        out.append(np.where(hot | (near & (np.abs(g - base) > 12.0 * noise)), base, g))
    return out


def features(green: np.ndarray, limit: int = 3000):
    sift = cv2.SIFT_create(nfeatures=limit, contrastThreshold=0.015)
    kp, des = sift.detectAndCompute(_feature_view(green), None)
    if des is None or len(kp) < 8:
        return None
    des = np.sqrt(des / np.maximum(des.sum(1, keepdims=True), 1e-9))   # RootSIFT
    return np.float32([k.pt for k in kp]), des.astype(np.float32)


def match_homography(fr, fm) -> Tuple[Optional[np.ndarray], int]:
    """ref->mov homography from matched features, and its inlier count."""
    if fr is None or fm is None:
        return None, 0
    pr, dr = fr
    pm, dm = fm
    if len(pr) < 8 or len(pm) < 8:
        return None, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dr, dm, k=2)
    good = [a for a, *b in (x for x in m if x) if not b or a.distance < 0.8 * b[0].distance]
    if len(good) < 6:
        return None, 0
    a = pr[[g.queryIdx for g in good]]
    b = pm[[g.trainIdx for g in good]]
    cv2.setRNGSeed(0)
    # A burst is nearly rigid: a similarity needs two pairs and cannot invent
    # perspective from a few points. The pixel stage adds the last parameters.
    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.5,
                                         maxIters=5000, confidence=0.9999)
    if A is None:
        return None, 0
    n = int(inl.sum())
    W = np.vstack([A, [0, 0, 1.0]])
    if n >= 30:
        cv2.setRNGSeed(0)
        H, inl2 = cv2.findHomography(a, b, cv2.USAC_MAGSAC, 1.5, maxIters=5000,
                                     confidence=0.9999)
        if H is not None and int(inl2.sum()) >= max(n, 30):
            W, n = H / H[2, 2], int(inl2.sum())
    return W, n


class PixelRefiner:
    """Coarse-to-fine robust Gauss-Newton against one reference frame."""

    def __init__(self, ref_green: np.ndarray, gpu: bool, levels: Optional[int] = None):
        from .map_precise import _Engine, _gradients
        self.gpu = gpu
        g = ref_green.astype(np.float32)
        if levels is None:
            levels = 1 + int(np.clip(np.floor(np.log2(min(g.shape) / 200.0)), 0, 2))
        self.pyr = []
        for lv in range(levels):
            # all three channels hold the same plane, so any pattern will do
            eng = _Engine(gpu, [[0, 1], [1, 2]], g.shape, g.shape)
            # The same slight blur on both frames tames demosaic aliasing.
            z = eng.xp.repeat(eng.xp.asarray(self._soft(g))[..., None], 3, axis=2)
            z = eng.xp.ascontiguousarray(z)
            self.pyr.append((eng, z, *_gradients(eng.xp, z, 1.0)))
            if lv + 1 < levels:
                g = self._half(g)

    @staticmethod
    def _soft(g):
        return cv2.GaussianBlur(g, (0, 0), 0.7, borderType=cv2.BORDER_REPLICATE)

    @staticmethod
    def _half(g):
        h, w = g.shape[0] // 2 * 2, g.shape[1] // 2 * 2
        return cv2.resize(g[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _level(W, lv):
        s = 2.0 ** lv            # pixel-centre aligned: x_full = s x + (s-1)/2
        T = np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1.0]])
        return np.linalg.inv(T) @ W @ T, T

    def cost(self, mov_pyr, W, lv: int = 0) -> float:
        """Robust misfit in noise units, over textured overlap (lower = better).

        A gain and an offset are fitted first: exposure drift between frames is
        many noise units large and would otherwise hide every misalignment.
        """
        from .map_precise import _hr_matrix
        eng, z, zx, zy = self.pyr[lv]
        xp = eng.xp
        f, valid = eng.sampler(_hr_matrix(self._level(W, lv)[0], 1.0))
        if float(valid.mean()) < 0.25:
            return float("inf")
        g2 = f(zx) ** 2 + f(zy) ** 2
        wt = valid * xp.minimum(g2 / (4 * self.sigma(mov_pyr[lv], eng) ** 2), 1.0)
        a, y, sg = f(z), mov_pyr[lv], self.sigma(mov_pyr[lv], eng)
        r = a - y
        for _ in range(4):
            scale = 1.4826 * float(xp.median(xp.abs(r[valid]))) + sg
            w = valid / (1.0 + (r / (2 * scale)) ** 2)
            n = xp.maximum(w.sum(), 1.0)
            ma, my = (w * a).sum() / n, (w * y).sum() / n
            var = (w * (a - ma) ** 2).sum() / n
            gain = (w * (a - ma) * (y - my)).sum() / n / xp.maximum(var, 1e-12)
            gain = xp.clip(gain, 0.8, 1.25)
            r = gain * (a - ma) + my - y
        r = r / sg
        return float((xp.minimum(r * r, 25.0) * wt).sum() / xp.maximum(wt.sum(), 1.0))

    def sigma(self, y, eng) -> float:
        from .map_sr import immerkaer_sigma
        key = id(y)
        if getattr(self, "_sig", (None,))[0] != key:
            self._sig = (key, max(immerkaer_sigma(eng.asnumpy(y)), 3e-4))
        return self._sig[1]

    def pyramid(self, mov_green) -> List:
        out, g = [], mov_green.astype(np.float32)
        for lv, (eng, *_) in enumerate(self.pyr):
            out.append(eng.xp.asarray(self._soft(g)))
            if lv + 1 < len(self.pyr):
                g = self._half(g)
        return out

    def refine(self, mov_pyr, W: np.ndarray) -> np.ndarray:
        from .map_precise import _hr_matrix, register_frame
        for lv in range(len(self.pyr) - 1, -1, -1):
            eng, z, zx, zy = self.pyr[lv]
            xp = eng.xp
            Wl, T = self._level(W, lv)
            for _ in range(2):          # re-estimate the residual scale once
                f, valid = eng.sampler(_hr_matrix(Wl, 1.0))
                r = xp.abs(f(z) - mov_pyr[lv])[valid]
                if r.size < 256:
                    break
                scale = max(1.4826 * float(xp.median(r)), 3e-4)
                s = xp.full(eng.lr, scale, dtype=xp.float32)
                Wl = register_frame(eng, z, zx, zy, mov_pyr[lv], Wl, 1.0, s,
                                    iters=10, tol_px=2e-3)["W"]
            W = T @ Wl @ np.linalg.inv(T)
            W = W / W[2, 2]
        return W


def register_burst(ref_green: np.ndarray, movs: List[np.ndarray],
                   seeds: List[Tuple[float, float]], gpu: bool) -> List[np.ndarray]:
    """ref->mov homographies for ``movs``; ``seeds`` are phase-correlation shifts
    (ref->mov translation) that compete with the feature match as start point."""
    ref_green, *movs = _without_hot_pixels([ref_green, *movs])
    pr = PixelRefiner(ref_green, gpu)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as ex:       # OpenCV releases the GIL
        feats = list(ex.map(features, [ref_green, *movs]))
    out = []
    top = len(pr.pyr) - 1
    # Hot pixels do not move, so on a dark frame they pull a plain phase
    # correlation (the caller's seed) to zero shift: also try without them.
    window = cv2.createHanningWindow(ref_green.shape[::-1], cv2.CV_32F)
    for mov, fm, seed in zip(movs, feats[1:], seeds):
        mp = pr.pyramid(mov)
        cands = [np.array([[1, 0, seed[0]], [0, 1, seed[1]], [0, 0, 1.0]])]
        (sx, sy), _ = cv2.phaseCorrelate(ref_green, mov, window)
        cands.append(np.array([[1, 0, sx], [0, 1, sy], [0, 0, 1.0]]))
        W, n = match_homography(feats[0], fm)
        if W is not None:
            cands.append(W)
        # Polish every start point that is still in the race, then compare: the
        # coarse level cannot always tell the right lock from a near miss.
        cost = [pr.cost(mp, c, top) for c in cands]
        cands = [c for c, v in zip(cands, cost) if v <= 1.5 * min(cost) + 0.1]
        best = None
        for c in cands:
            # The misfit ranks locks, not hundredths of a pixel: resampling
            # blur can make a start 0.2 px off look slightly better than the
            # exact pose. So a start only wins if polishing clearly spoiled it.
            f = pr.refine(mp, c)
            v, v0 = pr.cost(mp, f), pr.cost(mp, c)
            if v > 1.1 * v0:
                f, v = c, v0
            if best is None or v < best[0]:
                best = (v, f)
        out.append(best[1])
    return out
