import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import numpy as np
import rawpy
import tifffile

from raw_sr.core.cfa_drizzle import cfa_drizzle
from raw_sr.core.superres import SuperResolution, drizzle, load_raw_linear


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 80, 72
OFFSETS = [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5), (-0.73, 0.28),
           (0.34, -0.68), (0.79, 0.93), (-0.26, -0.41), (0.17, 0.72),
           (-0.58, 0.78), (0.86, -0.25), (-0.34, 0.11)]
SCENES = ("smooth", "star", "texture", "edge", "flat", "colour")
LUMA = np.array([0.2126, 0.7152, 0.0722])
BORDER = 12
BLACK, WHITE = 64, 4095
PATTERN = np.array([[0, 1], [1, 2]])
TAGS = [
    (271, "s", 0, "raw-sr", False), (272, "s", 0, "Burst quality", False),
    (33421, "H", 2, (2, 2), False), (33422, "B", 4, (0, 1, 1, 2), False),
    (50706, "B", 4, (1, 4, 0, 0), False), (50707, "B", 4, (1, 1, 0, 0), False),
    (50713, "H", 2, (2, 2), False), (50714, "H", 4, (BLACK,) * 4, False),
    (50717, "I", 1, WHITE, False),
    (50721, "2i", 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), False),
    (50728, "2I", 3, (1, 1) * 3, False), (50778, "H", 1, 21, False),
]


def edge_distance(x, y):
    return x - WIDTH / 2 - 0.19 * (y - HEIGHT / 2)


def scene(name, x, y):
    anchor = 0.045 * np.exp(-((x - 60)**2 + (y - 14)**2) / 38)
    if name == "smooth":
        v = 0.4 + 0.095 * np.sin(0.32*x + 0.18*y) + 0.065 * np.cos(0.22*x - 0.27*y)
    elif name == "star":
        dx, dy = x - 36.14, y - 34.27
        radius = np.hypot(dx, dy)
        v = 0.36 + 0.12 * np.sin(48 * np.arctan2(dy, dx)) * np.clip((radius - 5) / 6, 0, 1)
    elif name == "texture":
        v = 0.4 + 0.09*np.sin(0.082*x*x + 0.69*y) * np.cos(0.045*y*y - 0.91*x)
        v += 0.056*np.cos(1.79*x + 1.34*y) + 0.03*np.sin(0.48*x - 0.23*y)
    elif name == "spiral":
        dx, dy = x - 41.35, y - 30.16
        radius = np.hypot(dx, dy)
        v = 0.38 + 0.11*np.sin(37*np.arctan2(dy, dx) + 0.29*radius)*np.clip((radius-5)/9, 0, 1)
        anchor += 0.08*np.exp(-((x-20)**2 + (y-49)**2)/40)
    elif name == "weave":
        v = 0.37 + 0.12*np.sin(2.64*x + 0.58*y) * np.cos(0.41*x - 2.91*y)
        anchor += 0.082*np.exp(-((x-23)**2/31 + (y-31)**2/56))
        anchor += 0.052*np.exp(-((x-56)**2/40 + (y-50)**2/34))
    elif name == "edge":
        v = 0.22 + 0.33 * (edge_distance(x, y) >= 0)
    elif name == "flat":
        v = np.full_like(x, 0.38)
        anchor += 0.17*np.exp(-((x - 17)**2 + (y - 53)**2) / 16)
    else:
        base = 0.4 + anchor + 0.033*np.cos(0.27*x - 0.16*y)
        return np.stack([base + 0.065*np.sin(1.73*x), base + 0.042*np.cos(1.15*y),
                         base - 0.070*np.cos(1.26*x - 0.94*y)], axis=-1)
    return np.repeat((v + anchor)[..., None], 3, axis=-1)


def area_sample(name, x, y, width, samples=8):
    offsets = ((np.arange(samples) + 0.5) / samples - 0.5) * width
    return sum(scene(name, x + dx, y + dy) for dx in offsets for dy in offsets) / samples**2


def write_burst(directory, name, noise, count, offsets=OFFSETS, seed=397):
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.float64)
    cfa = PATTERN[y.astype(int) % 2, x.astype(int) % 2]
    rng = np.random.default_rng(seed)
    mosaics = []
    for i, (dx, dy) in enumerate(offsets[:count]):
        rgb = area_sample(name, x + dx, y + dy, 1.0)
        signal = np.take_along_axis(rgb, cfa[..., None], axis=2)[..., 0]
        electrons, read_noise = noise
        noisy = (rng.poisson(signal * electrons) + rng.normal(0, read_noise, signal.shape)) / electrons
        codes = np.rint(BLACK + noisy.clip(0, 1) * (WHITE - BLACK)).astype(np.uint16)
        mosaics.append((codes.astype(np.float32) - BLACK) / (WHITE - BLACK))
        tifffile.imwrite(directory / f"{i}.dng", codes, photometric=32803, metadata=None, extratags=TAGS)
    (directory / "offsets.txt").write_text("".join(f"{dx} {dy}\n" for dx, dy in offsets[:count]))
    return mosaics


def ssim(a, b):
    blur = lambda image: cv2.GaussianBlur(image, (11, 11), 1.5)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a*a)-ma*ma, blur(b*b)-mb*mb, blur(a*b)-ma*mb
    return float(np.mean(((2*ma*mb+0.01**2)*(2*cov+0.03**2)
                          / ((ma*ma+mb*mb+0.01**2)*(va+vb+0.03**2)))[5:-5, 5:-5]))


def edge_metrics(image, truth, x, y):
    d = edge_distance(x, y)
    rows = (y > 24) & (y < 54)
    profile = []
    positions = np.arange(-4, 4.01, 0.125)
    for position in positions:
        band = rows & (np.abs(d - position) < 0.0625)
        profile.append(np.mean(image[band]))
    profile = np.asarray(profile)
    lo = float(np.mean(truth[rows & (d < -5)]))
    hi = float(np.mean(truth[rows & (d > 5)]))
    normalized = (profile - lo) / (hi - lo)
    center = np.flatnonzero(normalized >= 0.5)[0]
    left = np.flatnonzero(normalized[:center] <= 0.1)[-1]
    right = center + np.flatnonzero(normalized[center:] >= 0.9)[0]
    crossing = lambda idx, q: np.interp(q, normalized[idx:idx+2], positions[idx:idx+2])
    return {
        "edge_width_lr": float(crossing(right-1, 0.9) - crossing(left, 0.1)),
        "edge_overshoot_pct": float(100 * max(0, normalized.max()-1, -normalized.min())),
    }


def measure(name, image, truth, x, y):
    assert image.shape == truth.shape and np.isfinite(image).all()
    crop = np.s_[BORDER:-BORDER, BORDER:-BORDER]
    a, b = image[crop], truth[crop]
    error = a - b
    result = {"psnr": float(-10*np.log10(np.mean(error**2))), "ssim_y": ssim(a @ LUMA, b @ LUMA)}
    if name == "edge":
        result.update(edge_metrics(image @ LUMA, truth @ LUMA, x, y))
    if name == "flat":
        flat = (x > 28) & (x < 50) & (y > 24) & (y < 48)
        result["flat_noise_y"] = float(np.std((image - truth)[flat] @ LUMA))
        result["flat_bias_y"] = float(np.mean((image - truth)[flat] @ LUMA))
    return result


def run_case(binary, directory, name, noise, count, diagnostics=None, offsets=OFFSETS, seed=397):
    mosaics = write_burst(directory, name, noise, count, offsets, seed)
    paths = [directory / f"{i}.dng" for i in range(count)]
    with rawpy.imread(str(paths[0])) as raw:
        np.testing.assert_array_equal(np.where(raw.raw_pattern == 3, 1, raw.raw_pattern), PATTERN)
        np.testing.assert_array_equal(raw.black_level_per_channel, [BLACK]*4)
        np.testing.assert_allclose(raw.camera_whitebalance[:3], [1, 1, 1])
        matrix = raw.color_matrix[:, :3].astype(np.float64)
    frames = [load_raw_linear(str(p)) for p in paths]
    python = SuperResolution(ratio=2, use_gpu=False, use_opencl=False).run(frames, reference_index=0)
    assert python.reference_index == 0 and python.metrics["fusion"] == "demosaic_drizzle", python.metrics
    y, x = (np.indices((2*HEIGHT, 2*WIDTH), dtype=np.float64) + 0.5) / 2 - 0.5
    truth = (area_sample(name, x, y, 0.5) @ matrix.T).clip(0, 1)
    transforms = [np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.]]) for dx, dy in offsets[:count]]
    direct = cfa_drizzle(mosaics, transforms, 2, PATTERN)
    images = {
        "bicubic": cv2.resize(frames[0].rgb, (2*WIDTH, 2*HEIGHT), interpolation=cv2.INTER_CUBIC),
        "python_cpu": python.hr,
        "direct_cfa_oracle": (direct.hr @ matrix.T).clip(0, 1),
    }
    rust, metadata = run_rust(binary, directory, truth.shape)
    if diagnostics is not None:
        with (directory / "alignment.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for row, frame, transform in zip(rows, frames, transforms):
            flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            green = cv2.warpAffine(frame.green, transform[:2], (WIDTH, HEIGHT), flags=flags)
            support = cv2.warpAffine(np.ones_like(frame.green), transform[:2], (WIDTH, HEIGHT), flags=flags) > 0.99
            row["true_zncc_python"] = float(np.corrcoef(frames[0].green[support], green[support])[0, 1])
        diagnostics[directory.name] = rows
    np.testing.assert_allclose(np.loadtxt(directory / "rust_colour.txt").reshape(3, 3),
                               matrix, atol=2e-6, rtol=0)
    images.update(rust)
    window = np.outer(np.hanning(truth.shape[0]), np.hanning(truth.shape[1]))
    freq_y = np.fft.fftfreq(truth.shape[0], 0.5)[:, None]
    freq_x = np.fft.fftfreq(truth.shape[1], 0.5)
    above = (np.abs(freq_x) > 0.5) | (np.abs(freq_y) > 0.5)
    spectra = np.abs(np.fft.fft2((truth-truth.mean(axis=(0, 1))) * window[..., None], axes=(0, 1)))**2
    return {"metrics": {key: measure(name, image, truth, x, y) for key, image in images.items()},
            "truth_energy_above_lr_nyquist": float(spectra[above].sum() / spectra.sum()),
            "direct_cfa_coverage": float(np.mean(direct.coverage[BORDER:-BORDER, BORDER:-BORDER])),
            "rust_metadata": metadata}


def run_rust(binary, directory, shape, *args):
    subprocess.run([binary, directory, *args], check=True, env={**os.environ, "RAYON_NUM_THREADS": "2"})
    images = {}
    metadata = {}
    for path in sorted(directory.glob("*.f32")):
        images[path.stem] = np.fromfile(path, dtype="<f4").reshape(shape)
        width, height, kept, steps = map(int, path.with_suffix(".txt").read_text().split())
        assert (height, width) == shape[:2]
        metadata[path.stem] = {"kept": kept, "iterations": steps}
    return images, metadata


def original_case(binary, directory):
    from scripts.generate_tauri_parity_fixtures import CAPTURE_OFFSETS, scene as original_scene

    fixture = ROOT / "tests/fixtures/tauri_parity"
    for i in range(len(CAPTURE_OFFSETS)):
        (directory / f"{i}.dng").symlink_to(fixture / f"capture-{i}.dng")
    (directory / "offsets.txt").write_text("".join(f"{dx} {dy}\n" for dx, dy in CAPTURE_OFFSETS))
    roi = (9, 11, 64, 52)
    frames = [load_raw_linear(str(directory / f"{i}.dng"), roi=roi) for i in range(len(CAPTURE_OFFSETS))]
    with rawpy.imread(str(directory / "0.dng")) as raw:
        matrix = raw.color_matrix[:, :3].astype(np.float64)
        gains = np.asarray(raw.camera_whitebalance[:3])
        black = np.asarray(raw.black_level_per_channel, dtype=np.float64)
        white = raw.white_level
    black_rgb = np.array([black[0], (black[1] + black[3])/2, black[2]])
    y, x = (np.indices((104, 128), dtype=np.float64) + 0.5)/2 - 0.5
    truth = ((original_scene(x+9, y+11)*gains*(white-black_rgb)/(white-black.min())) @ matrix.T).clip(0, 1)
    python = SuperResolution(ratio=2, use_gpu=False, use_opencl=False).run(frames, reference_index=0)
    assert python.metrics["fusion"] == "demosaic_drizzle"
    images = {"bicubic": cv2.resize(frames[0].rgb, (128, 104), interpolation=cv2.INTER_CUBIC),
              "python_cpu": python.hr}
    offsets = CAPTURE_OFFSETS
    transforms = [np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.]]) for dx, dy in offsets]
    mosaics = []
    for i in range(len(offsets)):
        with rawpy.imread(str(directory / f"{i}.dng")) as raw:
            yy, xx = np.indices((52, 64)) + np.array([11, 9])[:, None, None]
            phase = raw.raw_pattern[yy % 2, xx % 2]
            samples = raw.raw_image_visible[yy, xx].astype(np.float32)
            mosaics.append(((samples - black[phase]) * gains[np.where(phase == 3, 1, phase)]
                            / (white - black.min())).astype(np.float32))
    shifted_pattern = PATTERN[(np.arange(2)[:, None]+11) % 2, (np.arange(2)+9) % 2]
    direct = cfa_drizzle(mosaics, transforms, 2, shifted_pattern)
    images["direct_cfa_oracle"] = (direct.hr @ matrix.T).clip(0, 1)
    lr_y, lr_x = np.indices((52, 64), dtype=np.float64)
    ideal = []
    for frame, (dx, dy) in zip(frames, offsets):
        rgb = ((original_scene(lr_x+9+dx, lr_y+11+dy)*gains*(white-black_rgb)
                / (white-black.min())) @ matrix.T).clip(0, 1).astype(np.float32)
        ideal.append(replace(frame, rgb=rgb, green=rgb[..., 1].copy()))
    images["ideal_rgb_bicubic"] = cv2.resize(ideal[0].rgb, (128, 104), interpolation=cv2.INTER_CUBIC)
    images["ideal_rgb_drizzle"], _ = drizzle(ideal, transforms, 2, reference_pos=0)
    rust, meta = run_rust(binary, directory, truth.shape, "original")
    images.update(rust)
    metrics = {}
    crop = np.s_[8:-8, 8:-8]
    for name, image in images.items():
        a, b = image[crop], truth[crop]
        metrics[name] = {"psnr": float(-10*np.log10(np.mean((a-b)**2))),
                         "ssim_y": ssim(a @ LUMA, b @ LUMA)}
    geometry_errors = {}
    for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.roll(truth, (dy, dx), axis=(0, 1))
        geometry_errors[f"{dx},{dy}"] = float(np.mean((images["bicubic"][crop] - shifted[crop])**2))
    for scale in (0.98, 1.02):
        shifted = cv2.remap(truth.astype(np.float32), ((x-31.5)*2*scale+63.5).astype(np.float32),
                            ((y-25.5)*2*scale+51.5).astype(np.float32), cv2.INTER_LINEAR)
        geometry_errors[f"scale_{scale}"] = float(np.mean((images["bicubic"][crop] - shifted[crop])**2))
    assert geometry_errors["0,0"] == min(geometry_errors.values())
    return {"metrics": metrics, "rust_metadata": meta,
            "bicubic_truth_mse_by_grid_perturbation": geometry_errors,
            "direct_cfa_coverage": float(np.mean(direct.coverage[crop]))}


def check_grid():
    x = np.arange(WIDTH, dtype=np.float32)
    resized = cv2.resize(x[None, :], (2*WIDTH, 1), interpolation=cv2.INTER_LINEAR)[0]
    expected = (np.arange(2*WIDTH)+0.5)/2-0.5
    np.testing.assert_array_equal(resized[2:-2], expected[2:-2])
    from raw_sr.core.superres import to_drizzle_matrix
    dx, dy = OFFSETS[1]
    pose = np.array([[1, 0, -dx], [0, 1, -dy], [0, 0, 1.]])
    np.testing.assert_allclose(to_drizzle_matrix(pose, 2) @ [10, 11, 1], [21.5, 22.5, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    check_grid()
    manifest = ROOT / "desktop/parity/Cargo.toml"
    if args.binary is None:
        subprocess.run(["cargo", "build", "--release", "--locked", "--manifest-path", manifest,
                        "--example", "quality_burst"], check=True)
    binary = args.binary or manifest.parent / "target/release/examples/quality_burst"
    results = {}
    diagnostics = {} if args.alignment else None
    with tempfile.TemporaryDirectory() as temp:
        original = Path(temp) / "original"
        original.mkdir()
        results["original"] = original_case(binary, original)
        for name in SCENES:
            for tier, noise in (("low", (70000, 3)), ("high", (1800, 7))):
                for count in (4, 12):
                    key = f"{name}_{tier}_{count}"
                    directory = Path(temp) / key
                    directory.mkdir()
                    results[key] = run_case(binary, directory, name, noise, count, diagnostics)
        if args.holdout:
            for name, seed in (("spiral", 1409), ("spiral", 2603), ("weave", 4813), ("weave", 6209)):
                offsets = [(0., 0.), *np.random.default_rng(seed).uniform(-0.95, 0.95, (11, 2))]
                key = f"{name}_{seed}"
                directory = Path(temp) / key
                directory.mkdir()
                count = 4 if name == "weave" else 12
                results[key] = run_case(binary, directory, name, (9000, 5), count, diagnostics, offsets, seed)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if args.alignment:
        args.alignment.write_text(json.dumps(diagnostics, indent=2) + "\n")


if __name__ == "__main__":
    main()
