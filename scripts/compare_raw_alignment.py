import argparse
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import rawpy
import tifffile

from raw_sr.core.cfa_heldout import predict_cfa_from_hr
from raw_sr.core.map_sr import immerkaer_sigma
from raw_sr.core.superres import SuperResolution, estimate_homography, load_raw_linear
from scripts.audit_c11_part2 import compute_slanted_edge_mtf50
from scripts.eval_wp14 import compute_edge_overshoot


SERIES = {
    "0919": ("0919_20150910_131720_137", (1936, 1024, 384, 384)),
    "0382": ("0382_20150912_130914_161", (1640, 1304, 384, 384)),
    "33TJ": ("33TJ_20150810_140637_256", (1504, 1000, 256, 256)),
    "6G7M": ("6G7M_20150404_132758_328", (1504, 1000, 256, 256)),
}


def edge_patch(rgb):
    green = rgb[..., 1]
    best = (-np.inf, None)
    for transposed, plane in ((False, green), (True, green.T)):
        for y in range(24, plane.shape[0]-72, 24):
            for x in range(24, plane.shape[1]-72, 24):
                tile = plane[y:y+64, x:x+64]
                gx = np.diff(cv2.GaussianBlur(tile, (5, 5), 0.8), axis=1)
                peak = np.argmax(np.abs(gx), axis=1)
                rows = np.arange(64)
                slope, intercept = np.polyfit(rows, peak, 1)
                residual = np.std(peak-(slope*rows+intercept))
                response = gx[rows, peak]
                if 0.025 < abs(slope) < 0.6 and residual < 3 and 16 < intercept < 48:
                    merit = abs(response.mean()) / (1+residual)
                    if merit > best[0]:
                        best = (merit, (transposed, x, y))
    if best[1] is None:
        raise ValueError("no coherent slanted edge in the reference crop")
    return best[1]


def flat_patch(rgb):
    green = rgb[..., 1]
    smooth = cv2.GaussianBlur(green, (0, 0), 2.0)
    return min(((x, y) for y in range(32, green.shape[0]-96, 32)
                for x in range(32, green.shape[1]-96, 32)),
               key=lambda p: np.std(smooth[p[1]:p[1]+64, p[0]:p[0]+64]))


def read_trial(binary, output, roi, train, map_solver=False):
    run = subprocess.run([binary, output, *map(str, roi), *(["--map"] if map_solver else []), *train], check=True,
                         capture_output=True, text=True, env={**os.environ, "RAYON_NUM_THREADS": "2"})
    return np.fromfile(output, dtype="<f4").reshape(2*roi[3], 2*roi[2], 3), int(run.stdout)


def exposure(path):
    with tifffile.TiffFile(path) as raw:
        tags = raw.pages[0].tags
        numerator, denominator = tags["ExposureTime"].value
        return (numerator / denominator) * tags["ISOSpeedRatings"].value


def measure(directory, roi, before, after, output, compare_map=False, pose_roi=None):
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() == ".dng")
    if len(paths) < 4:
        raise ValueError(f"not enough RAW frames: {directory}")
    reference = load_raw_linear(str(paths[0]), roi=roi)
    x, y, w, h = roi
    pose_roi = pose_roi or roi
    pose_reference = reference if pose_roi == roi else load_raw_linear(str(paths[0]), roi=pose_roi)
    pose_held = load_raw_linear(str(paths[-1]), roi=pose_roi)
    held_pose = estimate_homography(pose_reference.green, pose_held.green, ecc_scale=0.5)
    offset = np.array([[1., 0., x-pose_roi[0]], [0., 1., y-pose_roi[1]], [0., 0., 1.]])
    held_pose = np.linalg.inv(offset) @ held_pose @ offset
    exposure_ratio = exposure(paths[-1]) / exposure(paths[0])
    with rawpy.imread(str(paths[-1])) as raw:
        assert raw.sizes.flip == 0
        yy, xx = np.indices((h, w)) + np.array([y, x])[:, None, None]
        sites = raw.raw_pattern[yy % 2, xx % 2]
        pattern = np.where(sites[:2, :2] == 3, 1, sites[:2, :2])
        black = np.asarray(raw.black_level_per_channel)
        gains = np.asarray(raw.camera_whitebalance[:3])
        gains /= gains[1]
        codes = raw.raw_image_visible[y:y+h, x:x+w].astype(np.float32)
        cfa = ((codes-black[sites]) * gains[np.where(sites == 3, 1, sites)]
               / (raw.white_level-black.min())).clip(0, 1) / exposure_ratio
        inverse_colour = np.linalg.inv(raw.color_matrix[:, :3])
        unsaturated = codes < 0.98*raw.white_level
    bicubic = cv2.resize(reference.rgb, (2*w, 2*h), interpolation=cv2.INTER_CUBIC)
    old, old_count = read_trial(before, output / "before.f32", roi, paths[:-1])
    new, new_count = read_trial(after, output / "after.f32", roi, paths[:-1])
    images = {"bicubic": bicubic, "before": old, "after": new}
    solver_comparison = {}
    if compare_map:
        rust_map, count = read_trial(after, output / "rust_map.f32", roi, paths[:-1], map_solver=True)
        train = [reference, *[load_raw_linear(str(p), roi=roi) for p in paths[1:-1]]]
        python_map = SuperResolution(ratio=2, fusion="map", use_gpu=False, use_opencl=False).run(train, reference_index=0)
        assert python_map.metrics["fusion"] == "map" and python_map.reference_index == 0
        images.update(rust_map=rust_map, python_map_cpu=python_map.hr)
        solver_comparison = {
            "rust_map_kept": count, "python_map_kept": len(python_map.kept_indices),
            "rust_map_to_python_map_rmse": float(np.sqrt(np.mean((rust_map[24:-24, 24:-24] - python_map.hr[24:-24, 24:-24])**2))),
        }
    try:
        transpose, ex, ey = edge_patch(bicubic)
    except ValueError:
        transpose, ex, ey = False, None, None
    fx, fy = flat_patch(bicubic)
    patches = {} if ex is None else {
        name: (img.transpose(1, 0, 2) if transpose else img)[ey:ey+64, ex:ex+64]
        for name, img in images.items()
    }
    scores = {}
    interior = np.zeros((h, w), dtype=bool)
    interior[10:-10, 10:-10] = True
    for name, image in images.items():
        planes, support = predict_cfa_from_hr(image, held_pose, 2, pattern, colour_matrix=inverse_colour)
        prediction = np.nansum(planes, axis=0)
        mask = support & unsaturated & interior
        mse = np.mean((prediction[mask] - cfa[mask])**2) if mask.sum() >= w*h/2 else None
        patch = patches.get(name)
        scores[name] = {
            "heldout_cfa_psnr_db": None if mse is None else float(-10*np.log10(mse)),
            "heldout_sites": int(mask.sum()),
            "edge_mtf50_cycles_per_lr_px": None if patch is None else compute_slanted_edge_mtf50(patch, 2, roi=(0, 0, 64, 64)),
            "edge_overshoot_pct": None if patch is None else 100*max(0., compute_edge_overshoot(patch, patches["bicubic"])),
            "flat_green_noise": float(immerkaer_sigma(image[fy:fy+64, fx:fx+64, 1])),
        }
    panels = {}
    for name, image in images.items():
        view = np.rint(np.clip(image, 0, 1)**(1/2.2)*255).astype(np.uint8)[..., ::-1].copy()
        cv2.putText(view, name, (18, 37), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        panels[name] = view
    assert cv2.imwrite(str(output / "comparison.png"), np.hstack([panels[k] for k in ("bicubic", "before", "after")]))
    if compare_map:
        assert cv2.imwrite(str(output / "solvers.png"), np.hstack([panels[k] for k in ("after", "rust_map", "python_map_cpu")]))
    return {"roi": roi, "heldout_frame": paths[-1].name, "heldout_matrix": np.asarray(held_pose).tolist(),
            "heldout_to_reference_exposure": exposure_ratio,
            "retained": [old_count, new_count], "input_count": len(paths)-1,
            "edge_patch": [transpose, ex, ey], "flat_patch": [fx, fy], "metrics": scores, **solver_comparison}


def main():
    parser = argparse.ArgumentParser()
    for field in ("raw_root", "before_binary", "after_binary", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--map", action="store_true")
    parser.add_argument("--map-roi", type=int, default=128)
    parser.add_argument("--series", choices=SERIES, nargs="+", default=list(SERIES))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in args.series:
        folder, roi = SERIES[name]
        pose_roi = roi
        if args.map:
            x, y, w, h = roi
            size = args.map_roi
            if not 96 <= size <= min(w, h) or size % 2:
                parser.error("--map-roi must be even and between 96 and the series ROI size")
            roi = (x+(w-size)//4*2, y+(h-size)//4*2, size, size)
        output = args.output / name
        output.mkdir(exist_ok=True)
        report[name] = measure(args.raw_root / folder, roi, args.before_binary, args.after_binary, output, args.map, pose_roi)
        (output / "metrics.json").write_text(json.dumps(report[name], indent=2, allow_nan=False) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
