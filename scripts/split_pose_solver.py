import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
import rawpy

from raw_sr.core.cfa_heldout import predict_cfa_from_hr
from raw_sr.core.superres import estimate_homography, load_raw_linear
from scripts.compare_raw_alignment import SERIES, exposure


def reconstruct(binary, output, roi, train, *flags):
    subprocess.run([binary, output, *map(str, roi), *flags, *train], check=True, capture_output=True,
                   env={**os.environ, "RAYON_NUM_THREADS": "2"})
    return np.fromfile(output, dtype="<f4").reshape(2*roi[3], 2*roi[2], 3)


def held_target(paths, held, roi):
    x, y, w, h = roi
    reference = load_raw_linear(str(paths[0]), roi=roi)
    moving = load_raw_linear(str(held), roi=roi)
    pose = estimate_homography(reference.green, moving.green, ecc_scale=0.5)
    with rawpy.imread(str(held)) as raw:
        yy, xx = np.indices((h, w)) + np.array([y, x])[:, None, None]
        sites = raw.raw_pattern[yy % 2, xx % 2]
        colour = np.where(sites == 3, 1, sites)
        black = np.asarray(raw.black_level_per_channel)
        gains = np.asarray(raw.camera_whitebalance[:3])
        gains /= gains[1]
        codes = raw.raw_image_visible[y:y+h, x:x+w].astype(np.float32)
        cfa = (codes-black[sites])*gains[colour]/(raw.white_level-black.min())
        cfa /= exposure(held)/exposure(paths[0])
        to_camera = np.linalg.inv(raw.color_matrix[:, :3])
        valid = codes < 0.98*raw.white_level
    valid[:10] = valid[-10:] = False
    valid[:, :10] = valid[:, -10:] = False
    return pose, cfa, colour, to_camera, valid


def score(image, target):
    pose, cfa, colour, to_camera, valid = target
    planes, support = predict_cfa_from_hr(image, pose, 2, colour[:2, :2], colour_matrix=to_camera)
    prediction = np.nansum(planes, axis=0)
    mask = support & valid
    if mask.sum() < mask.size/2:
        return None
    psnr = lambda error: float(-10*np.log10(np.mean(error**2)))
    fitted = np.zeros_like(prediction)
    gains = []
    for channel in range(3):
        site = mask & (colour == channel)
        slope, offset = np.polyfit(prediction[site], cfa[site], 1)
        fitted[site] = slope*prediction[site]+offset
        gains.append([float(slope), float(offset)])
    error = prediction-cfa
    return {"psnr": psnr(error[mask]), "colour_fitted_psnr": psnr((fitted-cfa)[mask]), "fit": gains,
            "channel_psnr": [psnr(error[mask & (colour == c)]) for c in range(3)]}


def main():
    parser = argparse.ArgumentParser()
    for field in ("raw_root", "before", "after", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--series", choices=SERIES, nargs="+", default=list(SERIES))
    parser.add_argument("--holdouts", type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    report = {}
    for name in args.series:
        folder, roi = SERIES[name]
        paths = sorted((args.raw_root/folder).glob("*.dng"))
        report[name] = {}
        for held in paths[:-1-args.holdouts:-1]:
            train = [path for path in paths if path != held]
            directory = args.output/name/held.stem
            directory.mkdir(parents=True, exist_ok=True)
            target = held_target(paths, held, roi)
            for tag, binary in (("before", args.before), ("after", args.after)):
                reconstruct(binary, directory/f"{tag}.f32", roi, train, "--poses-out", directory/f"{tag}.txt")
            result = {}
            for poses, solver in itertools.product(("before", "after"), ("drizzle", "map")):
                flags = ["--map"] if solver == "map" else []
                image = reconstruct(args.after, directory/f"{poses}_{solver}.f32", roi, train,
                                    *flags, "--poses-in", directory/f"{poses}.txt")
                result[f"{poses}_{solver}"] = score(image, target)
            reference = load_raw_linear(str(paths[0]), roi=roi).rgb
            result["bicubic"] = score(cv2.resize(reference, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), target)
            report[name][held.stem] = result
    (args.output/"split.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
