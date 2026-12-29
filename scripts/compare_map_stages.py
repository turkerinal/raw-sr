import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import rawpy

from raw_sr.core.map_sr import map_super_resolution
from raw_sr.core.superres import load_raw_linear
from scripts.compare_raw_alignment import SERIES
from scripts.map_artifacts import artifacts
from scripts.split_pose_solver import held_target, reconstruct, score


def crop_roi(roi, size):
    x, y, w, h = roi
    return x+(w-size)//4*2, y+(h-size)//4*2, size, size


def solve(initial, frames, poses, colour, reference_rgb, lens, reference=0, **kwargs):
    return map_super_resolution(
        initial, [frame.mosaic for frame in frames], poses, 2.0, frames[0].pattern,
        weights=[1.0]*len(frames), colour_matrix=colour, ref_index=reference, use_gpu=False,
        mode="precise", lens_sigma_lr=lens, sat_masks=[frame.saturated for frame in frames],
        ref_rgb=reference_rgb, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    for field in ("raw_root", "binary", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--series", choices=SERIES, nargs="+", default=list(SERIES))
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.ocl.setUseOpenCL(False)
    report = {}
    for name in args.series:
        folder, whole = SERIES[name]
        roi = whole if args.candidates else crop_roi(whole, args.size)
        paths = sorted((args.raw_root/folder).glob("*.dng"))
        train = paths[:-1]
        directory = args.output/name
        directory.mkdir(parents=True, exist_ok=True)
        images = {"drizzle": reconstruct(args.binary, directory/"drizzle.f32", roi, train,
                                         "--poses-out", directory/"poses.txt")}
        rows = np.loadtxt(directory/"poses.txt")
        images["rust_map"] = reconstruct(args.binary, directory/"rust_map.f32", roi, train,
                                         "--map", "--poses-in", directory/"poses.txt")
        if args.candidates:
            images["rust_map_gpu"] = reconstruct(args.binary, directory/"rust_map_gpu.f32", roi, train,
                                                 "--map", "--gpu", "--poses-in", directory/"poses.txt")
        used = np.flatnonzero(rows[:, 14])
        assert used[0] == 0
        frames = [load_raw_linear(str(train[i]), roi=roi) for i in used]
        poses = [rows[i, :9].reshape(3, 3) for i in used]
        with rawpy.imread(str(paths[0])) as raw:
            to_rgb = raw.color_matrix[:, :3].astype(np.float64)
        to_camera = np.linalg.inv(to_rgb)
        start = images["drizzle"]
        common = (start, frames, poses, to_camera, frames[0].rgb)
        images["python_rgb_estimated_psf"] = solve(*common, None).hr
        if not args.candidates:
            images["python_rgb_fixed_psf"] = solve(*common, 0.32).hr
            camera = solve((start @ to_camera.T).astype(np.float32), frames, poses, np.eye(3),
                           (frames[0].rgb @ to_camera.T).astype(np.float32), 0.32).hr
            images["python_camera_fixed_psf"] = (camera @ to_rgb.T).astype(np.float32)
        target = held_target(paths, paths[-1], whole)
        offset = np.array([[1., 0., roi[0]-whole[0]], [0., 1., roi[1]-whole[1]], [0., 0., 1.]])
        pose = np.linalg.inv(offset) @ target[0] @ offset
        window = np.s_[roi[1]-whole[1]:roi[1]-whole[1]+roi[3], roi[0]-whole[0]:roi[0]-whole[0]+roi[2]]
        target = (pose, target[1][window], target[2][window], target[3], target[4][window])
        report[name] = {"used": used.tolist()}
        for key, image in images.items():
            image.astype("<f4").tofile(directory/f"{key}.f32")
            report[name][key] = {"heldout": score(image, target), **artifacts(image, start)}
    (args.output/"stages.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
