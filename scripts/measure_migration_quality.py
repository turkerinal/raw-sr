import json
import os
from pathlib import Path

import cv2
import numpy as np
import rawpy

from raw_sr.core.superres import SuperResolution, load_raw_linear
from scripts.generate_tauri_parity_fixtures import scene


def main():
    paths = [f"tests/fixtures/tauri_parity/capture-{i}.dng" for i in range(4)]
    frames = [load_raw_linear(path, roi=(9, 11, 64, 52)) for path in paths]
    baseline = cv2.resize(frames[0].rgb, (128, 104), interpolation=cv2.INTER_CUBIC)
    drizzle = SuperResolution(ratio=2, fusion="demosaic_drizzle", use_opencl=False).run(frames).hr
    map_cpu = SuperResolution(ratio=2, fusion="map", use_gpu=False, use_opencl=False).run(frames).hr
    with rawpy.imread(paths[0]) as raw:
        matrix = raw.color_matrix[:, :3].copy()
        gains = np.asarray(raw.camera_whitebalance[:3], dtype=np.float64)
        levels = np.asarray(raw.black_level_per_channel, dtype=np.float64)
        white = float(raw.white_level)
    black_rgb = np.array([levels[0], (levels[1] + levels[3]) / 2, levels[2]])
    y, x = np.indices((104, 128), dtype=np.float64)
    camera_truth = scene(9 + (x + 0.5) / 2 - 0.5, 11 + (y + 0.5) / 2 - 0.5)
    truth = np.clip((camera_truth * gains * (white - black_rgb) / (white - levels.min())) @ matrix.T, 0, 1)
    if output := os.environ.get("RAW_SR_QUALITY_DIR"):
        directory = Path(output)
        for name, image in [("truth", truth), ("bicubic", baseline), ("drizzle", drizzle), ("python_map_cpu", map_cpu)]:
            image.astype("<f4").tofile(directory / f"{name}.f32")
    result = {}
    for name, image in [("bicubic", baseline), ("drizzle", drizzle), ("python_map_cpu", map_cpu)]:
        error = image[8:-8, 8:-8].astype(np.float64) - truth[8:-8, 8:-8]
        mse = np.mean(error * error)
        result[name] = {"mse": float(mse), "psnr_db": float(-10 * np.log10(mse))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
