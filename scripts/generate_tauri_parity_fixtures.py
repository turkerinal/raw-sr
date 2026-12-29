import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory


for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.pop("RAW_SR_API_TOKEN", None)

import cv2
import numpy as np
import rawpy
import scipy
import tifffile
from fastapi import __version__ as fastapi_version
from fastapi.testclient import TestClient

from desktop.backend import session
from desktop.backend.imaging import apply_view
from desktop.backend.server import app, manager
from raw_sr.core.cfa_drizzle import load_cfa_frame
from raw_sr.core.export import Exporter
from raw_sr.core.map_sr import MAPForwardModel, map_super_resolution
from raw_sr.core.superres import (
    _alignment_residual_px,
    _alignment_score,
    estimate_homography,
    estimate_translation,
    load_raw_linear,
    orient_mosaic,
    to_drizzle_matrix,
)
from raw_sr.core.view_transform import ViewTransform


FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "tauri_parity"
CORE_REVISION = "e294d9e9dccf3316110929d62c4a0901c78873b4"
RAW_SIZE = (80, 96)
RAW_ROI = (9, 11, 63, 47)
PIPELINE_ROI = (9, 11, 64, 52)
CAPTURE_OFFSETS = ((0.0, 0.0), (0.44, -0.61), (-0.51, 0.31), (0.58, 0.56))
FRAME_NAMES = tuple(f"capture-{i}.dng" for i in range(len(CAPTURE_OFFSETS)))
BURST_NAMES = tuple(f"textured-{i}.dng" for i in range(len(CAPTURE_OFFSETS)))
STABILITY_NOISE = 6e-8
STABILITY_TRIALS = 30
STABILITY_LIMIT_PX = 0.006
BURST_CANDIDATES = 50
VIEW = {"gamma": 1.8, "brightness": -0.035, "contrast": 1.17}
ORIENTED_NAME = "capture-oriented.dng"
ORIENTED_TAG = 6
ORIENTED_FLIP = 6


def scene(x, y):
    diagonal = np.tanh((x - 0.45 * y - 17.0) * 0.6)
    spot = np.exp(-((x - 0.62 * y - 26.0) ** 2 + (y - 29.0) ** 2) / 140.0)
    luminance = (0.30 + 0.065 * np.sin(0.23 * x + 0.11 * y)
                 + 0.045 * np.cos(0.38 * y - 0.26 * x)
                 + 0.04 * np.sin(0.69 * x) * np.cos(0.50 * y)
                 + 0.075 * diagonal + 0.13 * spot)
    return np.stack((
        luminance * 0.86 + 0.054 * np.sin(0.18 * x),
        luminance,
        luminance * 0.79 + 0.055 * np.cos(0.155 * y),
    ), axis=-1)


def textured_scene(seed):
    rng = np.random.default_rng(seed)
    waves = [(rng.uniform(0.35, 1.9), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi))
             for _ in range(24)]

    def render(x, y):
        texture = sum(np.sin(f * (x * np.cos(a) + y * np.sin(a)) + p) for f, a, p in waves)
        return scene(x, y) + 0.018 * texture[..., None]

    return render


def burst_stability(paths, trials=STABILITY_TRIALS, noise=STABILITY_NOISE):
    greens = [np.ascontiguousarray(load_raw_linear(str(path), roi=PIPELINE_ROI).green, dtype=np.float32)
              for path in paths]
    points = projection_points(PIPELINE_ROI[2], PIPELINE_ROI[3])

    def pose(reference, moving):
        return estimate_homography(reference, moving, seed=estimate_translation(reference, moving))

    shifts = []
    for moving in greens[1:]:
        expected = project_points(points, [pose(greens[0], moving)])[0]
        row = []
        for seed in range(trials):
            rng = np.random.default_rng(seed)
            noisy = [(image * (1 + noise * rng.uniform(-1, 1, image.shape))).astype(np.float32)
                     for image in (greens[0], moving)]
            moved = project_points(points, [pose(*noisy)])[0]
            row.append(float(np.linalg.norm(moved - expected, axis=-1).max()))
        shifts.append(row)
    return np.array(shifts)


def write_stable_burst(directory):
    for seed in range(BURST_CANDIDATES):
        paths, _, _ = write_burst(directory, textured_scene(seed), BURST_NAMES)
        worst = burst_stability(paths).max()
        print(f"textured burst {seed}: worst Python pose shift {worst:.5f} px, limit {STABILITY_LIMIT_PX}")
        if worst <= STABILITY_LIMIT_PX:
            return paths, seed
    raise RuntimeError("no candidate burst has stable Python registration")


def write_burst(directory, scene=scene, names=FRAME_NAMES):
    yr, xr = np.indices(RAW_SIZE)
    phase = (yr % 2, xr % 2)
    channels = np.array([[0, 1], [1, 2]])[phase]
    black = np.array([[64, 72], [80, 88]])[phase]
    white = 4095
    tags = [
        (271, "s", 0, "raw-sr", False),
        (272, "s", 0, "Migration Fixture", False),
        (33421, "H", 2, (2, 2), False),
        (33422, "B", 4, (0, 1, 1, 2), False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 1, 0, 0), False),
        (50708, "s", 0, "raw-sr Migration Fixture", False),
        (50713, "H", 2, (2, 2), False),
        (50714, "H", 4, (64, 72, 80, 88), False),
        (50717, "I", 1, white, False),
        (50721, "2i", 9, (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1), False),
        (50728, "2I", 3, (2, 3, 1, 1, 3, 4), False),
        (50778, "H", 1, 21, False),
    ]
    paths, sensors = [], []
    for i, ((dx, dy), name) in enumerate(zip(CAPTURE_OFFSETS, names)):
        noise = ((53 * yr + 67 * xr + 97 * i + xr * yr) % 13) - 6
        values = np.take_along_axis(scene(xr + dx, yr + dy), channels[..., None], axis=2)[..., 0]
        sensor = np.rint(black + values * (white - black) + noise).astype(np.uint16)
        if i == 0:
            sensor[6, 6], sensor[7, 7] = white, 19
        path = directory / name
        tifffile.imwrite(path, sensor, photometric=32803, metadata=None, extratags=tags)
        paths.append(path)
        sensors.append(sensor)
    oriented_path = directory / ORIENTED_NAME
    tifffile.imwrite(oriented_path, sensors[0], photometric=32803, metadata=None,
                     extratags=[*tags, (274, "H", 1, ORIENTED_TAG, False)])
    return paths, np.stack(sensors), oriented_path


def raw_case(paths, sensor, oriented_path):
    visible, patterns = [], []
    for path in paths:
        with rawpy.imread(str(path)) as raw:
            visible.append(raw.raw_image_visible.copy())
            patterns.append(raw.raw_pattern.copy())
    np.testing.assert_array_equal(visible, sensor)
    pattern = patterns[0]

    full = load_raw_linear(str(paths[0]))
    cropped = load_raw_linear(str(paths[0]), roi=RAW_ROI)
    cfa = load_cfa_frame(str(paths[0]), roi=RAW_ROI)
    cfa_no_wb = load_cfa_frame(str(paths[0]), roi=RAW_ROI, apply_wb=False)
    orientation_input = visible[0][:7, :10]
    oriented = [orient_mosaic(orientation_input, pattern, flip) for flip in range(8)]
    with rawpy.imread(str(oriented_path)) as raw:
        assert raw.sizes.flip == ORIENTED_FLIP
        np.testing.assert_array_equal(raw.raw_image_visible, visible[0])
        oriented_sensor, oriented_pattern = orient_mosaic(
            raw.raw_image_visible, raw.raw_pattern, raw.sizes.flip,
        )
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
        white = float(raw.white_level)
        phase_black = np.tile(black[oriented_pattern],
                              (oriented_sensor.shape[0] // 2, oriented_sensor.shape[1] // 2))
        oriented_mosaic = np.clip((oriented_sensor - phase_black) / (white - phase_black), 0, 1)
        oriented_saturated = oriented_sensor >= 0.995 * white
    oriented_full = load_raw_linear(str(oriented_path))
    oriented_crop = load_raw_linear(str(oriented_path), roi=RAW_ROI)
    x, y, w, h = RAW_ROI
    assert np.count_nonzero(full.saturated) == 1
    assert cropped.saturated is None
    options = {
        "paths": list(FRAME_NAMES),
        "capture_offsets": CAPTURE_OFFSETS,
        "roi": RAW_ROI,
        "loose_cfa_meta": cfa.meta,
        "loaded_meta": full.meta,
        "cropped_saturation_is_none": cropped.saturated is None,
        "oriented_path": ORIENTED_NAME,
        "oriented_exif": ORIENTED_TAG,
    }
    arrays = {
        "sensor": sensor,
        "sensor_pattern": pattern,
        "sensor_patterns_per_frame": np.stack(patterns),
        "sensor_mosaics_no_wb": np.stack([
            load_cfa_frame(str(path), apply_wb=False).mosaic for path in paths
        ]),
        "full_rgb": full.rgb,
        "full_green": full.green,
        "full_mosaic": full.mosaic,
        "full_pattern": full.pattern,
        "full_saturated": full.saturated,
        "crop_rgb": cropped.rgb,
        "crop_mosaic": cropped.mosaic,
        "crop_pattern": cropped.pattern,
        "cfa_wb": cfa.mosaic,
        "cfa_no_wb": cfa_no_wb.mosaic,
        "cfa_pattern": cfa.pattern,
        "orientation_input": orientation_input,
        "orientation_patterns": np.stack([p for _, p in oriented]),
        "oriented_pattern": oriented_pattern,
        "oriented_mosaic_no_wb": oriented_mosaic,
        "oriented_saturated": oriented_saturated,
        "oriented_rgb": oriented_full.rgb,
        "oriented_crop_mosaic_no_wb": oriented_mosaic[y:y + h, x:x + w],
        "oriented_crop_pattern": oriented_crop.pattern,
        "oriented_crop_rgb": oriented_crop.rgb,
    }
    arrays.update({f"orientation_flip_{i}": m for i, (m, _) in enumerate(oriented)})
    return options, arrays


def alignment_case():
    y, x = np.indices(RAW_SIZE)
    texture = np.random.default_rng(32136).normal(size=RAW_SIZE).astype(np.float32)
    ref = (0.3 * cv2.GaussianBlur(texture, (0, 0), 1.0)
           + 0.4 + 0.4 * scene(x, y)[..., 1].astype(np.float32))
    truth = np.array([
        [[1, 0, 1.65], [0, 1, -1.30], [0, 0, 1]],
        [[1.018, -0.032, 2.8], [0.020, 0.976, -0.85], [0.00036, -0.00051, 1]],
    ], dtype=np.float64)
    h, w = ref.shape
    mov = np.stack([
        cv2.warpPerspective(ref, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        for matrix in truth
    ])
    translation = np.array([estimate_translation(ref, frame) for frame in mov])
    transforms = np.stack([
        estimate_homography(ref, frame, seed=tuple(seed))
        for frame, seed in zip(mov, translation)
    ])
    zncc = np.array([_alignment_score(ref, frame, W) for frame, W in zip(mov, transforms)])
    residual = np.array([
        _alignment_residual_px(ref, frame, W) for frame, W in zip(mov, transforms)
    ])
    np.testing.assert_allclose(translation[0], -truth[0, :2, 2], atol=0.35, rtol=0)
    assert np.min(zncc) > 0.95
    assert np.any(np.abs(transforms[1, 2, :2]) > 1e-4)
    points = projection_points(w, h)
    projected = project_points(points, transforms)
    expected = project_points(points, truth)
    np.testing.assert_allclose(projected, expected, atol=0.25, rtol=0)
    ratio = 2.5
    return {"ratio": ratio}, {
        "reference_green": ref,
        "moving_green": mov,
        "truth_ref_to_frame": truth,
        "translation": translation,
        "ref_to_frame": transforms,
        "reference_points_xy": points,
        "projected_frame_points_xy": projected,
        "zncc": zncc,
        "residual_px": residual,
        "drizzle_frame_to_hr": np.stack([to_drizzle_matrix(W, ratio) for W in transforms]),
    }


def projection_points(w, h):
    return np.array([(1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2), (w / 2, h / 2)])


def project_points(points, transforms):
    return np.stack([cv2.perspectiveTransform(points[None], W)[0] for W in transforms])


def solver_case():
    ratio = 2.0
    lr_shape = (18, 24)
    hr_shape = (36, 48)
    y, x = np.indices(hr_shape, dtype=np.float32)
    truth = scene(x * 0.74, y * 0.81).astype(np.float32)
    init = cv2.GaussianBlur(truth, (0, 0), 1.5) * np.float32(0.86)
    pattern = np.array([[2, 3], [1, 0]], dtype=np.int8)
    transforms = np.tile(np.eye(3), (len(CAPTURE_OFFSETS), 1, 1))
    transforms[:, :2, 2] = -np.asarray(CAPTURE_OFFSETS)
    transforms[-1, 2, :2] = (0.0007, -0.0004)
    colour_matrix = np.array([[0.89, 0.08, 0.03], [0.05, 0.91, 0.04], [0.02, 0.12, 0.86]])
    sigmas = [0.55, 0.46, 0.63]
    weights = np.array([1.0, 0.8, 1.15, 1.05])
    model = MAPForwardModel(transforms, ratio, lr_shape, hr_shape, pattern, sigmas, colour_matrix)
    forward = np.stack(model.forward(truth))
    k, row, col = np.indices(forward.shape, dtype=np.int32)
    residual = (((17 * k + 13 * row + 31 * col) % 37) - 18).astype(np.float32) / 80
    adjoint = model.adjoint(residual)
    np.testing.assert_allclose(
        np.sum(forward * residual, dtype=np.float64),
        np.sum(truth * adjoint, dtype=np.float64),
        rtol=0, atol=2e-6,
    )
    mosaics = forward + np.float32(0.02) * residual
    common = {
        "lens_sigma_lr": sigmas,
        "equalize_green": False,
        "discrepancy_adapt": False,
        "max_iter": 12,
        "env_tol": None,
        "tol": 0.0,
        "use_gpu": False,
    }
    solved = map_super_resolution(
        init, mosaics, transforms, ratio, pattern, weights,
        colour_matrix=colour_matrix, mode="wp13", **common,
    )
    precise_opts = {"first_iter": 8, "cross_validate": False, "local": False, "reject": False}
    precise = map_super_resolution(
        init, mosaics, transforms, ratio, pattern, weights,
        colour_matrix=colour_matrix, mode="precise", precise_kwargs=precise_opts, **common,
    )
    assert np.mean((solved.hr - truth) ** 2) < np.mean((init - truth) ** 2)
    assert np.mean((precise.hr - truth) ** 2) < np.mean((init - truth) ** 2)
    points = projection_points(lr_shape[1], lr_shape[0])
    return {"ratio": ratio, "common": common, "precise_kwargs": precise_opts}, {
        "truth_hr": truth,
        "init_hr": init,
        "pattern": pattern,
        "ref_to_frame": transforms,
        "colour_matrix": colour_matrix,
        "weights": weights,
        "psf_kernel_r": model.k1d_rgb[0],
        "psf_kernel_g": model.k1d_rgb[1],
        "psf_kernel_b": model.k1d_rgb[2],
        "forward": forward,
        "adjoint_input": residual,
        "adjoint": adjoint,
        "mosaics": mosaics,
        "wp13_hr": solved.hr,
        "precise_hr": precise.hr,
        "precise_ref_to_frame": np.stack(precise.transforms),
        "reference_points_xy": points,
        "precise_projected_frame_points_xy": project_points(points, precise.transforms),
    }


def read_tiff(path):
    with tifffile.TiffFile(path) as image:
        assert len(image.pages) == 1
        page = image.pages[0]
        assert page.photometric.name == "RGB"
        assert page.planarconfig.name == "CONTIG"
        assert page.bitspersample == 16
        assert page.samplesperpixel == 3
        pixels = page.asarray()
    assert pixels.dtype == np.uint16
    return pixels


def tiff_case(directory):
    values = np.array([
        -0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.15, 0.031, 0.072, 0.124, 0.263, 0.492,
        0.5 / 65535, 1.5 / 65535, 2.5 / 65535, 3.5 / 65535, 0.4555, 0.4556,
        0.11001, 0.268, 0.0962, 0.5784, 0.6282, 0.99995,
    ], dtype=np.float32).reshape(2, 4, 3)
    master, baked = (directory / f"{name}.tiff" for name in ("master", "baked"))
    exporter = Exporter()
    original = values.copy()
    exporter.export_linear(values, str(master))
    exporter.export_baked(values, str(baked), ViewTransform(**VIEW))
    np.testing.assert_array_equal(values, original)
    identity = {"gamma": 1.0, "brightness": 0.0, "contrast": 1.0}
    identity_linear = np.asarray([
        -0.2, 0.0, 1.15, 64.5 / 255, 126.5 / 255, 127.5 / 255,
        128.5 / 255, 192.5 / 255, 254.5 / 255, 0.031, 0.492, 0.99995,
    ], dtype=np.float32).reshape(2, 2, 3)
    identity_rgb8 = apply_view(identity_linear, **identity)
    np.testing.assert_array_equal(identity_rgb8[0, 1], [65, 127, 128])
    return {"view_transform": VIEW, "identity_view": identity}, {
        "linear": values,
        "master_u16": read_tiff(master),
        "baked_u16": read_tiff(baked),
        "identity_linear": identity_linear,
        "identity_rgb8": identity_rgb8,
    }


def request_json(client, method, route, body=None):
    response = client.request(method, route, json=body)
    response.raise_for_status()
    return response.json()


def decode_png(data_url):
    header, encoded = data_url.split(",", 1)
    assert header == "data:image/png;base64"
    encoded_bytes = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
    return cv2.cvtColor(cv2.imdecode(encoded_bytes, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def pipeline_case(paths, roi, directory):
    session.clear_cache()
    session.clear_frame_ids()
    paths = [str(path) for path in paths]
    body = {"paths": paths, "target_roi": list(roi), "sr_ratio": 2.0}
    search_area = [roi[0] - 4, roi[1] - 4, roi[2] + 8, roi[3] + 8]
    process_options = {"registration": "homography", "use_opencl": False, "robust_fusion": False}
    arrays = {}
    with TestClient(app, base_url="http://127.0.0.1") as client:
        files = request_json(client, "POST", "/api/session/files", {"paths": paths})
        assert not files["rejected"], files["rejected"]
        assert len(files["frames"]) == 4
        analyze = request_json(
            client, "POST", "/api/analyze", {**body, "search_area": search_area},
        )
        job_id = request_json(client, "POST", "/api/process", {**body, **process_options})["job_id"]
        job_url = f"/api/jobs/{job_id}"
        start = time.monotonic()
        while time.monotonic() - start < 90:
            status = request_json(client, "GET", job_url)
            if status["state"] in ("done", "error", "cancelled"):
                break
            time.sleep(0.02)
        assert status["state"] == "done", status
        result = request_json(client, "GET", f"{job_url}/result")
        rendered = request_json(client, "POST", f"{job_url}/render", VIEW)
        for kind in ("master", "baked"):
            output = directory / f"pipeline-{kind}.tiff"
            request_json(client, "POST", "/api/export", {
                "job_id": job_id, "kind": kind, "output_path": str(output), "view_transform": VIEW,
            })
            arrays[f"{kind}_u16"] = read_tiff(output)
    report = result["report"]
    assert report["total_frames"] == 4
    assert report["metrics"]["fusion"] == "demosaic_drizzle"
    assert report["hr_shape"] == [roi[3] * 2, roi[2] * 2, 3]
    assert report["used_frames"] >= 2
    metrics = report["metrics"]
    alignment = result["alignment"]
    per_frame = alignment["per_frame"]
    assert [f["id"] for f in per_frame] == [f["id"] for f in files["frames"]]
    flags = [f["used"] for f in per_frame]
    assert sum(flags) == report["used_frames"]
    job = manager.get(job_id)
    assert job is not None
    points = projection_points(roi[2], roi[3])
    arrays.update({
        "linear_hr": job.data["hr"],
        "linear_before": job.data["before_rgb"],
        "coverage": job.data["coverage"],
        "ref_to_frame": np.stack(job.data["transforms"]),
        "reference_points_xy": points,
        "projected_frame_points_xy": project_points(points, job.data["transforms"]),
        "weights": np.array(job.data["weights"]),
        "preview_rgb": np.stack([decode_png(f["preview"]) for f in files["frames"]]),
        "sharpness": np.array([f["sharpness"] for f in files["frames"]]),
        "analyze_shifts": np.asarray(analyze["motion"]["shifts"], dtype=np.float64),
        "analyze_ratios": np.array([analyze["sr_ratio"][key]
                                    for key in ("requested", "achievable", "coverage_fraction")]),
        "alignment_shift": np.array([f["shift"] for f in per_frame]),
        "alignment_zncc": np.array([f["zncc"] for f in per_frame]),
        "alignment_residual_px": np.array([f["residual"] for f in per_frame]),
        "alignment_summary": np.array([alignment[k] for k in ("score", "mean_zncc", "min_zncc")]),
        "alignment_map_rgb": decode_png(alignment["map"]),
    })
    for prefix, images in (("default", result["images"]), ("rendered", rendered)):
        for key in ("fused", "before"):
            arrays[f"{prefix}_{key}_rgb"] = decode_png(images[key])
    reference = paths[metrics["reference_index"]]
    before_dcb = load_raw_linear(reference, roi=tuple(roi)).rgb
    height, width = report["hr_shape"][:2]
    enlarged = cv2.resize(before_dcb, (width, height), interpolation=cv2.INTER_CUBIC)
    arrays["linear_before_dcb"] = before_dcb
    arrays["default_before_dcb_rgb"] = apply_view(enlarged, **result["view_transform"])
    arrays["rendered_before_dcb_rgb"] = apply_view(enlarged, **VIEW)
    return {
        "request": {**body, **process_options, "paths": [Path(path).name for path in paths]},
        "analyze_search_area": search_area,
        "render_view": VIEW,
        "initial_view": result["view_transform"],
        "dimensions_hw": [[f["height"], f["width"]] for f in files["frames"]],
        "blurry": [f["blurry"] for f in files["frames"]],
        "analyze_usable": analyze["per_frame_usable"],
        "alignment_level": alignment["level"],
        "frame_ids": [f["id"] for f in per_frame],
        "used": flags,
        "roi": report["roi"],
        "roi_clipped": report["roi_clipped"],
        "hr_shape": report["hr_shape"],
        "fusion": metrics["fusion"],
        "registration_engine": metrics["registration_engine"],
        "reference_index": metrics["reference_index"],
        "ibp_iterations": metrics["ibp_iterations"],
    }, arrays


TOLERANCES = {
    "raw": {
        "full_rgb": 1 / 65535, "full_green": 1 / 65535, "crop_rgb": 1 / 65535,
        "full_mosaic": 3e-5, "crop_mosaic": 3e-5, "cfa_wb": 2e-7, "cfa_no_wb": 2e-7,
        "sensor_mosaics_no_wb": 2e-7, "oriented_mosaic_no_wb": 2e-7,
        "oriented_crop_mosaic_no_wb": 2e-7,
        "oriented_rgb": 1 / 65535, "oriented_crop_rgb": 1 / 65535,
    },
    "alignment": {
        "reference_green": 2e-7, "moving_green": 2e-7, "translation": 0.02,
        "ref_to_frame": 0.015, "drizzle_frame_to_hr": 0.04, "zncc": 0.001, "residual_px": 0.02,
        "projected_frame_points_xy": 0.06,
    },
    "solver": {
        "truth_hr": 2e-7, "init_hr": 4e-7, "mosaics": 2e-6,
        "psf_kernel_r": 2e-7, "psf_kernel_g": 2e-7, "psf_kernel_b": 2e-7,
        "forward": 2e-6, "adjoint": 2e-6, "wp13_hr": 8e-4,
        "precise_hr": 0.002, "precise_ref_to_frame": 0.025,
        "precise_projected_frame_points_xy": 0.06,
    },
    "tiff": {"baked_u16": 1},
    "pipeline": {
        "linear_hr": 0.0015, "linear_before": 1 / 65535, "linear_before_dcb": 1 / 65535,
        "coverage": 0.015,
        "ref_to_frame": 0.02, "weights": 0.008, "preview_rgb": 1, "sharpness": 0.15,
        "projected_frame_points_xy": 0.06,
        "analyze_shifts": 0.02, "analyze_ratios": 0.02, "alignment_shift": 0.02,
        "alignment_zncc": 0.002, "alignment_residual_px": 0.02, "alignment_map_rgb": 3,
        "alignment_summary": 0.01,
        "default_fused_rgb": 2, "default_before_rgb": 1, "rendered_fused_rgb": 2,
        "default_before_dcb_rgb": 1, "rendered_before_dcb_rgb": 1,
        "rendered_before_rgb": 1, "master_u16": 99, "baked_u16": 150,
    },
}


def json_text(data):
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"


def verify_case(path, arrays, atol):
    with np.load(path, allow_pickle=False) as expected:
        assert set(expected.files) == set(arrays), (path, expected.files, list(arrays))
        for name, actual in arrays.items():
            ref = expected[name]
            label = f"{path.name}:{name}"
            assert ref.dtype == actual.dtype, (label, ref.dtype, actual.dtype)
            assert ref.shape == actual.shape, (label, ref.shape, actual.shape)
            if name in atol:
                np.testing.assert_allclose(
                    actual.astype(np.float64), ref.astype(np.float64),
                    atol=atol[name], rtol=0, equal_nan=False, err_msg=label,
                )
            else:
                np.testing.assert_array_equal(actual, ref, err_msg=label)


def generate(directory, fixtures, write):
    paths, sensor, oriented_path = write_burst(directory)
    burst_directory = directory / "burst"
    burst_directory.mkdir()
    burst, burst_seed = write_stable_burst(burst_directory)
    burst_inputs = burst if write else [fixtures / path.name for path in burst]
    fixture_inputs = paths if write else [fixtures / path.name for path in paths]
    cases = {
        "raw": raw_case(fixture_inputs, sensor, oriented_path if write else fixtures / ORIENTED_NAME),
        "alignment": alignment_case(),
        "solver": solver_case(),
        "tiff": tiff_case(directory),
        "pipeline": pipeline_case(burst_inputs, PIPELINE_ROI, directory),
    }
    cases["pipeline"][0]["burst"] = {
        "seed": burst_seed, "noise": STABILITY_NOISE, "trials": STABILITY_TRIALS,
        "pose_shift_limit_px": STABILITY_LIMIT_PX,
    }
    provenance = {
        "core_revision": CORE_REVISION,
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "rawpy": rawpy.__version__,
        "libraw": list(rawpy.libraw_version),
        "scipy": scipy.__version__,
        "tifffile": tifffile.__version__,
        "fastapi": fastapi_version,
    }
    manifest = {
        "schema": 1,
        "generated_with": provenance,
        "cases": {
            case: {"parameters": options, "absolute_tolerance": TOLERANCES[case]}
            for case, (options, _) in cases.items()
        },
    }
    for case, (_, arrays) in cases.items():
        assert TOLERANCES[case].keys() <= arrays.keys()
        for name, array in arrays.items():
            assert np.isfinite(array).all(), (case, name)
    if write:
        fixtures.mkdir(parents=True, exist_ok=True)
        (fixtures / "manifest.json").write_text(json_text(manifest), encoding="utf-8")
        for path in (*paths, *burst, oriented_path, directory / "master.tiff", directory / "baked.tiff"):
            (fixtures / path.name).write_bytes(path.read_bytes())
    else:
        frozen = json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))
        assert frozen["schema"] == manifest["schema"]
        assert frozen["generated_with"]["core_revision"] == CORE_REVISION
        assert frozen["cases"] == json.loads(json_text(manifest["cases"]))
        for fixture_input, path in zip((*fixture_inputs, *burst_inputs, fixtures / ORIENTED_NAME),
                                       (*paths, *burst, oriented_path)):
            with tifffile.TiffFile(fixture_input) as saved, tifffile.TiffFile(path) as generated:
                np.testing.assert_array_equal(saved.asarray(), generated.asarray())
                for code in (271, 272, 33421, 33422, 50706, 50707, 50708, 50713, 50714, 50717,
                             50721, 50728, 50778):
                    assert saved.pages[0].tags[code].value == generated.pages[0].tags[code].value
                if path == oriented_path:
                    assert saved.pages[0].tags[274].value == generated.pages[0].tags[274].value
        with np.load(fixtures / "tiff.npz", allow_pickle=False) as tiff:
            for kind in ("master", "baked"):
                np.testing.assert_array_equal(read_tiff(fixtures / f"{kind}.tiff"),
                                              tiff[f"{kind}_u16"])
    for case, (_, arrays) in cases.items():
        path = fixtures / f"{case}.npz"
        if write:
            np.savez_compressed(path, **arrays)
        else:
            verify_case(path, arrays, TOLERANCES[case])
        print(f"{'recorded' if write else 'verified'}: {case}")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--real-raw-dir", type=Path)
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    cv2.ocl.setUseOpenCL(False)
    with TemporaryDirectory(prefix="raw-sr-parity-") as tmp:
        directory = Path(tmp)
        if args.real_raw_dir is None:
            generate(directory, args.fixtures, args.write)
        else:
            paths = sorted(p.resolve() for p in args.real_raw_dir.iterdir()
                           if p.is_file() and p.suffix.lower() == ".dng")[:4]
            if len(paths) != 4:
                parser.error("--real-raw-dir must contain at least four DNG files")
            with rawpy.imread(str(paths[0])) as raw:
                width, height = raw.sizes.width, raw.sizes.height
                if raw.sizes.flip & 4:
                    width, height = height, width
            w, h = min(width, 160), min(height, 128)
            params, _ = pipeline_case(paths, ((width - w) // 2, (height - h) // 2, w, h), directory)
            print(f"verified private DNG pipeline: {sum(params['used'])}/4 frames used, "
                  f"output {params['hr_shape']}, alignment {params['alignment_level']} "
                  f"({params['registration_engine']})")


if __name__ == "__main__":
    main()
