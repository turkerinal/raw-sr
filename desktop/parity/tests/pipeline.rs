use raw_sr_engine::{
    Control, RgbImage,
    alignment::{AlignmentOptions, Registration, register},
    export::{self, TiffKind},
    raw,
    sr::{self, Acceleration, Backend, ProcessOptions, RobustFusion, Solver},
};

use crate::support::{
    Check, Fixture, count, flags, number, paths, project, render, roi, tiff_rgb16, view,
};

const KEYS: &[&str] = &[
    "master_u16",
    "baked_u16",
    "linear_hr",
    "linear_before",
    "coverage",
    "ref_to_frame",
    "weights",
    "reference_points_xy",
    "projected_frame_points_xy",
    "preview_rgb",
    "sharpness",
    "analyze_shifts",
    "analyze_ratios",
    "alignment_shift",
    "alignment_zncc",
    "alignment_residual_px",
    "alignment_summary",
    "alignment_map_rgb",
    "default_fused_rgb",
    "default_before_rgb",
    "rendered_fused_rgb",
    "rendered_before_rgb",
    "linear_before_dcb",
    "default_before_dcb_rgb",
    "rendered_before_dcb_rgb",
];

fn bicubic_reference(image: &RgbImage, width: usize, height: usize) -> RgbImage {
    assert_eq!((width, height), (2 * image.width, 2 * image.height));
    let axis = |out: usize, input: usize| {
        let center = (out as isize - 1).div_euclid(2);
        let weights = if out % 2 == 0 {
            [-9.0, 67.0, 225.0, -27.0]
        } else {
            [-27.0, 225.0, 67.0, -9.0]
        };
        std::array::from_fn::<_, 4, _>(|tap| {
            let offset = (center + tap as isize - 1).clamp(0, input as isize - 1);
            (offset as usize, weights[tap] / 256.0)
        })
    };
    let columns: Vec<_> = (0..width).map(|x| axis(x, image.width)).collect();
    let rows: Vec<_> = (0..height).map(|y| axis(y, image.height)).collect();
    let mut pixels = Vec::with_capacity(width * height);
    for row in rows {
        for column in &columns {
            let mut pixel = [0.0; 3];
            for (y, wy) in row {
                for &(x, wx) in column {
                    for (output, value) in pixel.iter_mut().zip(image.pixels[y * image.width + x]) {
                        *output += wx * wy * value;
                    }
                }
            }
            pixels.push(pixel);
        }
    }
    RgbImage {
        width,
        height,
        pixels,
    }
}

#[test]
fn dng_burst_to_preview() {
    let mut fixture = Fixture::open("pipeline", KEYS);
    let mut check = Check::new("pipeline/previews");
    let paths = paths(&fixture.parameters["request"]["paths"]);
    let view = view(&fixture.parameters["initial_view"]);
    let mut pngs = Vec::new();
    let (height, width) = (40, 48);
    for (i, path) in paths.iter().enumerate() {
        let preview = raw::preview(path, width as u32, &Control::default()).unwrap();
        let dimensions = &fixture.parameters["dimensions_hw"][i];
        check.equal(
            "source dimensions",
            (
                preview.metadata.height as usize,
                preview.metadata.width as usize,
            ),
            (count(&dimensions[0]), count(&dimensions[1])),
        );
        check.equal(
            "preview dimensions",
            (preview.image.height, preview.image.width),
            (height, width),
        );
        let image = RgbImage {
            width: preview.image.width,
            height: preview.image.height,
            pixels: preview
                .image
                .pixels
                .into_iter()
                .map(|pixel| pixel.map(|value| 4.0 * value))
                .collect(),
        };
        pngs.extend(render(&image, view));
    }
    check.compare(
        &mut fixture,
        "preview_rgb",
        &[paths.len(), height, width, 3],
        &pngs,
    );
    check.finish();
}

#[test]
fn synthetic_pose_error_is_measured_at_roi_center() {
    let fixture = Fixture::open("pipeline", KEYS);
    let request = &fixture.parameters["request"];
    let target = roi(&request["target_roi"]);
    let options = ProcessOptions {
        roi: Some(target),
        ratio: number(&request["sr_ratio"]),
        registration: Registration::Homography,
        solver: Solver::DrizzleIbp,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(0),
        ..ProcessOptions::default()
    };
    let result = sr::process(&paths(&request["paths"]), &options, &Control::default()).unwrap();
    assert_eq!(result.alignment.reference_index, 0);
    let matrix = result.alignment.frames[2].matrix;
    let (x, y) = ((target.width - 1) as f64 / 2.0, (target.height - 1) as f64 / 2.0);
    let projected = project(&[matrix], &[x, y]);
    let error = (projected[0] - x - 0.51).hypot(projected[1] - y + 0.31);
    eprintln!("third synthetic capture center displacement error: {error:.6} px");
    assert!(error < 0.1);
}

#[test]
fn reference_image_matches_python_dcb() {
    let mut fixture = Fixture::open("pipeline", KEYS);
    let request = &fixture.parameters["request"];
    let paths = paths(&request["paths"]);
    let target = roi(&request["target_roi"]);
    let index = count(&fixture.parameters["reference_index"]);
    let frame = raw::decode(&paths[index], Some(target), &Control::default()).unwrap();
    let options = ProcessOptions {
        ratio: number(&request["sr_ratio"]),
        reference_index: Some(0),
        solver: Solver::DrizzleIbp,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(0),
        ..ProcessOptions::default()
    };
    let result = sr::reconstruct(&[frame], &options, &Control::default()).unwrap();
    let mut check = Check::new("pipeline/reference_dcb");
    check.image(&mut fixture, "linear_before_dcb", &result.reference);
    check.finish();
}

#[test]
fn reference_poses_isolate_drizzle_and_ibp_from_registration() {
    let mut fixture = Fixture::open("pipeline", KEYS);
    let request = &fixture.parameters["request"];
    let paths = paths(&request["paths"]);
    let target = roi(&request["target_roi"]);
    let options = ProcessOptions {
        roi: Some(target),
        ratio: number(&request["sr_ratio"]),
        registration: Registration::Homography,
        solver: Solver::DrizzleIbp,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(count(&fixture.parameters["ibp_iterations"])),
        ..ProcessOptions::default()
    };
    let control = Control::default();
    let decoded: Vec<_> = paths.iter().map(|path| raw::decode(path, Some(target), &control).unwrap()).collect();
    let result = sr::reconstruct(&decoded, &options, &control).unwrap();
    let expected_matrices = fixture.matrices("ref_to_frame", paths.len());
    let mut alignment = result.alignment;
    for (frame, matrix) in alignment.frames.iter_mut().zip(expected_matrices) {
        frame.matrix = matrix;
    }
    let isolated = sr::reconstruct_with_alignment(&decoded, &options, &control, &alignment).unwrap();
    let mut check = Check::new("pipeline/isolated");
    check.image(&mut fixture, "linear_hr", &isolated.image);
    check.compare(&mut fixture, "coverage", &[isolated.image.height, isolated.image.width], &isolated.coverage);
    check.finish();
}

#[test]
fn dng_burst_to_drizzle_ibp_png_and_tiff() {
    let mut fixture = Fixture::open("pipeline", KEYS);
    let mut check = Check::new("pipeline/process");
    let request = &fixture.parameters["request"];
    let paths = paths(&request["paths"]);
    let control = Control::default();
    assert_eq!(request["registration"], "homography");
    assert_eq!(request["use_opencl"], false);
    assert_eq!(request["robust_fusion"], false);
    assert_eq!(fixture.parameters["fusion"], "demosaic_drizzle");
    let target = roi(&request["target_roi"]);
    let ratio = number(&request["sr_ratio"]);
    let iterations = count(&fixture.parameters["ibp_iterations"]);
    let options = ProcessOptions {
        roi: Some(target),
        ratio,
        registration: Registration::Homography,
        reference_index: None,
        solver: Solver::DrizzleIbp,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(iterations),
        ..ProcessOptions::default()
    };
    let result = sr::process(&paths, &options, &control).unwrap();
    let expected_used = flags(&fixture.parameters["used"]);
    check.equal("ROI", result.roi, roi(&fixture.parameters["roi"]));
    check.equal(
        "ROI clipped",
        result.roi_clipped,
        fixture.parameters["roi_clipped"].as_bool().unwrap(),
    );
    check.equal("ratio", result.ratio, ratio);
    check.equal(
        "reference index",
        result.alignment.reference_index,
        count(&fixture.parameters["reference_index"]),
    );
    check.equal("backend", result.metrics.backend, Backend::Cpu);
    check.equal("IBP iterations", result.metrics.iterations, iterations);
    check.equal("robust fusion", result.metrics.robust_fusion, false);
    check.equal("total frames", result.metrics.total_frames, paths.len());
    check.equal(
        "kept frame count",
        result.metrics.used_frames,
        expected_used.iter().filter(|&&used| used).count(),
    );
    let used: Vec<_> = result
        .alignment
        .frames
        .iter()
        .map(|frame| frame.used)
        .collect();
    check.equal("per-frame keep decisions", &used, &expected_used);

    let image = &result.image;
    let shape = [image.height, image.width, 3];
    check.equal(
        "HR dimensions",
        shape,
        std::array::from_fn(|i| count(&fixture.parameters["hr_shape"][i])),
    );
    check.image(&mut fixture, "linear_hr", image);
    check.image(&mut fixture, "linear_before_dcb", &result.reference);
    let coverage = fixture.values::<f32>("coverage", &[image.height, image.width]);
    assert!(
        coverage
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    );
    let fraction =
        coverage.iter().filter(|&&weight| weight > 1e-6).count() as f64 / coverage.len() as f64;
    check.compare_values(
        "coverage fraction",
        &[result.metrics.coverage],
        [fraction],
        fixture.limit("coverage"),
    );
    check.compare(
        &mut fixture,
        "coverage",
        &[image.height, image.width],
        &result.coverage,
    );
    check.compare(
        &mut fixture,
        "weights",
        &[result.metrics.used_frames],
        &result.weights,
    );

    let matrices: Vec<_> = result
        .alignment
        .frames
        .iter()
        .filter(|frame| frame.used)
        .map(|frame| frame.matrix)
        .collect();
    let coeffs: Vec<_> = matrices.iter().flatten().flatten().copied().collect();
    check.compare(
        &mut fixture,
        "ref_to_frame",
        &[matrices.len(), 3, 3],
        &coeffs,
    );
    let points = fixture.values::<f64>("reference_points_xy", &[5, 2]);
    check.compare(
        &mut fixture,
        "projected_frame_points_xy",
        &[matrices.len(), 5, 2],
        &project(&matrices, &points),
    );

    let scores: Vec<_> = result
        .alignment
        .frames
        .iter()
        .map(|f| if f.used { f.zncc.clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let residuals: Vec<_> = result
        .alignment
        .frames
        .iter()
        .map(|f| if f.used { f.residual } else { 0.0 })
        .collect();
    check.compare(&mut fixture, "alignment_zncc", &[paths.len()], &scores);
    check.compare(
        &mut fixture,
        "alignment_residual_px",
        &[paths.len()],
        &residuals,
    );
    let summary = fixture.values::<f64>("alignment_summary", &[3]);
    let min_zncc = scores
        .iter()
        .zip(&used)
        .filter_map(|(&score, &used)| used.then_some(score))
        .reduce(f64::min)
        .expect("at least one kept frame");
    check.compare_values(
        "alignment mean and min ZNCC",
        &[result.metrics.mean_zncc, min_zncc],
        summary[1..].iter().copied(),
        fixture.limit("alignment_summary"),
    );

    let frames: Vec<_> = paths
        .iter()
        .map(|path| raw::decode(path, Some(target), &control).unwrap())
        .collect();
    let translations = register(
        &frames,
        &AlignmentOptions {
            mode: Registration::Translation,
            reference_index: Some(0),
        },
        &control,
    )
    .unwrap();
    let shifts: Vec<_> = translations
        .frames
        .iter()
        .zip(&used)
        .flat_map(|(frame, &used)| {
            if used {
                [-frame.matrix[0][2], -frame.matrix[1][2]]
            } else {
                [0.0; 2]
            }
        })
        .collect();
    check.compare(&mut fixture, "alignment_shift", &[paths.len(), 2], &shifts);

    let default_view = view(&fixture.parameters["initial_view"]);
    let rendered_view = view(&fixture.parameters["render_view"]);
    check.compare(
        &mut fixture,
        "default_fused_rgb",
        &shape,
        &render(image, default_view),
    );
    check.compare(
        &mut fixture,
        "rendered_fused_rgb",
        &shape,
        &render(image, rendered_view),
    );
    let before = bicubic_reference(&result.reference, image.width, image.height);
    check.compare(
        &mut fixture,
        "default_before_dcb_rgb",
        &shape,
        &render(&before, default_view),
    );
    check.compare(
        &mut fixture,
        "rendered_before_dcb_rgb",
        &shape,
        &render(&before, rendered_view),
    );
    let directory = tempfile::tempdir().unwrap();
    for (name, kind) in [
        ("master", TiffKind::Linear),
        ("baked", TiffKind::Baked(rendered_view)),
    ] {
        let path = directory.path().join(format!("{name}.tiff"));
        export::write_tiff(&path, image, kind).unwrap();
        let pixels = tiff_rgb16(&path, image.width, image.height);
        check.compare(&mut fixture, &format!("{name}_u16"), &shape, &pixels);
    }
    check.finish();
}
