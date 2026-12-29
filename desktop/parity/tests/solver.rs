use nalgebra::Matrix3;
use raw_sr_engine::{
    CancellationToken, Control, Progress, RgbImage, Roi, Stage,
    alignment::Registration,
    raw::{CfaPattern, RawFrame},
    sr::{self, Acceleration, ProcessOptions, RobustFusion, Solver},
};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::support::{Check, Fixture, count, number, project, synthetic_metadata};

const KEYS: &[&str] = &[
    "truth_hr",
    "init_hr",
    "pattern",
    "ref_to_frame",
    "colour_matrix",
    "weights",
    "psf_kernel_r",
    "psf_kernel_g",
    "psf_kernel_b",
    "forward",
    "adjoint_input",
    "adjoint",
    "mosaics",
    "wp13_hr",
    "precise_hr",
    "precise_ref_to_frame",
    "reference_points_xy",
    "precise_projected_frame_points_xy",
];

fn mse(image: &RgbImage, truth: &RgbImage) -> f64 {
    assert_eq!((image.width, image.height), (truth.width, truth.height));
    let image = image.pixels.as_flattened();
    let truth = truth.pixels.as_flattened();
    assert_eq!(image.len(), truth.len());
    image
        .iter()
        .zip(truth)
        .map(|(&actual, &expected)| (f64::from(actual) - f64::from(expected)).powi(2))
        .sum::<f64>()
        / truth.len() as f64
}

#[test]
fn measurement_operator_matches_python_forward_and_adjoint() {
    let mut fixture = Fixture::open("solver", KEYS);
    let mut check = Check::new("solver/operator");
    let pattern = CfaPattern {
        width: 2,
        height: 2,
        channels: fixture.values::<i8>("pattern", &[2, 2]).into_iter()
            .map(|c| if c == 3 { 1 } else { c as u8 }).collect(),
    };
    let transforms = fixture.matrices("ref_to_frame", 4);
    let matrix = fixture.values::<f64>("colour_matrix", &[3, 3]);
    let colour = std::array::from_fn(|y| std::array::from_fn(|x| matrix[y * 3 + x]));
    let operator = sr::operator::MeasurementOperator::new(
        (24, 18), (48, 36), 2.0, &pattern, &transforms, [0.55, 0.46, 0.63], colour,
    ).unwrap();
    for (i, name) in ["psf_kernel_r", "psf_kernel_g", "psf_kernel_b"].iter().enumerate() {
        let values = fixture.values::<f32>(name, &[operator.kernels()[i].len()]);
        check.compare_values(name, &operator.kernels()[i], values, fixture.limit(name));
    }
    let truth = fixture.image("truth_hr", 36, 48);
    let forward = operator.forward(&truth).unwrap().into_iter().flatten().collect::<Vec<_>>();
    check.compare(&mut fixture, "forward", &[4, 18, 24], &forward);
    let residual = fixture.values::<f32>("adjoint_input", &[4, 18, 24]);
    let residual: Vec<_> = residual.chunks_exact(18 * 24).map(<[f32]>::to_vec).collect();
    let adjoint = operator.adjoint(&residual).unwrap();
    check.image(&mut fixture, "adjoint", &adjoint);
    let lhs: f64 = forward.iter().zip(residual.iter().flatten()).map(|(&x, &y)| x as f64 * y as f64).sum();
    let rhs: f64 = truth.pixels.as_flattened().iter().zip(adjoint.pixels.as_flattened())
        .map(|(&x, &y)| x as f64 * y as f64).sum();
    check.equal("adjoint identity", (lhs - rhs).abs() < 2e-6, true);
    check.finish();
}

#[test]
fn controlled_wp13_matches_python() {
    let mut fixture = Fixture::open("solver", KEYS);
    let mut check = Check::new("solver/controlled");
    let shapes: &[(&str, &[usize])] = &[
        ("forward", &[4, 18, 24]),
        ("adjoint_input", &[4, 18, 24]),
        ("adjoint", &[36, 48, 3]),
        ("wp13_hr", &[36, 48, 3]),
        ("psf_kernel_r", &[11]),
        ("psf_kernel_g", &[9]),
        ("psf_kernel_b", &[11]),
    ];
    for &(name, shape) in shapes {
        let values = fixture.values::<f32>(name, shape);
        assert!(values.iter().all(|value| value.is_finite()), "{name}");
    }
    let transforms = fixture.matrices("ref_to_frame", 4);
    let weights = fixture.values::<f64>("weights", &[4]);
    assert!(
        weights
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
    );
    let initial = fixture.image("init_hr", 36, 48);
    let observations = fixture.values::<f32>("mosaics", &[4, 18, 24]);
    let mosaics = observations.chunks_exact(18*24).map(<[f32]>::to_vec).collect::<Vec<_>>();
    let pattern = CfaPattern { width: 2, height: 2, channels: fixture.values::<i8>("pattern", &[2, 2])
        .into_iter().map(|c| if c == 3 { 1 } else { c as u8 }).collect() };
    let matrix = fixture.values::<f64>("colour_matrix", &[3, 3]);
    let colour = std::array::from_fn(|y| std::array::from_fn(|x| matrix[y*3+x]));
    let input = sr::wp13::Inputs {
        initial: &initial, start: None, mosaics: &mosaics, lr_size: (24,18), pattern: &pattern,
        transforms: &transforms, weights: &weights, colour, ratio: 2.0,
        lens_sigma: [0.55,0.46,0.63], reference: 0, noise: None,
    };
    let options = sr::wp13::Options { iterations: 12, tolerance: 0.0, ..Default::default() };
    let solution = sr::wp13::solve(&input, &options, &Control::default()).unwrap();
    eprintln!("WP13 iterations {}, objective {}", solution.iterations, solution.objective);
    check.image(&mut fixture, "wp13_hr", &solution.image);
    let raw_frames = controlled_frames(&mut fixture);
    let process_options = ProcessOptions {
        ratio: 2.0,
        reference_index: Some(0),
        solver: Solver::Wp13,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(12),
        lens_sigma: Some([0.55,0.46,0.63]),
        ..Default::default()
    };
    let known = sr::KnownInputs { initial: &initial, transforms: &transforms, weights: &weights, first_iterations: 8 };
    let integrated = sr::reconstruct_with_inputs(&raw_frames, &process_options, &Control::default(), &known).unwrap();
    check.image(&mut fixture, "wp13_hr", &integrated.image);
    check.finish();
}

fn controlled_frames(fixture: &mut Fixture) -> Vec<RawFrame> {
    let (frames, height, width) = (4, 18, 24);
    let observations = fixture.values::<f32>("mosaics", &[frames, height, width]);
    assert!(observations.iter().all(|v| v.is_finite()));
    let cfa = CfaPattern {
        width: 2,
        height: 2,
        channels: fixture
            .values::<i8>("pattern", &[2, 2])
            .into_iter()
            .map(|code| match code {
                0..=2 => code as u8,
                3 => 1,
                _ => panic!("invalid CFA code {code}"),
            })
            .collect(),
    };
    let matrix = fixture.values::<f64>("colour_matrix", &[3, 3]);
    let inverse = Matrix3::from_row_slice(&matrix)
        .try_inverse()
        .expect("invertible colour matrix");
    let roi = Roi::full(width as u32, height as u32);
    let mut metadata = synthetic_metadata(roi, &cfa);
    metadata.camera_to_rgb =
        std::array::from_fn(|row| std::array::from_fn(|col| inverse[(row, col)] as f32));
    observations
        .chunks_exact(width * height)
        .map(|mosaic| RawFrame {
            metadata: metadata.clone(),
            roi,
            mosaic: mosaic.to_vec(),
            saturation: vec![false; mosaic.len()],
            cfa: cfa.clone(),
            demosaic_context: None,
        })
        .collect()
}

#[test]
#[cfg(feature = "gpu")]
fn legacy_map_gpu_matches_cpu_when_available() {
    let mut fixture = Fixture::open("solver", KEYS);
    let frames = controlled_frames(&mut fixture);
    for iterations in [Some(2), None] {
        let options = ProcessOptions {
            ratio: 2.0,
            reference_index: Some(0),
            solver: Solver::PreciseMap,
            acceleration: Acceleration::Cpu,
            robust_fusion: RobustFusion::Off,
            iterations,
            ..Default::default()
        };
        let cpu = sr::reconstruct(&frames, &options, &Control::default()).unwrap();
        let gpu = sr::reconstruct(&frames, &ProcessOptions { acceleration: Acceleration::Gpu, ..options }, &Control::default()).unwrap();
        eprintln!("GPU backend: {:?}, {}", gpu.metrics.backend, gpu.metrics.backend_reason);
        assert_eq!(gpu.metrics.backend, sr::Backend::Gpu, "GPU solve was not dispatched");
        let max = cpu.image.pixels.as_flattened().iter().zip(gpu.image.pixels.as_flattened())
            .map(|(a,b)| (a-b).abs()).fold(0.0f32, f32::max);
        eprintln!("GPU/CPU legacy MAP max image error: {max}");
        assert!(max < 2e-4);
    }
}

#[test]
fn supplied_start_transforms_and_weights_are_used_without_iterations() {
    let mut fixture = Fixture::open("solver", KEYS);
    let raw_frames = controlled_frames(&mut fixture);
    let transforms = fixture.matrices("ref_to_frame", 4);
    let weights = fixture.values::<f64>("weights", &[4]);
    let initial = fixture.image("init_hr", 36, 48);
    let options = ProcessOptions {
        ratio: 2.0,
        reference_index: Some(0),
        solver: Solver::PreciseMap,
        acceleration: Acceleration::Cpu,
        robust_fusion: RobustFusion::Off,
        iterations: Some(0),
        ..ProcessOptions::default()
    };
    let known = sr::KnownInputs { initial: &initial, transforms: &transforms, weights: &weights, first_iterations: 8 };
    let result = sr::reconstruct_with_inputs(&raw_frames, &options, &Control::default(), &known).unwrap();
    assert_eq!(result.weights, weights);
    for (actual, expected) in result.alignment.frames.iter().zip(&transforms) {
        assert_eq!(&actual.matrix, expected);
    }
    let max_error = result.image.pixels.as_flattened().iter().zip(initial.pixels.as_flattened())
        .map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_error < 2e-7, "initial RGB changed by {max_error}");
    let invalid = sr::KnownInputs { weights: &[], ..known };
    assert!(sr::reconstruct_with_inputs(&raw_frames, &options, &Control::default(), &invalid).is_err());
}

#[test]
fn precise_fixture_registration_is_measured_separately() {
    let mut fixture = Fixture::open("solver", KEYS);
    let raw_frames = controlled_frames(&mut fixture);
    let expected = fixture.matrices("ref_to_frame", 4);
    let points = fixture.values::<f64>("reference_points_xy", &[5, 2]);
    let actual = raw_sr_engine::alignment::register(
        &raw_frames,
        &raw_sr_engine::alignment::AlignmentOptions {
            mode: Registration::Homography,
            reference_index: Some(0),
        },
        &Control::default(),
    ).unwrap();
    let matrices = actual.frames.iter().map(|frame| frame.matrix).collect::<Vec<_>>();
    let predicted = project(&matrices, &points);
    let truth = project(&expected, &points);
    let largest = predicted.chunks_exact(2).zip(truth.chunks_exact(2))
        .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
        .fold(0.0f64, f64::max);
    eprintln!("separate registration maximum point error: {largest:.6} px");
    assert!(largest.is_finite());
}

#[test]
fn precise_sr_and_refined_projected_points() {
    let mut fixture = Fixture::open("solver", KEYS);
    let mut check = Check::new("solver/precise");
    let frames = 4;
    let raw_frames = controlled_frames(&mut fixture);
    let transforms = fixture.matrices("ref_to_frame", frames);
    let weights = fixture.values::<f64>("weights", &[frames]);
    let initial = fixture.image("init_hr", 36, 48);
    let mosaics = raw_frames.iter().map(|f| f.mosaic.clone()).collect::<Vec<_>>();
    let matrix = fixture.values::<f64>("colour_matrix", &[3, 3]);
    let colour = std::array::from_fn(|y| std::array::from_fn(|x| matrix[y*3+x]));
    let refined = AtomicBool::new(false);
    let progress = |event: Progress| {
        if event.stage == Stage::Refine {
            refined.store(true, Ordering::Relaxed);
        }
    };
    let token = CancellationToken::default();
    let known = sr::wp13::Inputs {
        initial: &initial,
        start: None,
        mosaics: &mosaics,
        lr_size: (24,18),
        pattern: &raw_frames[0].cfa,
        transforms: &transforms,
        weights: &weights,
        colour,
        ratio: number(&fixture.parameters["ratio"]),
        lens_sigma: [0.55,0.46,0.63],
        reference: 0,
        noise: None,
    };
    let options = sr::wp13::Options { iterations: count(&fixture.parameters["common"]["max_iter"]), tolerance:0.0, ..Default::default() };
    let result = sr::precise_map::solve(&known, &options, count(&fixture.parameters["precise_kwargs"]["first_iter"]), &Control::new(&token, &progress)).unwrap();
    check.equal("pose refinement ran", refined.load(Ordering::Relaxed), true);
    check.image(&mut fixture, "precise_hr", &result.image);
    let integrated_options = ProcessOptions {
        ratio: known.ratio, reference_index: Some(0), solver: Solver::PreciseMap,
        acceleration: Acceleration::Cpu, robust_fusion: RobustFusion::Off,
        iterations: Some(12), lens_sigma: Some(known.lens_sigma), ..Default::default()
    };
    let known_inputs = sr::KnownInputs {
        initial: &initial, transforms: &transforms, weights: &weights, first_iterations: 8,
    };
    let integrated = sr::reconstruct_with_inputs(&raw_frames, &integrated_options, &Control::default(), &known_inputs).unwrap();
    check.image(&mut fixture, "precise_hr", &integrated.image);
    let integrated_matrices = integrated.alignment.frames.iter().map(|f| f.matrix).collect::<Vec<_>>();
    check.compare(&mut fixture, "precise_ref_to_frame", &[frames,3,3], &integrated_matrices.iter().flatten().flatten().copied().collect::<Vec<_>>());
    let points = fixture.values::<f64>("reference_points_xy", &[5, 2]);
    check.compare(&mut fixture, "precise_projected_frame_points_xy", &[frames,5,2], &project(&integrated_matrices, &points));

    let transforms = result.transforms;
    let coeffs: Vec<_> = transforms.iter().flatten().flatten().copied().collect();
    check.compare(
        &mut fixture,
        "precise_ref_to_frame",
        &[frames, 3, 3],
        &coeffs,
    );
    let points = fixture.values::<f64>("reference_points_xy", &[5, 2]);
    check.compare(
        &mut fixture,
        "precise_projected_frame_points_xy",
        &[frames, 5, 2],
        &project(&transforms, &points),
    );

    let truth = fixture.image("truth_hr", 36, 48);
    let (initial_error, result_error) = (mse(&initial, &truth), mse(&result.image, &truth));
    eprintln!("solver/precise MSE: initial {initial_error:.8e}, Rust {result_error:.8e}");
    check.equal(
        "MSE improves over fixture starting image",
        result_error < initial_error,
        true,
    );
    check.finish();
}
