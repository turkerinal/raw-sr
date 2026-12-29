use nalgebra::Matrix3;
use raw_sr_engine::alignment::{AlignmentOptions, Registration, register};
use raw_sr_engine::raw::{CfaPattern, RawFrame};
use raw_sr_engine::{Control, Roi};

use crate::support::{Check, Fixture, Homography, number, project, synthetic_metadata};

const KEYS: &[&str] = &[
    "reference_green",
    "moving_green",
    "truth_ref_to_frame",
    "translation",
    "ref_to_frame",
    "reference_points_xy",
    "projected_frame_points_xy",
    "zncc",
    "residual_px",
    "drizzle_frame_to_hr",
];

fn frame_to_hr(matrix: Homography, ratio: f64) -> [f32; 9] {
    let offset = 0.5 * (ratio - 1.0);
    let lr_to_hr = Matrix3::new(ratio, 0.0, offset, 0.0, ratio, offset, 0.0, 0.0, 1.0);
    let reference_to_frame = Matrix3::from_row_slice(matrix.as_flattened());
    let transform = lr_to_hr
        * reference_to_frame
            .try_inverse()
            .expect("invertible homography");
    std::array::from_fn(|i| (transform[(i / 3, i % 3)] / transform[(2, 2)]) as f32)
}

#[test]
fn subpixel_translation_homography_and_projected_points() {
    let mut fixture = Fixture::open("alignment", KEYS);
    let mut check = Check::new("alignment");
    let (width, height, moving) = (96, 80, 2);
    let reference = fixture.values::<f32>("reference_green", &[height, width]);
    let planes = fixture.values::<f32>("moving_green", &[moving, height, width]);
    let truth = fixture.matrices("truth_ref_to_frame", moving);
    let points = fixture.values::<f64>("reference_points_xy", &[5, 2]);
    let cfa = CfaPattern {
        width: 1,
        height: 1,
        channels: vec![1],
    };
    let roi = Roi::full(width as u32, height as u32);
    let metadata = synthetic_metadata(roi, &cfa);
    let frames: Vec<_> = std::iter::once(reference.as_slice())
        .chain(planes.chunks_exact(width * height))
        .map(|plane| {
            assert!(plane.iter().all(|value| value.is_finite()));
            RawFrame {
                metadata: metadata.clone(),
                roi,
                mosaic: plane.to_vec(),
                saturation: Vec::new(),
                cfa: cfa.clone(),
                demosaic_context: None,
            }
        })
        .collect();
    let align = |mode| {
        register(
            &frames,
            &AlignmentOptions {
                mode,
                reference_index: Some(0),
            },
            &Control::default(),
        )
        .unwrap()
    };
    let translations = align(Registration::Translation);
    let registration = align(Registration::Homography);
    check.equal("translation reference", translations.reference_index, 0);
    check.equal("homography reference", registration.reference_index, 0);
    check.equal("frame count", registration.frames.len(), frames.len());
    check.equal(
        "used",
        registration
            .frames
            .iter()
            .map(|frame| frame.used)
            .collect::<Vec<_>>(),
        vec![true; 3],
    );

    let offsets: Vec<_> = translations
        .frames
        .iter()
        .skip(1)
        .flat_map(|frame| [-frame.matrix[0][2], -frame.matrix[1][2]])
        .collect();
    check.compare(&mut fixture, "translation", &[moving, 2], &offsets);
    let matrices: Vec<_> = registration
        .frames
        .iter()
        .skip(1)
        .map(|frame| frame.matrix)
        .collect();
    let coeffs: Vec<_> = matrices.iter().flatten().flatten().copied().collect();
    check.compare(&mut fixture, "ref_to_frame", &[moving, 3, 3], &coeffs);
    let projected = project(&matrices, &points);
    check.compare(
        &mut fixture,
        "projected_frame_points_xy",
        &[moving, 5, 2],
        &projected,
    );
    check.compare_values(
        "projected homography against synthetic truth",
        &projected,
        project(&truth, &points),
        0.25,
    );

    let scores: Vec<_> = registration
        .frames
        .iter()
        .skip(1)
        .map(|frame| frame.zncc)
        .collect();
    let residuals: Vec<_> = registration
        .frames
        .iter()
        .skip(1)
        .map(|frame| frame.residual)
        .collect();
    check.compare(&mut fixture, "zncc", &[moving], &scores);
    check.compare(&mut fixture, "residual_px", &[moving], &residuals);

    let ratio = number(&fixture.parameters["ratio"]);
    let deposition: Vec<_> = matrices
        .into_iter()
        .flat_map(|matrix| frame_to_hr(matrix, ratio))
        .collect();
    check.compare(
        &mut fixture,
        "drizzle_frame_to_hr",
        &[moving, 3, 3],
        &deposition,
    );
    check.finish();
}
