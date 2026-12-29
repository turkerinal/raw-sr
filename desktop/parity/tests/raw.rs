use raw_sr_engine::raw::{self, CfaPattern, RawFrame};
use raw_sr_engine::{Control, RgbImage, Roi};

use crate::support::{Check, Fixture, fixture_path, number, paths, roi};

const KEYS: &[&str] = &[
    "sensor",
    "sensor_pattern",
    "sensor_patterns_per_frame",
    "sensor_mosaics_no_wb",
    "full_rgb",
    "full_green",
    "full_mosaic",
    "full_pattern",
    "full_saturated",
    "crop_rgb",
    "crop_mosaic",
    "crop_pattern",
    "cfa_wb",
    "cfa_no_wb",
    "cfa_pattern",
    "orientation_input",
    "orientation_patterns",
    "orientation_flip_0",
    "orientation_flip_1",
    "orientation_flip_2",
    "orientation_flip_3",
    "orientation_flip_4",
    "orientation_flip_5",
    "orientation_flip_6",
    "orientation_flip_7",
    "oriented_pattern",
    "oriented_mosaic_no_wb",
    "oriented_saturated",
    "oriented_rgb",
    "oriented_crop_mosaic_no_wb",
    "oriented_crop_pattern",
    "oriented_crop_rgb",
];

fn pattern(values: impl IntoIterator<Item = u8>) -> CfaPattern {
    CfaPattern {
        width: 2,
        height: 2,
        channels: values
            .into_iter()
            .map(|code| if code == 3 { 1 } else { code })
            .collect(),
    }
}

fn assert_pattern(reference: &mut Fixture, check: &mut Check, name: &str, actual: &CfaPattern) {
    let expected = reference.values::<i8>(name, &[2, 2]);
    check.equal(
        name,
        actual,
        &pattern(expected.into_iter().map(|code| code as u8)),
    );
}

fn shape(roi: Roi) -> [usize; 2] {
    [roi.height as usize, roi.width as usize]
}

fn white_balanced(frame: &RawFrame) -> Vec<f32> {
    let width = frame.roi.width as usize;
    frame
        .mosaic
        .iter()
        .enumerate()
        .map(|(i, value)| {
            value * frame.metadata.white_balance[frame.cfa.channel(i % width, i / width)]
        })
        .collect()
}

fn rgb_matched_mosaic(frame: &RawFrame, rgb: &RgbImage) -> Vec<f32> {
    let width = frame.roi.width as usize;
    let m = &frame.metadata;
    let g2_index = m.cfa.channels.iter().rposition(|&c| c == 1).unwrap_or(4);
    let mut mosaic: Vec<f32> = frame
        .mosaic
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let x = i % width;
            let y = i / width;
            let channel = frame.cfa.channel(x, y);
            let normalized = if channel == 1 && frame.cfa.is_bayer() {
                let full_x = (x + frame.roi.x as usize) & 1;
                let full_y = (y + frame.roi.y as usize) & 1;
                if full_y * 2 + full_x == g2_index {
                    let b1 = m.black_levels[1];
                    let b3 = m.black_levels[3];
                    let w1 = m.white_levels[1];
                    let w3 = m.white_levels[3];
                    let raw_val = value * (w3 - b3).max(1.0) + b3;
                    ((raw_val - b1) / (w1 - b1).max(1.0)).clamp(0.0, 1.0)
                } else {
                    value
                }
            } else {
                value
            };
            normalized * m.white_balance[channel]
        })
        .collect();
    let mut cross = [0.0; 3];
    let mut squares = [0.0; 3];
    for (i, (&value, pixel)) in mosaic.iter().zip(&rgb.pixels).enumerate() {
        let channel = frame.cfa.channel(i % width, i / width);
        let value = f64::from(value);
        cross[channel] += value * f64::from(pixel[channel]);
        squares[channel] += value * value;
    }
    let gain: [f32; 3] = std::array::from_fn(|channel| {
        let adjustment = cross[channel] / squares[channel];
        if squares[channel] > 1e-12 && (adjustment - 1.0).abs() > 1e-5 {
            adjustment as f32
        } else {
            1.0
        }
    });
    for (i, value) in mosaic.iter_mut().enumerate() {
        *value *= gain[frame.cfa.channel(i % width, i / width)];
    }
    mosaic
}

#[test]
fn raw_sensor_levels_saturation_and_cfa_crop() {
    let mut fixture = Fixture::open("raw", KEYS);
    let mut check = Check::new("raw/cfa");
    let paths = paths(&fixture.parameters["paths"]);
    let [height, width] = [80, 96];
    let full_roi = Roi::full(width as u32, height as u32);
    let sensor = fixture.values::<u16>("sensor", &[paths.len(), height, width]);
    let patterns = fixture.values::<u8>("sensor_patterns_per_frame", &[paths.len(), 2, 2]);
    let loaded_meta = &fixture.parameters["loaded_meta"];
    let black: [f32; 4] = std::array::from_fn(|i| number(&loaded_meta["black_level"][i]) as f32);
    let white = number(&loaded_meta["white_level"]) as f32;
    let wb: [f32; 3] =
        std::array::from_fn(|i| number(&loaded_meta["camera_whitebalance"][i]) as f32);
    let mut mosaics = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let probe = raw::probe(path).unwrap();
        let expected_pattern = &patterns[4 * i..4 * (i + 1)];
        check.equal(
            "probe dimensions",
            (probe.width, probe.height),
            (full_roi.width, full_roi.height),
        );
        check.equal("probe orientation", probe.orientation, 1);
        check.equal(
            "probe pattern",
            probe.cfa,
            pattern(expected_pattern.iter().copied()),
        );
        check.equal("probe black levels", probe.black_levels, black);
        check.equal("probe white levels", probe.white_levels, [white; 4]);
        check.equal("probe white balance", &probe.white_balance[..3], &wb);

        let frame = raw::decode(path, None, &Control::default()).unwrap();
        check.equal("full ROI", frame.roi, full_roi);
        check.equal(
            "decoded CFA",
            &frame.cfa,
            &pattern(expected_pattern.iter().copied()),
        );
        let codes = &sensor[i * width * height..(i + 1) * width * height];
        let mut recovered = Vec::new();
        let mut expected = Vec::new();
        for (j, (&sample, &code)) in frame.mosaic.iter().zip(codes).enumerate() {
            let channel = expected_pattern[(j / width % 2) * 2 + (j % 2)] as usize;
            if f32::from(code) >= black[channel] && f32::from(code) <= white {
                recovered.push((sample * (white - black[channel]) + black[channel]).round() as u16);
                expected.push(code);
            }
        }
        check.compare_values(
            &format!("sensor codes frame {i} (invertible range)"),
            &recovered,
            expected,
            0.0,
        );
        let expected_saturation: Vec<_> = codes
            .iter()
            .map(|&code| f64::from(code) >= 0.995 * f64::from(white))
            .collect();
        check.equal(
            "sensor saturation matches",
            frame.saturation == expected_saturation,
            true,
        );
        mosaics.extend(frame.mosaic);
    }
    check.compare(
        &mut fixture,
        "sensor_mosaics_no_wb",
        &[paths.len(), height, width],
        &mosaics,
    );

    let full = raw::decode(&paths[0], None, &Control::default()).unwrap();
    let sensor_pattern = fixture.values::<u8>("sensor_pattern", &[2, 2]);
    check.equal("sensor_pattern", &full.cfa, &pattern(sensor_pattern));
    assert_pattern(&mut fixture, &mut check, "full_pattern", &full.cfa);
    let saturated = fixture.values::<bool>("full_saturated", &[height, width]);
    check.equal("full_saturated", full.saturation == saturated, true);

    let requested = roi(&fixture.parameters["roi"]);
    let cropped = raw::decode(&paths[0], Some(requested), &Control::default()).unwrap();
    check.equal("requested odd ROI", cropped.roi, requested);
    assert_pattern(&mut fixture, &mut check, "crop_pattern", &cropped.cfa);
    check.equal(
        "cropped saturation absent",
        !cropped.saturation.iter().any(|&flag| flag),
        fixture.parameters["cropped_saturation_is_none"]
            .as_bool()
            .unwrap(),
    );

    let phase = &fixture.parameters["loose_cfa_meta"]["roi_phase_adjust"];
    let adjusted = Roi {
        x: requested.x - phase[0].as_u64().unwrap() as u32,
        y: requested.y - phase[1].as_u64().unwrap() as u32,
        ..requested
    };
    let frame = raw::decode(&paths[0], Some(adjusted), &Control::default()).unwrap();
    check.equal("phase-aligned ROI", frame.roi, adjusted);
    assert_pattern(&mut fixture, &mut check, "cfa_pattern", &frame.cfa);
    check.compare(&mut fixture, "cfa_no_wb", &shape(frame.roi), &frame.mosaic);
    check.compare(
        &mut fixture,
        "cfa_wb",
        &shape(frame.roi),
        &white_balanced(&frame),
    );
    check.finish();
}

#[test]
fn raw_linear_rgb_and_rgb_matched_mosaic() {
    let mut fixture = Fixture::open("raw", KEYS);
    let mut check = Check::new("raw/rgb");
    let paths = paths(&fixture.parameters["paths"]);
    let requested = roi(&fixture.parameters["roi"]);
    for (region, rgb_name, mosaic_name) in [
        (None, "full_rgb", "full_mosaic"),
        (Some(requested), "crop_rgb", "crop_mosaic"),
    ] {
        let frame = raw::decode(&paths[0], region, &Control::default()).unwrap();
        let rgb = frame.linear_rgb().unwrap();
        check.image(&mut fixture, rgb_name, &rgb);
        if region.is_none() {
            let green: Vec<_> = rgb.pixels.iter().map(|pixel| pixel[1]).collect();
            check.compare(&mut fixture, "full_green", &shape(frame.roi), &green);
        }
        check.compare(
            &mut fixture,
            mosaic_name,
            &shape(frame.roi),
            &rgb_matched_mosaic(&frame, &rgb),
        );
    }
    check.finish();
}

#[test]
fn raw_oriented_dng_uses_display_coordinates_and_cfa_phase() {
    let mut fixture = Fixture::open("raw", KEYS);
    let mut check = Check::new("raw/orientation");
    let path = fixture_path(fixture.parameters["oriented_path"].as_str().unwrap());
    let exif = fixture.parameters["oriented_exif"].as_u64().unwrap() as u16;
    let metadata = raw::probe(&path).unwrap();
    check.equal("EXIF orientation", metadata.orientation, exif);
    check.equal(
        "oriented probe size",
        (metadata.width, metadata.height),
        (80, 96),
    );
    let expected_pattern = fixture.values::<u8>("oriented_pattern", &[2, 2]);
    check.equal(
        "oriented probe pattern",
        &metadata.cfa,
        &pattern(expected_pattern.iter().copied()),
    );

    let full = raw::decode(&path, None, &Control::default()).unwrap();
    check.equal("oriented full ROI", full.roi, Roi::full(80, 96));
    check.equal("oriented_pattern", &full.cfa, &pattern(expected_pattern));
    check.compare(
        &mut fixture,
        "oriented_mosaic_no_wb",
        &shape(full.roi),
        &full.mosaic,
    );
    let saturation = fixture.values::<bool>("oriented_saturated", &shape(full.roi));
    check.equal("oriented_saturated", full.saturation == saturation, true);
    let requested = roi(&fixture.parameters["roi"]);
    let crop = raw::decode(&path, Some(requested), &Control::default()).unwrap();
    check.equal("oriented crop ROI", crop.roi, requested);
    assert_pattern(&mut fixture, &mut check, "oriented_crop_pattern", &crop.cfa);
    check.compare(
        &mut fixture,
        "oriented_crop_mosaic_no_wb",
        &shape(crop.roi),
        &crop.mosaic,
    );
    check.finish();
}

#[test]
fn raw_oriented_dng_linear_rgb() {
    let mut fixture = Fixture::open("raw", KEYS);
    let mut check = Check::new("raw/oriented RGB");
    let path = fixture_path(fixture.parameters["oriented_path"].as_str().unwrap());
    let requested = roi(&fixture.parameters["roi"]);
    for (region, key) in [
        (None, "oriented_rgb"),
        (Some(requested), "oriented_crop_rgb"),
    ] {
        let frame = raw::decode(&path, region, &Control::default()).unwrap();
        check.image(&mut fixture, key, &frame.linear_rgb().unwrap());
    }
    check.finish();
}
