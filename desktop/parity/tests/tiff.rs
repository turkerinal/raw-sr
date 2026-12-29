use raw_sr_engine::export::{self, TiffKind};

use crate::support::{Check, Fixture, fixture_path, render, tiff_rgb16, view};

const KEYS: &[&str] = &[
    "linear",
    "master_u16",
    "baked_u16",
    "identity_linear",
    "identity_rgb8",
];

#[test]
fn linear_and_baked_tiff_match_python_rgb16_pixels() {
    let mut fixture = Fixture::open("tiff", KEYS);
    let mut check = Check::new("tiff");
    let image = fixture.image("linear", 2, 4);
    let original = image.pixels.clone();
    let directory = tempfile::tempdir().unwrap();
    let baked = view(&fixture.parameters["view_transform"]);
    for (filename, key, kind) in [
        ("master.tiff", "master_u16", TiffKind::Linear),
        ("baked.tiff", "baked_u16", TiffKind::Baked(baked)),
    ] {
        let path = directory.path().join(filename);
        export::write_tiff(&path, &image, kind).unwrap();
        let pixels = tiff_rgb16(&path, image.width, image.height);
        let expected = tiff_rgb16(&fixture_path(filename), image.width, image.height);
        let npz = fixture.values::<u16>(key, &[image.height, image.width, 3]);
        check.compare_values(&format!("{key} reference TIFF vs NPZ"), &expected, npz, 0.0);
        check.compare(&mut fixture, key, &[image.height, image.width, 3], &pixels);
    }
    check.equal("source pixels unchanged", image.pixels, original);
    check.finish();
}

#[test]
fn png_preview_matches_python_half_up_rounding() {
    let mut fixture = Fixture::open("tiff", KEYS);
    let mut check = Check::new("preview");
    let image = fixture.image("identity_linear", 2, 2);
    let identity = view(&fixture.parameters["identity_view"]);
    let png = render(&image, identity);
    check.compare(
        &mut fixture,
        "identity_rgb8",
        &[image.height, image.width, 3],
        &png,
    );
    check.finish();
}
