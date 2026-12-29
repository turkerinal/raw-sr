use std::fmt::Debug;
use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use ndarray::ArrayD;
use ndarray_npy::{NpzReader, ReadableElement};
use raw_sr_engine::{
    RgbImage, Roi, ViewTransform, export,
    raw::{CfaPattern, RawMetadata},
};
use serde_json::Value;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

pub type Homography = [[f64; 3]; 3];

pub fn synthetic_metadata(roi: Roi, cfa: &CfaPattern) -> RawMetadata {
    RawMetadata {
        width: roi.width,
        height: roi.height,
        orientation: 1,
        make: String::new(),
        model: String::new(),
        iso: None,
        exposure_seconds: None,
        aperture: None,
        focal_length_mm: None,
        cfa: cfa.clone(),
        black_levels: [0.0; 4],
        white_levels: [1.0; 4],
        white_balance: [1.0; 4],
        camera_to_rgb: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

pub fn fixture_path(name: impl AsRef<Path>) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tauri_parity")
        .join(name)
}

pub struct Fixture {
    case: &'static str,
    arrays: NpzReader<File>,
    pub parameters: Value,
    tolerance: Value,
}

impl Fixture {
    pub fn open(case: &'static str, keys: &[&str]) -> Self {
        let manifest: Value =
            serde_json::from_reader(File::open(fixture_path("manifest.json")).unwrap()).unwrap();
        assert_eq!(manifest["schema"], 1);
        let definition = &manifest["cases"][case];
        let parameters = definition["parameters"].clone();
        assert!(parameters.is_object(), "missing {case} parameters");
        let tolerance = definition["absolute_tolerance"].clone();
        let mut arrays =
            NpzReader::new(File::open(fixture_path(format!("{case}.npz"))).unwrap()).unwrap();
        let mut expected_keys = keys.to_vec();
        let mut actual_keys = arrays.names().unwrap();
        expected_keys.sort_unstable();
        actual_keys.sort_unstable();
        assert_eq!(actual_keys, expected_keys, "{case} array keys");
        for (name, value) in tolerance.as_object().unwrap() {
            assert!(
                keys.contains(&name.as_str()),
                "{case}: unknown tolerance {name}"
            );
            assert!(
                value
                    .as_f64()
                    .is_some_and(|limit| limit.is_finite() && limit >= 0.0),
                "{case}: invalid tolerance {name}"
            );
        }
        Self {
            case,
            arrays,
            parameters,
            tolerance,
        }
    }

    pub fn array<T: ReadableElement>(&mut self, name: &str) -> ArrayD<T> {
        self.arrays
            .by_name(name)
            .unwrap_or_else(|err| panic!("{}:{name}: {err}", self.case))
    }

    pub fn values<T: ReadableElement + Copy>(&mut self, name: &str, shape: &[usize]) -> Vec<T> {
        let array = self.array(name);
        assert_eq!(array.shape(), shape, "{}:{name}", self.case);
        array.iter().copied().collect()
    }

    pub fn image(&mut self, name: &str, height: usize, width: usize) -> RgbImage {
        let array = self.values::<f32>(name, &[height, width, 3]);
        assert!(
            array.iter().all(|value| value.is_finite()),
            "{}:{name}",
            self.case
        );
        let (pixels, []) = array.as_chunks::<3>() else {
            unreachable!("image arrays have three channels");
        };
        RgbImage {
            width,
            height,
            pixels: pixels.to_vec(),
        }
    }

    pub fn matrices(&mut self, name: &str, count: usize) -> Vec<Homography> {
        let array = self.values::<f64>(name, &[count, 3, 3]);
        assert!(
            array.iter().all(|value| value.is_finite()),
            "{}:{name}",
            self.case
        );
        let (matrices, []) = array.as_chunks::<9>() else {
            unreachable!("homographies have nine coefficients");
        };
        matrices
            .iter()
            .map(|matrix| {
                std::array::from_fn(|row| matrix[3 * row..3 * (row + 1)].try_into().unwrap())
            })
            .collect()
    }

    pub fn limit(&self, name: &str) -> f64 {
        self.tolerance[name].as_f64().unwrap_or(0.0)
    }
}

pub struct Check {
    case: &'static str,
    failed: Vec<String>,
}

impl Check {
    pub fn new(case: &'static str) -> Self {
        Self {
            case,
            failed: Vec::new(),
        }
    }

    pub fn equal<T: PartialEq + Debug>(&mut self, name: &str, actual: T, expected: T) {
        if actual != expected {
            self.missing(name, &format!("actual {actual:?}, expected {expected:?}"));
        }
    }

    pub fn missing(&mut self, name: &str, reason: &str) {
        let message = format!("{}:{name}: {reason}", self.case);
        eprintln!("{message}");
        self.failed.push(message);
    }

    pub fn compare<T: ReadableElement + Copy + Into<f64>>(
        &mut self,
        fixture: &mut Fixture,
        name: &str,
        shape: &[usize],
        actual: &[T],
    ) {
        let expected = fixture.array::<T>(name);
        if expected.shape() != shape {
            self.equal(name, shape, expected.shape());
            return;
        }
        self.compare_values(name, actual, expected.iter().copied(), fixture.limit(name));
    }

    pub fn compare_values<T: Copy + Into<f64>>(
        &mut self,
        name: &str,
        actual: &[T],
        expected: impl IntoIterator<Item = T>,
        limit: f64,
    ) {
        let mut largest = 0.0;
        let mut worst = 0;
        let mut count = 0;
        let mut outside = 0;
        for (index, wanted) in expected.into_iter().enumerate() {
            count += 1;
            let Some(&value) = actual.get(index) else {
                continue;
            };
            let (value, wanted) = (value.into(), wanted.into());
            let error = if value.is_finite() && wanted.is_finite() {
                (value - wanted).abs()
            } else {
                f64::INFINITY
            };
            if error > largest {
                (largest, worst) = (error, index);
            }
            outside += usize::from(error > limit);
        }
        let label = format!("{}:{name}", self.case);
        let metric = format!(
            "max abs {largest:.8e}, limit {limit:.8e}, worst index {worst}, outside {outside}/{count}"
        );
        eprintln!("{label}: {metric}");
        if actual.len() != count {
            self.missing(name, &format!("{} values, expected {count}", actual.len()));
        }
        if outside > 0 {
            self.failed.push(format!("{label}: {metric}"));
        }
    }

    pub fn image(&mut self, fixture: &mut Fixture, name: &str, actual: &RgbImage) {
        self.compare(
            fixture,
            name,
            &[actual.height, actual.width, 3],
            actual.pixels.as_flattened(),
        );
    }

    pub fn finish(self) {
        assert!(self.failed.is_empty(), "\n{}", self.failed.join("\n"));
    }
}

pub fn number(value: &Value) -> f64 {
    value.as_f64().expect("manifest number")
}

pub fn count(value: &Value) -> usize {
    value
        .as_u64()
        .expect("manifest unsigned integer")
        .try_into()
        .unwrap()
}

pub fn flags(value: &Value) -> Vec<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|flag| flag.as_bool().unwrap())
        .collect()
}

pub fn roi(value: &Value) -> Roi {
    let values: [u32; 4] = std::array::from_fn(|i| count(&value[i]).try_into().unwrap());
    let [x, y, width, height] = values;
    Roi {
        x,
        y,
        width,
        height,
    }
}

pub fn view(value: &Value) -> ViewTransform {
    ViewTransform {
        gamma: number(&value["gamma"]) as f32,
        brightness: number(&value["brightness"]) as f32,
        contrast: number(&value["contrast"]) as f32,
    }
}

pub fn paths(value: &Value) -> Vec<PathBuf> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|path| fixture_path(path.as_str().unwrap()))
        .collect()
}

pub fn project(matrices: &[Homography], points: &[f64]) -> Vec<f64> {
    let (points, []) = points.as_chunks::<2>() else {
        panic!("projection points must contain X and Y");
    };
    matrices
        .iter()
        .flat_map(|[a, b, c]| {
            points.iter().flat_map(move |&[x, y]| {
                let w = c[0] * x + c[1] * y + c[2];
                [
                    (a[0] * x + a[1] * y + a[2]) / w,
                    (b[0] * x + b[1] * y + b[2]) / w,
                ]
            })
        })
        .collect()
}

pub fn render(image: &RgbImage, view: ViewTransform) -> Vec<u8> {
    let bytes = export::render_png(image, view).unwrap();
    let mut decoder = png::Decoder::new(Cursor::new(bytes)).read_info().unwrap();
    let mut output = vec![0; decoder.output_buffer_size()];
    let frame = decoder.next_frame(&mut output).unwrap();
    assert_eq!(
        (frame.width as usize, frame.height as usize),
        (image.width, image.height)
    );
    assert_eq!(frame.color_type, png::ColorType::Rgb);
    assert_eq!(frame.bit_depth, png::BitDepth::Eight);
    output.truncate(frame.buffer_size());
    output
}

pub fn tiff_rgb16(path: &Path, width: usize, height: usize) -> Vec<u16> {
    let mut decoder = Decoder::new(File::open(path).unwrap()).unwrap();
    assert_eq!(decoder.dimensions().unwrap(), (width as u32, height as u32));
    assert_eq!(decoder.colortype().unwrap(), tiff::ColorType::RGB(16));
    assert_eq!(
        decoder
            .get_tag_unsigned::<u16>(Tag::PhotometricInterpretation)
            .unwrap(),
        2
    );
    assert_eq!(
        decoder
            .get_tag_unsigned::<u16>(Tag::SamplesPerPixel)
            .unwrap(),
        3
    );
    assert_eq!(
        decoder
            .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)
            .unwrap()
            .unwrap_or(1),
        1
    );
    assert!(
        !decoder.more_images(),
        "{} has multiple pages",
        path.display()
    );
    match decoder.read_image().unwrap() {
        DecodingResult::U16(pixels) => pixels,
        _ => panic!("{} is not unsigned TIFF", path.display()),
    }
}
