use std::{
    fs,
    io::{BufWriter, Write},
    path::PathBuf,
};

use raw_sr_engine::{
    Control, Roi,
    alignment::{AlignmentOptions, AlignmentResult, FrameAlignment, Registration, register},
    raw::decode,
    sr::{Acceleration, ProcessOptions, Solver, reconstruct, reconstruct_with_alignment},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("missing burst directory")?,
    );
    let control = Control::default();
    let roi = std::env::args_os().nth(2).map(|_| Roi {
        x: 9,
        y: 11,
        width: 64,
        height: 52,
    });
    let offsets = fs::read_to_string(directory.join("offsets.txt"))?;
    let mut frames = Vec::new();
    let mut entries = Vec::new();
    for (index, line) in offsets.lines().enumerate() {
        let values = line
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()?;
        let (dx, dy) = (values[0], values[1]);
        frames.push(decode(
            directory.join(format!("{index}.dng")),
            roi,
            &control,
        )?);
        entries.push(FrameAlignment {
            matrix: [[1.0, 0.0, -dx], [0.0, 1.0, -dy], [0.0, 0.0, 1.0]],
            shift: [-dx, -dy],
            zncc: 1.0,
            residual: 0.0,
            overlap: 1.0,
            used: true,
        });
    }
    let known = AlignmentResult {
        reference_index: 0,
        frames: entries,
    };
    let matrix = frames[0].metadata.camera_to_rgb;
    fs::write(
        directory.join("rust_colour.txt"),
        matrix
            .iter()
            .flatten()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" "),
    )?;
    let mut estimated = None;
    for (name, solver, iterations, alignment) in [
        ("rust", Solver::DrizzleIbp, Some(1), "estimated"),
        ("estimated_no_ibp", Solver::DrizzleIbp, Some(0), "same"),
        ("oracle_matched", Solver::DrizzleIbp, Some(1), "matched"),
        ("oracle", Solver::DrizzleIbp, Some(1), "oracle"),
        ("oracle_no_ibp", Solver::DrizzleIbp, Some(0), "oracle"),
        ("rust_map", Solver::PreciseMap, None, "estimated"),
    ] {
        let options = ProcessOptions {
            solver,
            iterations,
            reference_index: Some(0),
            acceleration: Acceleration::Cpu,
            ..ProcessOptions::default()
        };
        let result = match alignment {
            "same" => reconstruct_with_alignment(
                &frames,
                &options,
                &control,
                estimated.as_ref().unwrap(),
            )?,
            "matched" => {
                let mut matched: AlignmentResult = estimated.clone().unwrap();
                for (frame, truth) in matched.frames.iter_mut().zip(&known.frames) {
                    frame.matrix = truth.matrix;
                    frame.shift = truth.shift;
                }
                reconstruct_with_alignment(&frames, &options, &control, &matched)?
            }
            "oracle" => reconstruct_with_alignment(&frames, &options, &control, &known)?,
            _ => reconstruct(&frames, &options, &control)?,
        };
        if name == "rust" {
            let seeds = register(
                &frames,
                &AlignmentOptions {
                    mode: Registration::Translation,
                    reference_index: Some(0),
                },
                &control,
            )?;
            let mut diagnostics =
                BufWriter::new(fs::File::create(directory.join("alignment.csv"))?);
            writeln!(
                diagnostics,
                "frame,true_x,true_y,seed_x,seed_y,fit_x,fit_y,corner_error,zncc,overlap,residual,used"
            )?;
            for (i, ((truth, seed), fit)) in known
                .frames
                .iter()
                .zip(seeds.frames.iter())
                .zip(result.alignment.frames.iter())
                .enumerate()
            {
                let w = (frames[0].roi.width - 1) as f64;
                let h = (frames[0].roi.height - 1) as f64;
                let m = fit.matrix;
                let error = [(0., 0.), (w, 0.), (0., h), (w, h)]
                    .into_iter()
                    .map(|(x, y)| {
                        let z = m[2][0] * x + m[2][1] * y + m[2][2];
                        let u = (m[0][0] * x + m[0][1] * y + m[0][2]) / z;
                        let v = (m[1][0] * x + m[1][1] * y + m[1][2]) / z;
                        (u - x - truth.shift[0]).hypot(v - y - truth.shift[1])
                    })
                    .fold(0.0, f64::max);
                writeln!(
                    diagnostics,
                    "{i},{},{},{},{},{},{},{error},{},{},{},{}",
                    truth.shift[0],
                    truth.shift[1],
                    seed.shift[0],
                    seed.shift[1],
                    fit.shift[0],
                    fit.shift[1],
                    fit.zncc,
                    fit.overlap,
                    fit.residual,
                    fit.used
                )?;
            }
            diagnostics.flush()?;
            estimated = Some(result.alignment.clone());
        }
        let mut file = BufWriter::new(fs::File::create(directory.join(format!("{name}.f32")))?);
        for value in result.image.pixels.iter().flatten() {
            file.write_all(&value.to_le_bytes())?;
        }
        file.flush()?;
        fs::write(
            directory.join(format!("{name}.txt")),
            format!(
                "{} {} {} {}",
                result.image.width,
                result.image.height,
                result.metrics.used_frames,
                result.metrics.iterations
            ),
        )?;
    }
    Ok(())
}
