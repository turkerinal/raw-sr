use std::{
    fs::{self, File},
    io::{BufWriter, Write},
};

use raw_sr_engine::{
    Control, Roi,
    alignment::{AlignmentResult, FrameAlignment},
    raw::decode,
    sr::{Acceleration, ProcessOptions, Solver, reconstruct, reconstruct_with_alignment},
};

fn write_poses(alignment: &AlignmentResult) -> String {
    alignment
        .frames
        .iter()
        .map(|frame| {
            let mut row: Vec<_> = frame.matrix.iter().flatten().map(f64::to_string).collect();
            row.extend(
                [
                    frame.shift[0],
                    frame.shift[1],
                    frame.zncc,
                    frame.residual,
                    frame.overlap,
                    f64::from(u8::from(frame.used)),
                ]
                .map(|v| v.to_string()),
            );
            row.join(" ") + "\n"
        })
        .collect()
}

fn read_poses(text: &str) -> Result<AlignmentResult, Box<dyn std::error::Error>> {
    let mut frames = Vec::new();
    for line in text.lines() {
        let v: Vec<f64> = line
            .split_whitespace()
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        if v.len() != 15 {
            return Err("a pose row needs 15 values".into());
        }
        frames.push(FrameAlignment {
            matrix: [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]],
            shift: [v[9], v[10]],
            zncc: v[11],
            residual: v[12],
            overlap: v[13],
            used: v[14] != 0.0,
        });
    }
    Ok(AlignmentResult {
        reference_index: 0,
        frames,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args.next().ok_or("missing output path")?;
    let mut coordinate = || -> Result<u32, Box<dyn std::error::Error>> {
        Ok(args
            .next()
            .ok_or("missing ROI coordinate")?
            .to_str()
            .ok_or("invalid ROI coordinate")?
            .parse()?)
    };
    let roi = Roi {
        x: coordinate()?,
        y: coordinate()?,
        width: coordinate()?,
        height: coordinate()?,
    };
    let control = Control::default();
    let mut paths: Vec<_> = args.collect();
    let mut solver = Solver::DrizzleIbp;
    let mut acceleration = Acceleration::Cpu;
    let (mut poses_in, mut poses_out) = (None, None);
    while let Some(flag) = paths.first().and_then(|v| v.to_str()).map(str::to_owned) {
        match flag.as_str() {
            "--map" => solver = Solver::PreciseMap,
            "--gpu" => acceleration = Acceleration::RequireGpu,
            "--poses-in" => poses_in = Some(paths.remove(1)),
            "--poses-out" => poses_out = Some(paths.remove(1)),
            _ => break,
        }
        paths.remove(0);
    }
    let frames = paths
        .into_iter()
        .map(|path| decode(path, Some(roi), &control))
        .collect::<Result<Vec<_>, _>>()?;
    let options = ProcessOptions {
        solver,
        iterations: (solver == Solver::DrizzleIbp).then_some(1),
        reference_index: Some(0),
        acceleration,
        ..ProcessOptions::default()
    };
    let result = if let Some(path) = poses_in {
        let alignment = read_poses(&fs::read_to_string(path)?)?;
        reconstruct_with_alignment(&frames, &options, &control, &alignment)?
    } else {
        reconstruct(&frames, &options, &control)?
    };
    if let Some(path) = poses_out {
        fs::write(path, write_poses(&result.alignment))?;
    }
    let mut file = BufWriter::new(File::create(output)?);
    for value in result.image.pixels.iter().flatten() {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    eprintln!("{:?}: {}", result.metrics.backend, result.metrics.backend_reason);
    println!("{}", result.metrics.used_frames);
    Ok(())
}
