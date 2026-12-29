use super::{
    Control, FrameAlignment, Plane, RawFrame, Result, assess_pose, gaussian, matrix_from, project,
    translation,
};

type Shift = [f64; 2];

fn distance(a: Shift, b: Shift) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn features(plane: &Plane) -> Vec<(usize, usize)> {
    let mut patches = Vec::new();
    let tile = (plane.width.min(plane.height) / 6).max(14);
    for y in (10..plane.height.saturating_sub(10)).step_by(tile) {
        for x in (10..plane.width.saturating_sub(10)).step_by(tile) {
            let [xx, xy, yy] = (-4..=4)
                .flat_map(|dy| (-4..=4).map(move |dx| (dx, dy)))
                .fold([0.0; 3], |[xx, xy, yy], (dx, dy)| {
                    let i = (y as isize + dy) as usize * plane.width + (x as isize + dx) as usize;
                    let gx = f64::from(plane.values[i + 1] - plane.values[i - 1]);
                    let gy =
                        f64::from(plane.values[i + plane.width] - plane.values[i - plane.width]);
                    [xx + gx * gx, xy + gx * gy, yy + gy * gy]
                });
            let strength = (xx * yy - xy * xy) / (xx + yy).max(1e-12);
            if strength > 1e-5 {
                patches.push((strength, x, y));
            }
        }
    }
    patches.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    patches
        .into_iter()
        .take(6)
        .map(|(_, x, y)| (x, y))
        .collect()
}

fn patch_samples(a: &Plane, x: usize, y: usize) -> [(f64, f64, f64); 81] {
    let mut patch = [(0.0, 0.0, 0.0); 81];
    for (i, (dy, dx)) in (-8..=8)
        .step_by(2)
        .flat_map(|dy| (-8..=8).step_by(2).map(move |dx| (dy, dx)))
        .enumerate()
    {
        let (u, v) = ((x as isize + dx) as usize, (y as isize + dy) as usize);
        patch[i] = (u as f64, v as f64, f64::from(a.values[v * a.width + u]));
    }
    patch
}

fn pair(a: &Plane, b: &Plane, features: &[(usize, usize)]) -> Option<Shift> {
    let patches: Vec<_> = features
        .iter()
        .map(|&(x, y)| patch_samples(a, x, y))
        .collect();
    if patches.len() < 2 {
        return None;
    }
    let patch_score = |patch: &[(f64, f64, f64); 81], shift: Shift| {
        let (mut p, mut q, mut pp, mut qq, mut pq) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(x, y, a) in patch {
            let Some((b, _, _)) = b.sample_gradient(x + shift[0], y + shift[1]) else {
                return -1.0;
            };
            p += a;
            q += b;
            pp += a * a;
            qq += b * b;
            pq += a * b;
        }
        let n = patch.len() as f64;
        let norm = ((pp - p * p / n).max(0.0) * (qq - q * q / n).max(0.0)).sqrt();
        (pq - p * q / n) / norm.max(1e-12)
    };
    let score = |shift: Shift| {
        let mut storage = [0.0; 6];
        let scores = &mut storage[..patches.len()];
        for (score, patch) in scores.iter_mut().zip(&patches) {
            *score = patch_score(patch, shift);
        }
        scores.sort_unstable_by(f64::total_cmp);
        scores[scores.len() / 2..].iter().sum::<f64>() / scores.len().div_ceil(2) as f64
    };
    let mut best = ([0.0, 0.0], score([0.0, 0.0]));
    for (step, radius) in [(0.75, 4), (0.25, 2), (0.0625, 2)] {
        let center = best.0;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let shift = [
                    center[0] + f64::from(dx) * step,
                    center[1] + f64::from(dy) * step,
                ];
                let quality = score(shift);
                if quality > best.1 {
                    best = (shift, quality);
                }
            }
        }
    }
    (best.1 > 0.95 && best.0[0].abs().max(best.0[1].abs()) < 3.0).then_some(best.0)
}

pub(super) fn check_burst(
    planes: &[Plane],
    raw: &[RawFrame],
    reference: usize,
    frames: &mut [FrameAlignment],
    control: &Control,
) -> Result<()> {
    let suspicious = |frame: &FrameAlignment| !frame.used || distance(frame.shift, [0.0; 2]) >= 4.0;
    if frames.len() < 3 || !frames.iter().any(suspicious) || !raw.iter().all(|f| f.cfa.is_bayer()) {
        return Ok(());
    }
    let kernel = gaussian(2.4);
    let bands: Vec<_> = raw
        .iter()
        .map(|frame| -> Result<_> {
            control.check()?;
            Ok(Plane {
                width: frame.roi.width as usize,
                height: frame.roi.height as usize,
                values: frame.mosaic.clone(),
            }
            .smooth(&kernel))
        })
        .collect::<Result<_>>()?;
    let coarse = &bands[reference];
    let ref_features = features(coarse);
    if ref_features.len() < 2 {
        return Ok(());
    }
    let direct: Vec<_> = bands
        .iter()
        .enumerate()
        .map(|(i, p)| -> Result<_> {
            control.check()?;
            Ok(if i == reference {
                Some([0.0; 2])
            } else {
                pair(coarse, p, &ref_features)
            })
        })
        .collect::<Result<_>>()?;
    let anchors: Vec<_> = direct
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| {
            p.filter(|_| i != reference)
                .map(|shift| (i, shift, features(&bands[i])))
        })
        .collect();
    for i in 0..frames.len() {
        control.check()?;
        if i == reference {
            continue;
        }
        let Some(ac) = direct[i] else { continue };
        let mut paths = Vec::new();
        for (anchor, ab, features) in anchors.iter().filter(|(j, _, _)| *j != i).take(6) {
            if let Some(bc) = pair(&bands[*anchor], &bands[i], features) {
                let via = [ab[0] + bc[0], ab[1] + bc[1]];
                if distance(ac, via) <= 0.55 {
                    paths.push(via);
                }
            }
        }
        if paths.is_empty() {
            continue;
        }
        let shift = paths.iter().fold(ac, |s, q| [s[0] + q[0], s[1] + q[1]]);
        let n = (paths.len() + 1) as f64;
        let pose = translation(shift[0] / n, shift[1] / n);
        let candidate = assess_pose(&planes[reference], &planes[i], &pose);
        let current = matrix_from(frames[i].matrix);
        let w = (planes[i].width - 1) as f64;
        let h = (planes[i].height - 1) as f64;
        let corner_error = [(0., 0.), (w, 0.), (0., h), (w, h)]
            .into_iter()
            .map(|(x, y)| {
                let (u, v) = project(&current, x, y);
                distance([u - x, v - y], candidate.shift)
            })
            .fold(0.0, f64::max);
        if candidate.used && (suspicious(&frames[i]) || (paths.len() >= 2 && corner_error > 0.65)) {
            frames[i] = candidate;
        } else if !candidate.used
            && paths.len() >= 2
            && distance(frames[i].shift, candidate.shift) > 4.0
        {
            frames[i].used = false;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independently_matched_feature_edges_close_with_forward_sign() {
        let make = |shift: Shift| Plane {
            width: 72,
            height: 64,
            values: (0..64)
                .flat_map(|y| {
                    (0..72).map(move |x| {
                        let (x, y) = (x as f64 - shift[0], y as f64 - shift[1]);
                        let blob = (-(x - 27.0).powi(2) / 46.0 - (y - 34.0).powi(2) / 39.0).exp();
                        (0.42
                            + 0.08 * (0.31 * x + 0.15 * y).sin()
                            + 0.11 * (0.19 * x - 0.35 * y).cos()
                            + 0.07 * blob) as f32
                    })
                })
                .collect(),
        };
        let a = make([0.0, 0.0]);
        let b = make([0.71, -0.32]);
        let c = make([-0.63, 0.52]);
        let ab = pair(&a, &b, &features(&a)).unwrap();
        let ac = pair(&a, &c, &features(&a)).unwrap();
        let bc = pair(&b, &c, &features(&b)).unwrap();
        let via = [ab[0] + bc[0], ab[1] + bc[1]];
        assert!(distance(ac, [-0.63, 0.52]) < 0.15);
        assert!(distance(ac, via) < 0.15);
        assert!(distance([ac[0] + 9.0, ac[1]], via) > 8.0);
    }
}
