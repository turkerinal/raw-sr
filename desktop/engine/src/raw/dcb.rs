use rayon::prelude::*;

use crate::raw::CfaPattern;

const AXIAL: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIAGONAL: [(isize, isize); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
const TWO: [(isize, isize); 4] = [(-2, 0), (2, 0), (0, -2), (0, 2)];
const HORIZONTAL: [(isize, isize); 2] = [(-1, 0), (1, 0)];
const VERTICAL: [(isize, isize); 2] = [(0, -1), (0, 1)];

struct Grid<'a> {
    width: usize,
    height: usize,
    cfa: &'a CfaPattern,
}

impl Grid<'_> {
    fn color(&self, i: usize) -> usize {
        self.cfa.channel(i % self.width, i / self.width)
    }

    fn at(&self, i: usize, dx: isize, dy: isize) -> usize {
        (i as isize + dx + dy * self.width as isize) as usize
    }

    fn interior(&self, i: usize, margin: usize) -> bool {
        let (x, y) = (i % self.width, i / self.width);
        x >= margin && y >= margin && x + margin < self.width && y + margin < self.height
    }

    fn border(&self, i: usize, raw: &[u16]) -> [u16; 3] {
        let color = self.color(i);
        let mut pixel = [0; 3];
        pixel[color] = raw[i];
        if self.interior(i, 6) {
            return pixel;
        }
        let (x, y) = (i % self.width, i / self.width);
        let mut sums = [0u32; 3];
        let mut counts = [0u32; 3];
        for yy in y.saturating_sub(1)..=(y + 1).min(self.height - 1) {
            for xx in x.saturating_sub(1)..=(x + 1).min(self.width - 1) {
                let j = yy * self.width + xx;
                let c = self.color(j);
                sums[c] += u32::from(raw[j]);
                counts[c] += 1;
            }
        }
        for c in 0..3 {
            if c != color {
                pixel[c] = sums[c].checked_div(counts[c]).unwrap_or(u32::from(raw[i])) as u16;
            }
        }
        pixel
    }

    fn colors(&self, i: usize, pixel: [u16; 3], green: impl Fn(usize) -> u16, raw: &[u16], guided: Option<bool>) -> [u16; 3] {
        if !self.interior(i, 1) {
            return pixel;
        }
        let mut pixel = pixel;
        let site = self.color(i);
        let fill = |offsets: &[(isize, isize)], corrected| {
            let mut sum = 0i32;
            for &(dx, dy) in offsets {
                let j = self.at(i, dx, dy);
                sum += i32::from(raw[j]);
                if corrected {
                    sum += i32::from(green(i)) - i32::from(green(j));
                }
            }
            clip(sum / offsets.len() as i32)
        };
        if site == 1 {
            let horizontal = self.color(i + 1);
            pixel[horizontal] = fill(&HORIZONTAL, guided != Some(true));
            pixel[2 - horizontal] = fill(&VERTICAL, guided != Some(false));
        } else {
            pixel[2 - site] = fill(&DIAGONAL, true);
        }
        pixel
    }

    fn directional(&self, base: &[[u16; 3]], raw: &[u16], vertical: bool) -> Vec<[u16; 3]> {
        let stride = if vertical { self.width } else { 1 };
        let green = |i: usize| {
            if self.interior(i, 2) && self.color(i) != 1 {
                ((u32::from(raw[i - stride]) + u32::from(raw[i + stride])) / 2) as u16
            } else {
                0
            }
        };
        base.par_iter().enumerate().map(|(i, pixel)| {
            let mut candidate = [0, green(i), 0];
            if !self.interior(i, 1) {
                return candidate;
            }
            let measured_green = |j: usize| if self.color(j) == 1 { 0 } else { green(j) };
            candidate = self.colors(i, candidate, measured_green, raw, Some(vertical));
            candidate[1] = green(i);
            if self.color(i) == 1 {
                candidate[1] = pixel[1];
            }
            candidate
        }).collect()
    }
}

fn clip(value: i32) -> u16 {
    value.clamp(0, u16::MAX as i32) as u16
}

fn range(values: impl Iterator<Item = u16>) -> i32 {
    let (low, high) = values.fold((u16::MAX, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
    i32::from(high) - i32::from(low)
}

pub(super) fn demosaic(raw: &[u16], width: usize, height: usize, cfa: &CfaPattern) -> Vec<[f32; 3]> {
    let grid = Grid { width, height, cfa };
    let mut rgb: Vec<_> = (0..raw.len()).into_par_iter().map(|i| grid.border(i, raw)).collect();
    let (horizontal, vertical) = rayon::join(
        || grid.directional(&rgb, raw, false),
        || grid.directional(&rgb, raw, true),
    );
    rgb.par_iter_mut().enumerate().for_each(|(i, pixel)| {
        let c = grid.color(i);
        if c == 1 || !grid.interior(i, 2) { return; }
        let d = 2 - c;
        let variation = |pixels: &[[u16; 3]]| {
            range(TWO.iter().map(|&(x, y)| pixels[grid.at(i, x, y)][d]))
                + range(DIAGONAL.iter().map(|&(x, y)| pixels[grid.at(i, x, y)][c]))
        };
        let observed = range(TWO.iter().map(|&(x, y)| raw[grid.at(i, x, y)]))
            + range(DIAGONAL.iter().map(|&(x, y)| raw[grid.at(i, x, y)]));
        let choose_horizontal = (observed - variation(&horizontal)).abs() < (observed - variation(&vertical)).abs();
        pixel[1] = if choose_horizontal { horizontal[i][1] } else { vertical[i][1] };
    });
    drop(horizontal);
    drop(vertical);
    let base = rgb.clone();
    rgb.par_iter_mut().enumerate().for_each(|(i, pixel)| {
        *pixel = grid.colors(i, *pixel, |j| base[j][1], raw, None);
    });
    for y in 2..height.saturating_sub(2) {
        for x in 2..width.saturating_sub(2) {
            let i = y * width + x;
            let mut sum = [0i32; 3];
            for &(dx, dy) in AXIAL.iter().chain(&DIAGONAL) {
                for (dst, &v) in sum.iter_mut().zip(&rgb[grid.at(i, dx, dy)]) {
                    *dst += i32::from(v);
                }
            }
            for c in [0, 2] {
                rgb[i][c] = clip(sum[c] / 8 + i32::from(rgb[i][1]) - sum[1] / 8);
            }
        }
    }
    for stage in 0..4 {
        let map: Vec<_> = (0..raw.len()).into_par_iter().map(|i| {
            if !grid.interior(i, 1) { return 0; }
            let [a, b, c, d] = AXIAL.map(|(x, y)| i32::from(rgb[grid.at(i, x, y)][1]));
            let here = i32::from(rgb[i][1]);
            i32::from(if here > (a + b + c + d) / 4 {
                a.min(b) + a + b < c.min(d) + c + d
            } else {
                a.max(b) + a + b > c.max(d) + c + d
            })
        }).collect();
        let source = &base;
        let read_g = |i: usize| i32::from(source[i][1]);
        let contrast = if stage == 0 {
            Some(rgb.par_iter().enumerate().map(|(i, pixel)| i32::from(pixel[grid.color(i)])).collect::<Vec<_>>())
        } else { None };
        rgb.par_iter_mut().enumerate().for_each(|(i, pixel)| {
            if grid.color(i) == 1 || !grid.interior(i, if stage == 0 { 4 } else { 2 }) { return; }
            let w = 4 * map[i] + 2 * AXIAL.iter().map(|&(x, y)| map[grid.at(i, x, y)]).sum::<i32>()
                + TWO.iter().map(|&(x, y)| map[grid.at(i, x, y)]).sum::<i32>();
            let mut h = read_g(i - 1) + read_g(i + 1);
            let mut v = read_g(i - width) + read_g(i + width);
            if let Some(ch) = &contrast {
                h += 2 * ch[i] - ch[i - 2] - ch[i + 2];
                v += 2 * ch[i] - ch[i - 2 * width] - ch[i + 2 * width];
            }
            pixel[1] = clip(((16 - w) * h + w * v) / 32);
        });
    }
    let final_green: Vec<_> = rgb.par_iter().map(|p| p[1]).collect();
    base.into_par_iter().enumerate().map(|(i, mut pixel)| {
        pixel[1] = final_green[i];
        grid.colors(i, pixel, |j| final_green[j], raw, None).map(|v| v as f32 / 65535.0)
    }).collect()
}
