//! Overlapping block motion for small, non-rigid details. Estimate the
//! displacement to both neighbours together and reject occlusions per pixel.
use anyhow::{Result, ensure};
use image::RgbImage;
use rayon::prelude::*;

const STEP: usize = 6;
const BORDER: usize = STEP + 10;

#[derive(Clone, Copy, Default)]
struct Match {
    shift: isize,
    fraction: [f32; 2],
    confidence: f32,
}

impl Match {
    // The same footprint in opposite directions keeps the shutter centred.
    fn sample(self, data: &[u8], index: usize, pitch: usize, step: isize) -> f32 {
        let p = index.wrapping_add_signed(step * self.shift);
        let a = f32::from(data[p]);
        if self.fraction == [0.; 2] {
            return a;
        }
        let [x, y] = self.fraction;
        let u = step * x.signum() as isize;
        let v = step * y.signum() as isize * pitch as isize;
        let b = f32::from(data[p.wrapping_add_signed(u)]);
        let c = f32::from(data[p.wrapping_add_signed(v)]);
        let d = f32::from(data[p.wrapping_add_signed(u + v)]);
        let top = a + x.abs() * (b - a);
        let bottom = c + x.abs() * (d - c);
        top + y.abs() * (bottom - top)
    }
}

struct Window {
    before: Vec<u8>,
    middle: Vec<u8>,
    after: Vec<u8>,
    width: usize,
    height: usize,
}

impl Window {
    fn error(&self, center: usize, shift: isize, stride: usize) -> f32 {
        let mut error = 0u32;
        let start = center - STEP * (self.width + 1);
        for y in (0..2 * STEP).step_by(stride) {
            let row = start + y * self.width;
            for x in (0..2 * STEP).step_by(stride) {
                let i = row + x;
                let a = self.before[i.wrapping_add_signed(-shift)];
                let b = self.middle[i];
                let c = self.after[i.wrapping_add_signed(shift)];
                error += u32::from(a.abs_diff(b).min(36));
                error += u32::from(c.abs_diff(b).min(36));
            }
        }
        error as f32 / (2 * (2 * STEP / stride).pow(2)) as f32
    }

    fn fractional_error(&self, center: usize, motion: Match) -> f32 {
        let start = center - STEP * (self.width + 1);
        let mut sum = 0.;
        for y in (0..2 * STEP).step_by(2) {
            for x in (0..2 * STEP).step_by(2) {
                let i = start + y * self.width + x;
                let a = motion.sample(&self.before, i, self.width, -1);
                let c = motion.sample(&self.after, i, self.width, 1);
                let b = f32::from(self.middle[i]);
                sum += (a - b).abs().min(36.) + (c - b).abs().min(36.);
            }
        }
        sum / (2 * STEP * STEP) as f32
    }

    fn track(&self, x: usize, y: usize, subpixel: bool) -> Match {
        let border = if subpixel {
            STEP + 19
        } else {
            BORDER
        };
        if x < border || y < border || x + border >= self.width || y + border >= self.height {
            return Match::default();
        }
        let center = x + self.width * y;
        let mut shift = 0;
        let initial_error = self.error(center, 0, 2);
        if initial_error > 1.5 {
            let reach = if subpixel && initial_error > 4. {
                16
            } else {
                8
            };
            for (step, radius, stride) in [(2, reach, 3), (1, 1, 2)] {
                let initial = shift;
                let mut best = self.error(center, initial, stride);
                for dy in (-radius..=radius).step_by(step) {
                    for dx in (-radius..=radius).step_by(step) {
                        let candidate = initial + dy * self.width as isize + dx;
                        let cost = self.error(center, candidate, stride)
                            + if subpixel {
                                0.045 * (dx.abs() + dy.abs()) as f32
                            } else {
                                0.025 * (dx * dx + dy * dy) as f32
                            };
                        if cost < best {
                            shift = candidate;
                            best = cost;
                        }
                    }
                }
            }
        }
        let mut motion = Match {
            shift,
            ..Match::default()
        };
        let mut error = self.error(center, shift, 1);
        if subpixel && error > 0.9 {
            // Local half- and quarter-pixel refinement. A fractional shift
            // must improve the fit enough to justify resampling the grain.
            let mut best = self.fractional_error(center, motion);
            for step in [0.5, 0.25] {
                let [x, y] = motion.fraction;
                for dy in [-step, 0., step] {
                    for dx in [-step, 0., step] {
                        let mut trial = motion;
                        trial.fraction = [x + dx, y + dy];
                        let cost = self.fractional_error(center, trial);
                        if cost + 0.12 < best {
                            best = cost;
                            motion = trial;
                        }
                    }
                }
            }
            error = error.min(best);
        }
        motion.confidence = (1. - (error / 27.).powi(2)).max(0.);
        motion
    }

    fn confidence(&self, i: usize, motion: Match) -> f32 {
        let a = motion.sample(&self.before, i, self.width, -1);
        let b = f32::from(self.middle[i]);
        let c = motion.sample(&self.after, i, self.width, 1);
        // Fast disocclusions, silhouettes and strong highlights should
        // contribute nothing even if most of the block is a good match.
        let change = (a - b).abs().max((c - b).abs());
        let disagreement = (a - c).abs();
        let cost = (change / 52.).powi(2) + (disagreement / 42.).powi(2);
        motion.confidence * (1. - cost).max(0.)
    }
}

pub(super) fn stabilize(a: &RgbImage, b: &RgbImage, c: &RgbImage, subpixel: bool) -> Result<RgbImage> {
    ensure!(a.dimensions() == b.dimensions() && b.dimensions() == c.dimensions(), "size change");
    let width = b.width() as usize;
    let height = b.height() as usize;
    if width <= 2 * BORDER || height <= 2 * BORDER {
        return Ok(b.clone());
    }
    let gray = |rgb: &RgbImage| {
        rgb.as_raw().as_chunks::<3>().0.iter().map(|value| {
            super::luma(value) as u8
        }).collect()
    };
    let window = Window {
        before: gray(a),
        middle: gray(b),
        after: gray(c),
        width,
        height,
    };
    let columns = width.div_ceil(STEP) + 1;
    let mut tracks = vec![Match::default(); columns * (height.div_ceil(STEP) + 1)];
    tracks.par_iter_mut().enumerate().for_each(|(i, motion)| {
        *motion = window.track(i % columns * STEP, i / columns * STEP, subpixel);
    });

    let mut output = b.clone();
    output.as_mut().par_chunks_exact_mut(3 * width).enumerate().for_each(|(y, row)| {
        let v = (y % STEP) as f32 / STEP as f32;
        for x in 0..width {
            let i = x + y * width;
            let base = x / STEP + y / STEP * columns;
            let u = (x % STEP) as f32 / STEP as f32;
            let mut delta = [0.; 3];
            for (offset, blend) in [
                (0, (1. - u) * (1. - v)),
                (1, u * (1. - v)),
                (columns, (1. - u) * v),
                (columns + 1, u * v),
            ] {
                let motion = tracks[base + offset];
                if blend == 0. || motion.confidence == 0. {
                    continue;
                }
                let weight = blend * window.confidence(i, motion);
                if weight == 0. {
                    continue;
                }
                for (k, change) in delta.iter_mut().enumerate() {
                    let old = motion.sample(a.as_raw(), 3 * i + k, width, -3);
                    let next = motion.sample(c.as_raw(), 3 * i + k, width, 3);
                    let now = f32::from(b.as_raw()[3 * i + k]);
                    *change += weight * (old + next - 2. * now);
                }
            }
            for (k, change) in delta.into_iter().enumerate() {
                let channel = &mut row[3 * x + k];
                *channel = (f32::from(*channel) + (0.25 * change).clamp(-12., 12.)).round() as u8;
            }
        }
    });
    Ok(output)
}

#[test]
fn follows_moving_grain_without_a_trail_at_a_disocclusion() -> Result<()> {
    use image::Rgb;
    let frame = |delta: i32| {
        RgbImage::from_fn(96, 72, |x, y| {
            let phase = (x as i32 - delta + 2 * y as i32).rem_euclid(17);
            Rgb([(phase * 10 + 25) as u8; 3])
        })
    };
    let a = frame(-4);
    let b = frame(0);
    let c = frame(4);
    let stable = stabilize(&a, &b, &c, false)?;
    assert_eq!(stable, b);
    let mut noisy = b.clone();
    let value = b.get_pixel(48, 36)[0];
    noisy.put_pixel(48, 36, Rgb([value + 18; 3]));
    noisy.put_pixel(54, 40, Rgb([255; 3]));
    let filtered = stabilize(&a, &noisy, &c, false)?;
    assert!(filtered.get_pixel(48, 36)[0] <= value + 13);
    assert_eq!(filtered.get_pixel(54, 40)[0], 255);
    Ok(())
}

#[test]
fn resolves_a_fast_fractional_edge_and_rejects_new_highlights() -> Result<()> {
    use image::Rgb;
    let image = |offset: f32| {
        RgbImage::from_fn(128, 96, |x, y| {
            let s = x as f32 - 60. - offset;
            let ridge = (-0.055 * s * s).exp();
            let band = 0.88 + 0.12 * (y as f32 * 0.67).cos();
            Rgb([(27. + 190. * ridge * band).round() as u8; 3])
        })
    };
    let a = image(-12.5);
    let mut b = image(0.);
    let c = image(12.5);
    let gray = |source: &RgbImage| {
        source.pixels().map(|p| {
            p[0]
        }).collect()
    };
    let window = Window {
        before: gray(&a),
        middle: gray(&b),
        after: gray(&c),
        width: 128,
        height: 96,
    };
    let track = window.track(60, 48, true);
    let dx = track.shift as f32 + track.fraction[0];
    assert!((dx - 12.5).abs() < 0.26, "estimated displacement {dx}");
    b.put_pixel(60, 48, Rgb([15; 3]));
    b.put_pixel(44, 48, Rgb([255; 3]));
    let filtered = stabilize(&a, &b, &c, true)?;
    assert_eq!(filtered.get_pixel(60, 48)[0], 15);
    assert_eq!(filtered.get_pixel(44, 48)[0], 255);
    assert!(filtered.get_pixel(61, 48)[0].abs_diff(b.get_pixel(61, 48)[0]) <= 5);
    Ok(())
}
