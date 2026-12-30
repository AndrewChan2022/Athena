//! Resolve flickering partial pixel coverage without borrowing colour from a
//! disappearing strand. Only the centre frame supplies spatial samples.
use image::RgbImage;
use rayon::prelude::*;

// A short, symmetric temporal aperture for partial coverage. Neighbouring
// frames vote on luminance only. Move toward an *actual* adjacent colour
// on this frame, clipping the correction to the local edge segment.
fn aperture(
    luminance: &[f32],
    before: f32,
    after: f32,
    i: usize,
    stride: usize,
    plate: &[u8],
) -> [f32; 3] {
    let center = luminance[i];
    let left = before - center;
    let right = after - center;
    // Preserve ramps, sustained occlusions and one-frame flashes.
    let motion = ((before - after).abs() - 8.) / 24.;
    if left * right <= 0. || motion <= 0. {
        return [0.; 3];
    }
    let sign = left.signum();
    let mut best = 0.;
    let mut index = i;
    for j in [i - 1, i + 1, i - stride, i + stride] {
        let contrast = (luminance[j] - center) * sign;
        if contrast > best {
            best = contrast;
            index = j;
        }
    }
    if best < 8. {
        return [0.; 3];
    }
    let reversal = left.abs().min(right.abs());
    let move_by = (0.24 * reversal).min(14.) * motion.min(1.);
    let amount = (move_by / best).min(0.32);
    std::array::from_fn(|k| {
        let target = f32::from(plate[3 * index + k]);
        let now = f32::from(plate[3 * i + k]);
        (amount * (target - now)).clamp(-14., 14.)
    })
}

pub(super) fn resolve(
    a: &RgbImage,
    b: &RgbImage,
    c: &RgbImage,
    stable: &RgbImage,
    overlap: bool,
) -> RgbImage {
    let width = b.width() as usize;
    let height = b.height() as usize;
    if width < 3 || height < 3 {
        return stable.clone();
    }
    // A time-varying edge has a changing *difference* across two pixels.
    // Using the same coefficient at both ends prevents a net brightness drift.
    let luminance = |image: &RgbImage| {
        image.as_raw().as_chunks::<3>().0.iter().map(|rgb| {
            super::luma(rgb) as f32
        }).collect::<Vec<_>>()
    };
    let before = luminance(a);
    let center = luminance(b);
    let after = luminance(c);
    let mut out = stable.clone();
    out.as_mut().par_chunks_exact_mut(width * 3).enumerate().for_each(|(y, line)| {
        for x in 0..width {
            let i = x + y * width;
            let mut flux = [0.; 3];
            for (nx, ny) in [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ] {
                if nx >= width || ny >= height {
                    continue;
                }
                let j = nx + ny * width;
                let edge = center[i] - center[j];
                let variation = ((before[i] - before[j] - edge).abs()
                    + (after[i] - after[j] - edge).abs()) * 0.5;
                // Pure flashes have identical endpoints. A stationary texture
                // and a constant exposure ramp have zero edge variation.
                let speed = (before[i] - after[i]).abs().max((before[j] - after[j]).abs());
                let support = ((speed - 6.) / 30.).clamp(0., 1.);
                let weight = 0.14 * support * ((variation - 5.) / 26.).clamp(0., 1.);
                for (k, value) in flux.iter_mut().enumerate() {
                    let here = f32::from(stable.as_raw()[3 * i + k]);
                    let there = f32::from(stable.as_raw()[3 * j + k]);
                    *value += (weight * (there - here)).clamp(-6., 6.);
                }
            }
            if overlap && x > 0 && y > 0 && x + 1 < width && y + 1 < height {
                let correction = aperture(&center, before[i], after[i], i, width, stable.as_raw());
                for (k, value) in flux.iter_mut().enumerate() {
                    *value = 0.48 * *value + correction[k];
                }
            }
            for (k, value) in flux.into_iter().enumerate() {
                let channel = &mut line[3 * x + k];
                *channel = (f32::from(*channel) + value).round() as u8;
            }
        }
    });
    out
}

#[test]
fn fixed_grain_ramps_and_flashes_are_unchanged() {
    let frame = |offset| {
        RgbImage::from_fn(41, 23, |x, y| {
            image::Rgb([((x * 17 + y * 19) % 125) as u8 + offset; 3])
        })
    };
    let b = frame(45);
    assert_eq!(resolve(&b, &b, &b, &b, false), b);
    assert_eq!(resolve(&frame(0), &b, &frame(90), &b, false), b);
    assert_eq!(resolve(&frame(0), &b, &frame(0), &b, false), b);
}

#[test]
fn crossing_strand_preserves_integrated_coverage_without_trails() {
    let line = |column: u32| {
        RgbImage::from_fn(31, 9, |x, _| {
            let gray = if x == column {
                200
            } else {
                40
            };
            image::Rgb([gray; 3])
        })
    };
    let b = line(15);
    let out = resolve(&line(14), &b, &line(16), &b, false);
    assert_eq!(out.get_pixel(17, 4)[0], 40);
    assert_eq!(out.get_pixel(15, 4)[0], 188);
    let sum = |frame: &RgbImage| {
        frame.as_raw().iter().copied().map(u64::from).sum::<u64>()
    };
    assert_eq!(sum(&out), sum(&b));
}

#[test]
fn resolves_a_reversal_but_never_imports_occluded_colour() {
    let mut frame = RgbImage::from_pixel(7, 7, image::Rgb([50; 3]));
    let a = frame.clone();
    let mut c = frame.clone();
    c.put_pixel(3, 3, image::Rgb([0, 120, 0]));
    assert_eq!(resolve(&a, &frame, &c, &frame, true), frame);
    frame.put_pixel(3, 3, image::Rgb([184; 3]));
    let filtered = resolve(&a, &frame, &c, &frame, true);
    let pixel = filtered.get_pixel(3, 3);
    assert!(pixel[0] < 177);
    assert_eq!(pixel[0], pixel[1]);
    assert_eq!(pixel[1], pixel[2]);
    assert_eq!(resolve(&a, &frame, &a, &frame, true), frame);
}
