//! Offline suppression of short luminance reversals in fixed-camera PNG sequences.
#[path = "deflicker/motion.rs"]
mod motion;
#[path = "deflicker/coverage.rs"]
mod coverage;
#[path = "deflicker/film.rs"]
mod film;

use anyhow::{Result, ensure};
use image::RgbImage;
use rayon::prelude::*;
use std::path::Path;

fn luma(rgb: &[u8]) -> i32 {
    (54 * i32::from(rgb[0]) + 183 * i32::from(rgb[1]) + 19 * i32::from(rgb[2]) + 128) >> 8
}

// Never propagate filtered output into the next estimate. A monotone change
// or a large contrast transition can be genuine motion. Keep it untouched.
fn stabilize(a: &RgbImage, b: &RgbImage, c: &RgbImage) -> Result<RgbImage> {
    ensure!(a.dimensions() == b.dimensions() && b.dimensions() == c.dimensions(), "size change");
    let mut out = b.clone();
    let pitch = 3 * b.width() as usize;
    let mut risk = vec![0u16; b.len() / 3];
    risk.par_iter_mut().enumerate().for_each(|(i, value)| {
        let j = 3 * i;
        let x = luma(&a.as_raw()[j..]);
        let y = luma(&b.as_raw()[j..]);
        let z = luma(&c.as_raw()[j..]);
        *value = ((x - z).pow(2) + ((y - x).pow(2) + (y - z).pow(2)) / 4).min(65535) as u16;
    });
    out.as_mut().par_chunks_exact_mut(pitch).enumerate().for_each(|(row, line)| {
        if row == 0 || row + 1 == b.height() as usize {
            return;
        }
        for x in 1..b.width() as usize - 1 {
            let j = row * pitch + 3 * x;
            let before = &a.as_raw()[j..j + 3];
            let now = &b.as_raw()[j..j + 3];
            let after = &c.as_raw()[j..j + 3];
            let left = luma(before) - luma(now);
            let right = luma(after) - luma(now);
            if left * right <= 0 || left.abs().max(right.abs()) >= 32 {
                continue;
            }
            // Reject moving boundaries using agreement of the two adjacent
            // frames in a 3x3 patch. The centre gets extra weight.
            let mut cost = 4 * u32::from(risk[j / 3]);
            for y in row - 1..=row + 1 {
                let index = y * (pitch / 3) + x;
                cost += u32::from(risk[index - 1]) + u32::from(risk[index]) + u32::from(risk[index + 1]);
            }
            let weight = 0.25 * (1. - cost as f32 / (13. * 400.)).max(0.);
            for k in 0..3 {
                let change = f32::from(before[k]) + f32::from(after[k]) - 2. * f32::from(now[k]);
                let correction = (weight * change).clamp(-8., 8.);
                line[3 * x + k] = (f32::from(now[k]) + correction).round() as u8;
            }
        }
    });
    Ok(out)
}

fn load(path: &Path) -> Result<RgbImage> {
    let frame = image::open(path)?;
    ensure!(
        frame.color() == image::ColorType::Rgb8 || frame.color() == image::ColorType::Rgba8,
        "expected 8-bit RGB or opaque RGBA"
    );
    if let Some(rgba) = frame.as_rgba8() {
        for pixel in rgba.pixels() {
            ensure!(pixel[3] == 255, "transparent input");
        }
    }
    Ok(frame.into_rgb8())
}

// The EXR pass already resolves part of the temporal error. Retain four
// fifths of the display correction after pairing, preserving more contrast.
fn geometry_finish(current: &RgbImage, mut corrected: RgbImage) -> RgbImage {
    for (out, &source) in corrected.as_mut().iter_mut().zip(current.as_raw()) {
        *out = ((4 * u16::from(*out) + u16::from(source) + 2) / 5) as u8;
    }
    corrected
}

#[test]
fn geometry_finish_preserves_constants_and_limits_correction() {
    let current = RgbImage::from_raw(1, 1, vec![255, 0, 131]).unwrap();
    let corrected = RgbImage::from_raw(1, 1, vec![0, 255, 131]).unwrap();
    assert_eq!(geometry_finish(&current, corrected).as_raw(), &[51, 204, 131]);
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mode = args.get(4).map(String::as_str);
    if mode == Some("--geometry") && args.len() == 5 {
        ensure!(args[2] == "splash", "--geometry requires full splash exposures");
        return film::geometry::run(Path::new(&args[0]), Path::new(&args[1]), args[3].parse()?);
    }
    if mode == Some("--film") && args.len() == 5 {
        return film::run(Path::new(&args[0]), Path::new(&args[1]), &args[2], args[3].parse()?);
    }
    let finish = mode == Some("--geometry-finish");
    let follow = finish || matches!(mode, Some("--motion" | "--subpixel" | "--coverage" | "--overlap"));
    ensure!(
        args.len() == 4 || (follow && args.len() == 5),
        "deflicker <input dir> <new output dir> <prefix> <frame count> [--motion|--subpixel|--coverage|--overlap|--film|--geometry|--geometry-finish]"
    );
    let source = Path::new(&args[0]);
    let target = Path::new(&args[1]);
    let count = args[3].parse::<usize>()?;
    ensure!(count >= 3 && !args[2].contains(['/', '\\', ':']), "invalid count or prefix");
    let name = |i: usize| {
        format!("{}-{i:03}.png", args[2])
    };
    for i in 0..count {
        ensure!(source.join(name(i)).is_file(), "missing frame {i}");
    }
    std::fs::create_dir(target)?;
    let mut previous = load(&source.join(name(0)))?;
    let mut current = load(&source.join(name(1)))?;
    previous.save(target.join(name(0)))?;
    for i in 1..count - 1 {
        let next = load(&source.join(name(i + 1)))?;
        let filtered = if finish || matches!(mode, Some("--coverage" | "--overlap")) {
            let stable = motion::stabilize(&previous, &current, &next, true)?;
            let corrected = coverage::resolve(&previous, &current, &next, &stable, finish || mode == Some("--overlap"));
            if finish {
                geometry_finish(&current, corrected)
            } else {
                corrected
            }
        } else if follow {
            motion::stabilize(&previous, &current, &next, mode == Some("--subpixel"))?
        } else {
            stabilize(&previous, &current, &next)?
        };
        filtered.save(target.join(name(i)))?;
        previous = current;
        current = next;
    }
    current.save(target.join(name(count - 1)))?;
    Ok(())
}

#[test]
fn removes_small_reversals_and_keeps_ramps_edges_and_flashes() -> Result<()> {
    let flat = |x| {
        RgbImage::from_pixel(5, 5, image::Rgb([x; 3]))
    };
    let center = flat(110);
    assert_eq!(stabilize(&flat(100), &center, &flat(120))?, center);
    assert_eq!(stabilize(&flat(10), &center, &flat(10))?, center);
    let mut next = flat(100);
    next.put_pixel(1, 2, image::Rgb([255; 3]));
    assert_eq!(stabilize(&flat(100), &center, &next)?.get_pixel(2, 2)[0], 110);
    let filtered = stabilize(&flat(100), &center, &flat(100))?;
    assert_eq!(filtered.get_pixel(2, 2)[0], 106);
    Ok(())
}
