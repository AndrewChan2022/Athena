//! Bidirectional offline reconstruction of soap reflections from full Prism EXRs.
//! Keep five unmodified sources. Only the temporary RGB copy is graded.
#[path = "geometry.rs"]
pub(crate) mod geometry;
#[path = "exposure.rs"]
mod exposure;
#[path = "highlight.rs"]
mod highlight;
#[path = "outline.rs"]
mod outline;

use anyhow::{Context, Result, ensure};
use exr::{meta::attribute::Chromaticities, prelude::*};
use glam::{Vec2 as Point, Vec3};
use rayon::prelude::*;
use std::{collections::VecDeque, path::Path};

#[derive(Clone, Copy, Default)]
struct Pixel {
    color: Vec3,
    normal: Vec3,
    motion: Point,
    depth: f32,
    variance: f32,
    object: u32,
    material: u32,
    valid: bool,
    film: bool,
}

struct Frame {
    width: usize,
    height: usize,
    pixels: Vec<Pixel>,
}

impl Frame {
    fn load(path: &Path) -> Result<(Self, Chromaticities)> {
        let file = read_first_flat_layer_from_file(path)?;
        let space = file.attributes.chromaticities.context("missing EXR primaries")?;
        let layer = file.layer_data;
        let width = layer.size.width();
        let height = layer.size.height();
        let mut pixels = vec![Pixel::default(); width * height];
        let channels = &layer.channel_data.list;
        let channel = |key: &str| {
            channels
                .iter()
                .find(|c| c.name == *key)
                .with_context(|| format!("missing {key} in {}", path.display()))
        };
        for key in ["Object", "Material", "Motion.Valid"] {
            let FlatSamples::U32(values) = &channel(key)?.sample_data else {
                anyhow::bail!("expected integer {key}");
            };
            ensure!(values.len() == pixels.len(), "subsampled {key}");
            for (p, &value) in pixels.iter_mut().zip(values) {
                match key {
                    "Object" => p.object = value,
                    "Material" => p.material = value,
                    _ => p.valid = value != 0,
                }
            }
        }
        for key in [
            "R",
            "G",
            "B",
            "Normal.X",
            "Normal.Y",
            "Normal.Z",
            "Motion.X",
            "Motion.Y",
            "Variance",
            "Z",
            "Transmission.R",
            "Transmission.G",
            "Transmission.B",
        ] {
            let FlatSamples::F32(values) = &channel(key)?.sample_data else {
                anyhow::bail!("expected float {key}");
            };
            ensure!(values.len() == pixels.len(), "subsampled {key}");
            for (p, &value) in pixels.iter_mut().zip(values) {
                ensure!(value.is_finite(), "non-finite {key}");
                match key {
                    "R" => p.color.x = value,
                    "G" => p.color.y = value,
                    "B" => p.color.z = value,
                    "Normal.X" => p.normal.x = value,
                    "Normal.Y" => p.normal.y = value,
                    "Normal.Z" => p.normal.z = value,
                    "Motion.X" => p.motion.x = value,
                    "Motion.Y" => p.motion.y = value,
                    "Variance" => p.variance = value.max(0.),
                    "Z" => p.depth = value,
                    _ => p.film |= value > 0.,
                }
            }
        }
        Ok((
            Self {
                width,
                height,
                pixels,
            },
            space,
        ))
    }

    fn nearest(&self, xy: Point) -> Option<Pixel> {
        let q = xy.round();
        if !q.is_finite()
            || q.min_element() < 0.
            || q.x >= self.width as f32
            || q.y >= self.height as f32
        {
            return None;
        }
        Some(self.pixels[q.y as usize * self.width + q.x as usize])
    }

    fn sample(&self, xy: Point, p: Pixel) -> Option<Pixel> {
        let mut q = self.nearest(xy)?;
        if !q.compatible(p) {
            return None;
        }
        let base = xy.floor();
        let t = xy - base;
        let mut sum = Vec3::ZERO;
        let mut total = 0.;
        for (offset, weight) in [
            (Point::ZERO, (1. - t.x) * (1. - t.y)),
            (Point::X, t.x * (1. - t.y)),
            (Point::Y, (1. - t.x) * t.y),
            (Point::ONE, t.x * t.y),
        ] {
            if let Some(tap) = self.nearest(base + offset) {
                if tap.compatible(p) {
                    sum += tap.color * weight;
                    total += weight;
                }
            }
        }
        if total < 0.75 {
            return None;
        }
        q.color = sum / total;
        Some(q)
    }
}

impl Pixel {
    fn compatible(self, other: Pixel) -> bool {
        self.film
            && self.object != 0
            && self.object == other.object
            && self.material == other.material
            && self.normal.dot(other.normal) > 0.97
            && (self.depth - other.depth).abs() < 0.035 * other.depth
    }

    fn sigma(self) -> f32 {
        let value = self.color.max_element();
        0.002 + 0.034 * value + 0.65 * self.variance.sqrt().min(0.27 * value + 0.003)
    }
}

// Motion stores previous minus current. Invert the future frame's field
// locally and check its round trip. Refuse missing or newly visible hits.
fn warp(p: Pixel, xy: Point, next: &Frame, forward: bool) -> Option<(Pixel, Point)> {
    let mut uv = xy;
    if forward {
        if p.valid {
            uv -= p.motion;
        }
        for _ in 0..2 {
            let q = next.nearest(uv)?;
            if !q.valid || !q.compatible(p) {
                return None;
            }
            uv = xy - q.motion;
        }
    } else if p.valid {
        uv += p.motion;
    } else {
        return None;
    }
    let q = next.sample(uv, p)?;
    if forward && (!q.valid || (uv + q.motion - xy).length() > 0.45) {
        return None;
    }
    Some((q, uv))
}

// Film geometry and reflected light can move in different directions.
// Measure agreement in RGB and reject a shifting pane or a highlight flash.
fn resolve(frames: &VecDeque<Frame>, center: usize, i: usize) -> Vec3 {
    let frame = &frames[center];
    let p = frame.pixels[i];
    if !p.film || p.object == 0 {
        return p.color;
    }
    let xy = Point::new((i % frame.width) as f32, (i / frame.width) as f32);
    let highlight = highlight::Patch::new(frame, xy, p);
    let sigma = p.sigma();
    let mut sum = p.color;
    let mut total = 1.;
    for direction in [-1isize, 1] {
        let mut origin = xy;
        let mut hit = p;
        let mut trust = 1.;
        for step in 1..=2 {
            let Some(other) = frames.get(center.wrapping_add_signed(direction * step)) else {
                break;
            };
            let Some((q, uv)) = warp(hit, origin, other, direction > 0) else {
                break;
            };
            let (q, uv) = highlight
                .as_ref()
                .and_then(|patch| patch.align(other, uv, q, direction > 0))
                .unwrap_or((q, uv));
            if !q.compatible(p) {
                break;
            }
            let noise = sigma + q.sigma().min(1.5 * sigma);
            let error = (p.color - q.color).abs().max_element() / noise;
            if error >= 1.8 {
                break;
            }
            // A small cross around the corresponding pixel catches edges
            // that pass the single-pixel color check by coincidence.
            let mut patch = 0.;
            let mut count = 0;
            for offset in [Point::X, -Point::X, Point::Y, -Point::Y] {
                if let Some(a) = frame.nearest(xy + offset) {
                    let tap = if highlight.is_some() {
                        other.sample(uv + offset, q)
                    } else {
                        other.nearest(uv + offset)
                    };
                    if let Some(b) = tap {
                        if a.compatible(p) && b.compatible(q) {
                            patch +=
                                ((a.color - b.color).abs().max_element() / (noise + a.sigma())).min(3.);
                            count += 1;
                        }
                    }
                }
            }
            if count < 2 {
                break;
            }
            let mismatch = patch / count as f32;
            trust *= (-0.9 * mismatch * mismatch).exp();
            let weight = trust * (1. - (error / 1.8).powi(2)).powi(2);
            sum += q.color * weight;
            total += weight;
            origin = uv;
            hit = q;
            trust *= 0.65;
        }
    }
    sum / total
}

// Residual grain under a moving reflection often fails the temporal
// consistency test. Use a compact same-film stencil after reprojection.
// Opposing samples must both agree with the centre to preserve thin lines.
fn finish(frame: &Frame, resolved: &[Vec3], i: usize) -> Vec3 {
    let p = frame.pixels[i];
    let center = resolved[i];
    let w = frame.width;
    if !p.film || i < w || i + w >= resolved.len() || i % w == 0 || i % w == w - 1 {
        return center;
    }
    let mut total = 1.;
    let mut sum = center;
    for step in [1, w, w - 1, w + 1] {
        let a = frame.pixels[i - step];
        let b = frame.pixels[i + step];
        if !a.compatible(p) || !b.compatible(p) {
            continue;
        }
        let left = resolved[i - step];
        let right = resolved[i + step];
        let limit = 1.6 * p.sigma() + a.sigma().min(b.sigma()) + 0.005;
        let delta = (left - center).abs().max((right - center).abs()).max_element();
        let weight = 0.48 / (1. + (delta / limit).powi(4));
        total += 2. * weight;
        sum += (left + right) * weight;
    }
    sum / total
}

fn save(path: &Path, frame: &Frame, rgb: &[Vec3], space: Chromaticities) -> Result<()> {
    let channels = SpecificChannels::rgb(|pos: Vec2<usize>| {
        let c = rgb[pos.y() * frame.width + pos.x()];
        (c.x, c.y, c.z)
    });
    let mut image = Image::from_channels((frame.width, frame.height), channels);
    image.attributes.chromaticities = Some(space);
    image.write().to_file(path)?;
    Ok(())
}

pub(super) fn run(input: &Path, output: &Path, prefix: &str, count: usize) -> Result<()> {
    ensure!(count >= 3 && prefix == "bubbles", "expected a soap film sequence");
    let name = |i| format!("{prefix}-{i:03}.exr");
    for i in 0..count {
        ensure!(input.join(name(i)).is_file(), "missing frame {i}");
    }
    std::fs::create_dir(output)?;
    let mut frames = VecDeque::new();
    let mut light = VecDeque::new();
    let mut first = 0;
    let mut signature = None;
    for i in 0..count {
        if i > 2 {
            frames.pop_front();
            light.pop_front();
            first += 1;
        }
        while first + frames.len() <= (i + 2).min(count - 1) {
            let (frame, space) = Frame::load(&input.join(name(first + frames.len())))?;
            let current = (frame.width, frame.height, space);
            ensure!(
                *signature.get_or_insert(current) == current,
                "frame dimensions or primaries changed"
            );
            light.push_back(exposure::illumination(&frame));
            frames.push_back(frame);
        }
        let center = i - first;
        let frame = &frames[center];
        let rgb: Vec<_> =
            (0..frame.pixels.len()).into_par_iter().map(|j| resolve(&frames, center, j)).collect();
        let filtered: Vec<_> =
            (0..frame.pixels.len()).into_par_iter().map(|j| finish(frame, &rgb, j)).collect();
        let result: Vec<_> = (0..frame.pixels.len())
            .into_par_iter()
            .map(|j| highlight::antialias(frame, &filtered, j))
            .collect();
        let balanced = exposure::balance(&frames, &light, center, &result);
        let output_rgb = outline::filter(frame, &balanced);
        save(&output.join(name(i)), frame, &output_rgb, signature.unwrap().2)?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    fn frame(level: f32) -> Frame {
        let sample = Pixel {
            film: true,
            valid: true,
            normal: Vec3::Z,
            object: 9,
            depth: 3.,
            variance: 0.0004,
            color: Vec3::splat(level),
            ..Default::default()
        };
        Frame {
            width: 7,
            height: 5,
            pixels: vec![sample; 35],
        }
    }

    #[test]
    fn reduces_grain_without_recursive_feedback() {
        let frames = VecDeque::from([frame(0.2), frame(0.2), frame(0.22), frame(0.2), frame(0.2)]);
        let result = resolve(&frames, 2, 17);
        assert!(result.x > 0.2 && result.x < 0.21);
        assert_eq!(frames[2].pixels[17].color.x, 0.22);
        assert_eq!(result, resolve(&frames, 2, 17));
    }

    #[test]
    fn rejects_crossings_flashes_and_invalid_correspondence() {
        let mut frames = VecDeque::from([frame(0.2), frame(0.22), frame(0.2)]);
        frames[0].pixels[17].object = 3;
        frames[2].pixels[17].depth = 3.5;
        assert_eq!(resolve(&frames, 1, 17), Vec3::splat(0.22));
        frames[0] = frame(0.2);
        frames[2] = frame(0.2);
        frames[1].pixels[17].valid = false;
        frames[2].pixels[17].valid = false;
        assert_eq!(resolve(&frames, 1, 17), Vec3::splat(0.22));
        frames[1] = frame(1.5);
        assert_eq!(resolve(&frames, 1, 17), Vec3::splat(1.5));
        frames[1] = frame(0.22);
        frames[1].pixels[17].film = false;
        assert_eq!(resolve(&frames, 1, 17), Vec3::splat(0.22));
    }

    #[test]
    fn residual_pass_respects_a_thin_highlight_and_a_material_boundary() {
        let mut field = frame(0.2);
        let mut image = vec![Vec3::splat(0.2); field.pixels.len()];
        image[17] = Vec3::splat(0.22);
        assert!(finish(&field, &image, 17).x < 0.21);
        image[17] = Vec3::splat(2.);
        assert!(finish(&field, &image, 17).x > 1.999);
        image[17] = Vec3::splat(0.22);
        field.pixels[17].material = 7;
        assert_eq!(finish(&field, &image, 17), image[17]);
    }

    #[test]
    fn follows_translating_highlights_in_both_directions() {
        let mut frames = VecDeque::from([frame(0.1), frame(0.1), frame(0.1)]);
        for (i, frame) in frames.iter_mut().enumerate() {
            for p in &mut frame.pixels {
                p.motion.x = -1.;
            }
            frame.pixels[16 + i].color = Vec3::splat(0.8);
        }
        for i in 0..3 {
            assert!((resolve(&frames, i, 16 + i).x - 0.8).abs() < 1e-5);
            assert!((resolve(&frames, i, 17 + i).x - 0.1).abs() < 1e-5);
        }
    }

    fn ramp(shift: f32) -> Frame {
        let mut image = frame(0.);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            let distance = (i % image.width) as f32 - 3. - shift;
            pixel.color = Vec3::splat(0.5 + 0.13 * distance);
        }
        image
    }

    #[test]
    fn aligns_a_sliding_window_on_stationary_film() {
        let current = ramp(0.);
        let xy = Point::new(3., 2.);
        let patch = highlight::Patch::new(&current, xy, current.pixels[17]).unwrap();
        for shift in [-0.45, 0.45] {
            let next = ramp(shift);
            let q = next.pixels[17];
            let (aligned, uv) = patch.align(&next, xy, q, true).unwrap();
            assert!((uv.x - 3. - shift).abs() < 0.15);
            assert_eq!(uv.y, xy.y);
            assert!((aligned.color.x - 0.5).abs() < 0.02);
            assert_eq!(aligned.motion, Point::ZERO);
        }
    }

    #[test]
    fn rejects_a_changed_patch_and_missing_motion() {
        let current = ramp(0.);
        let xy = Point::new(3., 2.);
        let patch = highlight::Patch::new(&current, xy, current.pixels[17]).unwrap();
        let mut next = ramp(0.45);
        next.pixels[18].object = 8;
        assert!(patch.align(&next, xy, next.pixels[17], true).is_none());
        next = ramp(0.45);
        next.pixels[17].valid = false;
        assert!(patch.align(&next, xy, next.pixels[17], true).is_none());
        let flash = frame(4.);
        assert!(patch.align(&flash, xy, flash.pixels[17], true).is_none());
    }

    #[test]
    fn conserves_linear_energy_and_respects_film_boundaries() {
        let mut field = frame(0.15);
        let mut rgb = vec![Vec3::splat(0.15); field.pixels.len()];
        rgb[0] = Vec3::new(0.4, 0.38, 0.28);
        rgb[17] = Vec3::splat(9.);
        field.pixels[1].object = 3;
        field.pixels[7].film = false;
        let result: Vec<_> = (0..rgb.len()).map(|i| highlight::antialias(&field, &rgb, i)).collect();
        assert!(result[0].x < rgb[0].x);
        assert!(result[17].x > 8.97);
        assert_eq!(result[1], rgb[1]);
        assert_eq!(result[7], rgb[7]);
        let difference: Vec3 = result.iter().zip(rgb).map(|(a, b)| *a - b).sum();
        assert!(difference.abs().max_element() < 1e-5);
    }
}
