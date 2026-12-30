//! Three full, unmodified exposures. Transient liquid triangles have no
//! reliable primitive correspondence. Fit an opposite pair of displacements
//! using the two depth/normal fields, never a re-used triangle index.
use super::{Frame, Pixel, Point, Vec3, save};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::path::Path;

fn surface(p: Pixel, q: Pixel) -> bool {
    p.object != 0
        && p.object == q.object
        && p.material == q.material
        && p.depth > 0.
        && q.depth > 0.
        && (p.depth - q.depth).abs() < 0.012 * p.depth
        && p.normal.dot(q.normal) > 0.9
}

fn geometry_cost(p: Pixel, q: Pixel) -> f32 {
    let slope = (1. - p.normal.dot(q.normal)).max(0.);
    slope + 4. * (p.depth - q.depth).abs() / p.depth
}

const CROSS: [Point; 4] = [Point::X, Point::Y, Point::NEG_X, Point::NEG_Y];

fn score(frames: &VecDeque<Frame>, xy: Point, delta: Point, p: Pixel) -> Option<(f32, Vec3)> {
    let a = frames[0].nearest(xy - delta)?;
    let b = frames[2].nearest(xy + delta)?;
    if !surface(p, a) || !surface(p, b) {
        return None;
    }
    // A recorded correspondence must agree with the proposed flow.
    if (p.valid && (p.motion + delta).length() > 0.8) || (b.valid && (b.motion + delta).length() > 0.8) {
        return None;
    }
    let mut error = geometry_cost(p, a) + geometry_cost(p, b);
    let noise = 0.01 + p.sigma();
    // A reflection or a grain boundary can move across the same surface.
    // Both endpoints must agree individually, even if their mean fits.
    let mismatch = (a.color - p.color).abs().max((b.color - p.color).abs()).max_element();
    error += 0.009 * (mismatch / noise).min(8.);
    let mut support = 0;
    for offset in CROSS {
        let center = frames[1].nearest(xy + offset)?;
        let left = frames[0].nearest(xy + offset - delta)?;
        let right = frames[2].nearest(xy + offset + delta)?;
        // Reject a newly exposed background, a silhouette changing sides,
        // and one-pixel fragments with no same-surface support.
        let inside = surface(p, center);
        if inside != surface(a, left) || inside != surface(b, right) {
            return None;
        }
        if inside {
            error += geometry_cost(center, left) + geometry_cost(center, right);
            let delta = (left.color - center.color).abs().max((right.color - center.color).abs());
            error += 0.006 * (delta.max_element() / (center.sigma() + 0.01)).min(8.);
            support += 1;
        }
    }
    if support < 2 {
        return None;
    }
    let cost = error / (support + 1) as f32 + 0.0005 * delta.length_squared();
    Some((cost, (a.color + b.color) * 0.5))
}

fn resolve(frames: &VecDeque<Frame>, i: usize) -> Vec3 {
    let current = &frames[1];
    let p = current.pixels[i];
    if p.object == 0 || p.depth <= 0. || p.film || (p.valid && p.motion == Point::ZERO) {
        return p.color;
    }
    let xy = Point::new((i % current.width) as f32, (i / current.width) as f32);
    let mut low = p.color;
    let mut high = p.color;
    let mut sum = Vec3::ZERO;
    let mut count = 0.;
    for offset in CROSS {
        if let Some(tap) = current.nearest(xy + offset) {
            if surface(p, tap) {
                low = low.min(tap.color);
                high = high.max(tap.color);
                sum += tap.color;
                count += 1.;
            }
        }
    }
    if count < 2. {
        return p.color;
    }
    let mut best = 0.075;
    let mut target = p.color;
    let mut shift = Point::ZERO;
    // Try zero first. The nonnegative displacement penalty then gives
    // a lower bound for every remaining candidate, including on flat wood.
    if let Some((cost, color)) = score(frames, xy, Point::ZERO, p) {
        if cost < best {
            best = cost;
            target = color;
        }
    }
    let radius = ((current.width + 159) / 160).clamp(2, 12) as i32;
    // Search sparsely first, then fit the nearest pixel. Static geometry
    // with missing vectors can compete at zero displacement.
    for stride in [2, 1] {
        let origin = shift;
        let extent = match stride {
            2 => (radius + 1) / 2,
            _ => 1,
        };
        for y in -extent..=extent {
            for x in -extent..=extent {
                let delta = origin + Point::new((x * stride) as f32, (y * stride) as f32);
                if delta == Point::ZERO || 0.0005 * delta.length_squared() >= best {
                    continue;
                }
                if let Some((cost, color)) = score(frames, xy, delta, p) {
                    if cost < best {
                        best = cost;
                        shift = delta;
                        target = color;
                    }
                }
            }
        }
    }
    // Limit history to the current same-surface envelope. Never average
    // a highlight flash or substitute the color of a vanished strand.
    let limit = 2.5 * p.sigma();
    let error = (target - p.color).abs().max_element() / limit;
    let trust = (1. - best / 0.075) * (1. - error * error).max(0.);
    if trust <= 0. {
        return p.color;
    }
    let correction = target.clamp(low, high) - p.color;
    let contrast = p.color - sum / count;
    let range = (high - low).max_element() / (0.03 + high.max_element());
    // A close geometric match can still straddle a changing silhouette
    // within the shutter. Limit history when the observed change at this
    // sensor pixel exceeds the local noise scale in either direction.
    let before = frames[0].pixels[i].color;
    let after = frames[2].pixels[i].color;
    let change = (before - p.color).abs().max((after - p.color).abs()).max_element();
    let tolerance = 0.006 + 0.045 * p.color.max_element() + p.sigma().min(0.02);
    let confidence = 1. / (1. + (change / tolerance).powi(4));
    let mut weight = 0.6 * trust * confidence;
    if correction.dot(contrast) < 0. {
        // Limit loss of contrast at steep transitions in the current exposure.
        weight /= 1. + (range / 0.32).powi(4);
    }
    p.color + weight * correction
}

pub(crate) fn run(input: &Path, output: &Path, count: usize) -> Result<()> {
    ensure!(count >= 3, "expected at least three splash exposures");
    let name = |i| {
        format!("splash-{i:03}.exr")
    };
    for i in 0..count {
        ensure!(input.join(name(i)).is_file(), "missing splash exposure {i}");
    }
    std::fs::create_dir(output)?;
    let mut frames = VecDeque::new();
    let mut signature = None;
    for i in 0..count {
        let (frame, space) = Frame::load(&input.join(name(i)))?;
        let current = (frame.width, frame.height, space);
        ensure!(*signature.get_or_insert(current) == current, "incompatible EXR sequence");
        if i == 0 || i + 1 == count {
            let values: Vec<_> = frame.pixels.iter().map(|p| {
                p.color
            }).collect();
            save(&output.join(name(i)), &frame, &values, space)?;
        }
        frames.push_back(frame);
        if frames.len() == 3 {
            let middle = &frames[1];
            let values: Vec<_> = (0..middle.pixels.len()).into_par_iter().map(|j| {
                resolve(&frames, j)
            }).collect();
            let changed = values.iter().zip(&middle.pixels).filter(|(c, p)| {
                **c != p.color
            }).count();
            println!("splash {} reconstructed {changed} pixels", i - 1);
            save(&output.join(name(i - 1)), middle, &values, space)?;
            frames.pop_front();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stripe(dx: isize) -> Frame {
        let mut pixels = vec![Pixel::default(); 15 * 9];
        for y in 1..8 {
            for x in 6..9 {
                let i = (y * 15 + x + dx) as usize;
                pixels[i] = Pixel {
                    object: 3,
                    depth: 5.,
                    normal: Vec3::Z,
                    color: Vec3::splat(0.3 + (x - 7) as f32 * 0.05),
                    ..Default::default()
                };
            }
        }
        Frame {
            width: 15,
            height: 9,
            pixels,
        }
    }

    #[test]
    fn corrects_a_moving_surface_and_leaves_the_background_alone() {
        let mut frames = VecDeque::from([stripe(-2), stripe(0), stripe(2)]);
        frames[1].pixels[67].color = Vec3::splat(0.32);
        let result = resolve(&frames, 67).x;
        assert!(result > 0.30 && result < 0.32);
        assert_eq!(resolve(&frames, 65), Vec3::ZERO);
        assert_eq!(resolve(&frames, 66), frames[1].pixels[66].color);
    }

    #[test]
    fn changing_coverage_limits_a_good_geometric_match() {
        let mut frames = VecDeque::from([stripe(-2), stripe(0), stripe(2)]);
        let center = Vec3::splat(0.32);
        frames[1].pixels[67].color = center;
        let exposed = resolve(&frames, 67);
        frames[0].pixels[67].color = center;
        frames[2].pixels[67].color = center;
        let steady = resolve(&frames, 67);
        assert!((center - exposed).length() < 0.01 * (center - steady).length());
    }

    #[test]
    fn rejects_breakup_occlusion_material_changes_and_flashes() {
        let mut frames = VecDeque::from([stripe(-2), stripe(0), stripe(2)]);
        let center = Vec3::splat(0.32);
        frames[1].pixels[67].color = center;
        for variant in 0..5 {
            frames[2] = stripe(2);
            for p in &mut frames[2].pixels {
                match variant {
                    0 => p.depth = 3.,
                    1 => p.normal = Vec3::X,
                    2 => p.material = 42,
                    3 => p.color = Vec3::splat(10.),
                    _ => p.object = 0,
                }
            }
            assert_eq!(resolve(&frames, 67), center);
        }
    }
}
