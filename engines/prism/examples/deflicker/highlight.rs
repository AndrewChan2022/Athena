//! Track reflected radiance relative to the film, after the geometric warp.
use super::{Frame, Pixel, Point, Vec3};

const CROSS: [Point; 5] = [Point::ZERO, Point::X, Point::NEG_X, Point::Y, Point::NEG_Y];

// Bound the influence of hot window pixels on the displacement fit.
// Only the fit sees this curve. Reconstruction stays in scene-linear RGB.
fn guide(rgb: Vec3) -> Vec3 {
    let c = rgb.max(Vec3::ZERO);
    c / (c + 0.25)
}

pub(super) struct Patch {
    colors: [Vec3; 5],
    dx: Vec3,
    dy: Vec3,
}

impl Patch {
    pub(super) fn new(frame: &Frame, xy: Point, p: Pixel) -> Option<Self> {
        let mut colors = [Vec3::ZERO; 5];
        let mut peak = 0.0_f32;
        for (slot, offset) in colors.iter_mut().zip(CROSS) {
            let tap = frame.nearest(xy + offset)?;
            if !tap.compatible(p) {
                return None;
            }
            *slot = guide(tap.color);
            peak = peak.max(tap.color.max_element());
        }
        let dx = (colors[1] - colors[2]) * 0.5;
        let dy = (colors[3] - colors[4]) * 0.5;
        if peak < 0.22 || dx.length_squared() + dy.length_squared() < 0.004 {
            return None;
        }
        Some(Self {
            colors,
            dx,
            dy,
        })
    }

    fn residual(&self, other: &Frame, uv: Point, q: Pixel) -> Option<(Vec3, f32)> {
        let mut mean = Vec3::ZERO;
        let mut cost = 0.;
        for (reference, offset) in self.colors.iter().zip(CROSS) {
            let tap = other.sample(uv + offset, q)?;
            let error = *reference - guide(tap.color);
            mean += error;
            cost += error.length_squared();
        }
        Some((mean / 5., cost))
    }

    // One regularized optical flow step along the local RGB gradients.
    // At a straight edge the damping leaves tangential motion unchanged.
    pub(super) fn align(
        &self,
        other: &Frame,
        uv: Point,
        q: Pixel,
        forward: bool,
    ) -> Option<(Pixel, Point)> {
        let (error, cost) = self.residual(other, uv, q)?;
        let xx = self.dx.length_squared() + 0.002;
        let yy = self.dy.length_squared() + 0.002;
        let xy = self.dx.dot(self.dy);
        let x = self.dx.dot(error);
        let y = self.dy.dot(error);
        let delta = Point::new(yy * x - xy * y, xx * y - xy * x) / (xx * yy - xy * xy);
        if delta.length_squared() > 1. || delta.length_squared() < 0.0025 {
            return None;
        }
        let target = uv + delta;
        let tap = other.sample(target, q)?;
        if forward && (!tap.valid || (tap.motion - q.motion).length() > 0.45) {
            return None;
        }
        let (_, improved) = self.residual(other, target, tap)?;
        if improved >= 0.90 * cost || improved > 0.15 {
            return None;
        }
        Some((tap, target))
    }
}

// Exchange a small amount of energy across partially covered highlight
// edges. Pair weights are symmetric and sum to at most 0.60 per pixel.
// The limiter protects a hot glint against bleeding into dark surroundings.
pub(super) fn antialias(frame: &Frame, rgb: &[Vec3], i: usize) -> Vec3 {
    let p = frame.pixels[i];
    let center = rgb[i];
    if !p.film || p.object == 0 {
        return center;
    }
    let w = frame.width;
    let mut sum = center;
    let x = i % w;
    let y = i / w;
    for row in y.saturating_sub(1)..=(y + 1).min(frame.height - 1) {
        for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
            let j = row * w + col;
            let q = frame.pixels[j];
            if i == j || !q.compatible(p) || !p.compatible(q) {
                continue;
            }
            let neighbor = rgb[j];
            let peak = center.max(neighbor).max_element();
            let strength = ((peak - 0.14) / 0.22).clamp(0., 1.);
            if strength == 0. {
                continue;
            }
            let delta = neighbor - center;
            let distance =
                delta.abs().max_element() / (0.08 + center.min(neighbor).max_element().max(0.));
            let kernel = if col == x || row == y {
                0.10
            } else {
                0.05
            };
            sum += delta * (kernel * strength / (1. + (distance / 1.8).powi(2)));
        }
    }
    sum
}
