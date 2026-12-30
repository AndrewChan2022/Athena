//! Reproject filtered radiance with per-tap validation and neighbourhood clipping.
use super::{Estimate, Film, HistoryPixel, Motion, Pixel, plausible_history};
use glam::{Vec2, Vec3};
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Tap {
    history: HistoryPixel,
    depth: f32,
}

impl Tap {
    fn current(p: &Pixel, rgb: Vec3) -> Self {
        let mut history = HistoryPixel::new(p);
        history.estimate.rgb = rgb;
        history.reactive |= p.emission.max_element() > 0.;
        Self {
            history,
            depth: p.depth,
        }
    }

    fn compatible(&self, p: &Pixel, depth: f32) -> bool {
        let q = self.history;
        !q.reactive
            && q.object == p.object
            && q.material == p.material
            && q.shading == p.shading
            && q.normal.dot(p.normal) >= 0.94
            && (self.depth - depth).abs() < 0.012 * depth.max(0.01)
    }
}

/// One instance per continuous sequence. Reset after seeks or lighting cuts.
/// Use a fresh seed on each frame. Geometry and AOVs remain current-frame data.
#[derive(Default)]
pub struct PatchTemporal {
    motion: Motion,
    previous: Vec<Tap>,
}

impl PatchTemporal {
    pub fn reset(&mut self) {
        self.motion.reset();
        self.previous.clear();
    }

    fn gather(&self, p: &Pixel, xy: Vec2, size: [u32; 2]) -> Option<(Estimate, u32)> {
        // Motion validates depth at the nearest previous pixel. Validate
        // each neighbouring interpolation tap against that same surface.
        let [w, h] = size;
        let pos = xy + p.motion;
        let nearest = (pos + 0.5).floor().as_ivec2();
        if nearest.x < 0 || nearest.y < 0 || nearest.x >= w as i32 || nearest.y >= h as i32 {
            return None;
        }
        let center = self.previous[(nearest.y as u32 * w + nearest.x as u32) as usize];
        if !center.compatible(p, center.depth) {
            return None;
        }
        let base = pos.floor().as_ivec2();
        let f = pos - pos.floor();
        let mut rgb = Vec3::ZERO;
        let mut variance = 0.;
        let mut total = 0.;
        let mut count = 0.;
        for (v, wy) in [(base.y, 1. - f.y), (base.y + 1, f.y)] {
            for (u, wx) in [(base.x, 1. - f.x), (base.x + 1, f.x)] {
                if u < 0 || v < 0 || u >= w as i32 || v >= h as i32 {
                    continue;
                }
                let tap = self.previous[(v as u32 * w + u as u32) as usize];
                if !tap.compatible(p, center.depth) {
                    continue;
                }
                let weight = wx * wy;
                rgb += weight * tap.history.estimate.rgb;
                variance += weight * tap.history.estimate.variance;
                count += weight * tap.history.count as f32;
                total += weight;
            }
        }
        if total < 0.5 {
            return None;
        }
        let estimate = Estimate {
            rgb: rgb / total,
            variance: variance / total,
        };
        Some((estimate, (count / total).round() as u32))
    }

    fn resolve(&self, film: &Film, filtered: &[Vec3], i: usize) -> Tap {
        let p = &film.pixels[i];
        let mut tap = Tap::current(p, filtered[i]);
        if !p.motion_valid || tap.history.reactive || p.samples < 2 {
            return tap;
        }
        let [w, h] = film.size();
        let x = i as u32 % w;
        let y = i as u32 / w;
        let xy = Vec2::new(x as f32, y as f32);
        let Some((old, count)) = self.gather(p, xy, [w, h]) else {
            return tap;
        };
        if !plausible_history(old, tap.history.estimate) {
            return tap;
        }
        // Bound history locally even for a stationary receiver of moving
        // shadows. RGB bounds also catch changes at constant luminance.
        let mut low = filtered[i];
        let mut high = low;
        for v in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                let j = (v * w + u) as usize;
                let q = &film.pixels[j];
                if q.object == p.object && q.material == p.material && q.shading == p.shading
                    && !q.reactive && q.emission.max_element() == 0. && q.normal.dot(p.normal) > 0.94
                {
                    low = low.min(filtered[j]);
                    high = high.max(filtered[j]);
                }
            }
        }
        let padding = Vec3::splat(0.2 * p.variance.sqrt());
        let clipped = old.rgb.clamp(low - padding, high + padding);
        let limit = if p.motion.length_squared() > 0.25 {
            4
        } else {
            8
        };
        // A matching surface can carry a moving reflection. The raw path
        // variance overstates the noise left after spatial reconstruction.
        // Fall back to this frame where the two filtered colours disagree.
        let level = 0.04 + filtered[i].max_element();
        let tolerance = 0.08 * level + 0.25 * p.variance.sqrt().min(0.25);
        let disagreement = (old.rgb - filtered[i]).abs().max_element() / tolerance;
        if disagreement > 3. {
            return tap;
        }
        tap.history.count = (count + 1).min(limit);
        // Bilinear reprojection across a sharp highlight loses detail
        // even when its centre matches. Reduce reuse in those footprints.
        let contrast = (high - low).max_element() / level;
        let trust = 1. / (1. + disagreement * disagreement + 16. * contrast * contrast);
        let reuse = trust * (1. - 1. / tap.history.count as f32);
        tap.history.estimate.rgb = filtered[i].lerp(clipped, reuse);
        tap.history.estimate.variance =
            old.variance * reuse * reuse + p.variance * (1. - reuse).powi(2);
        tap
    }

    pub fn filter(&mut self, film: &mut Film) -> Vec<Vec3> {
        self.motion.update(film);
        let filtered = film.spatial_patch();
        let history: Vec<_> = (0..filtered.len())
            .into_par_iter()
            .map(|i| {
                self.resolve(film, &filtered, i)
            })
            .collect();
        self.previous = history;
        film.pixels.par_iter_mut().zip(&self.previous).map(|(p, tap)| {
            p.accepted = tap.history.count > 1;
            tap.history.estimate.rgb
        }).collect()
    }
}
