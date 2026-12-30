//! Scene-linear non-local means with a noise-corrected patch distance.
use super::{Estimate, Film, Pixel, atrous, luminance};
use glam::Vec3;
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct Signal {
    rgb: Vec3,
    variance: f32,
    scattering: bool,
}

impl Signal {
    fn new(film: &Film, index: usize) -> Self {
        let p = &film.pixels[index];
        // A dark pixel can miss all light paths at low counts. Estimate
        // a local variance floor without letting one firefly set the scale.
        let [width, height] = film.size();
        let x = index as u32 % width;
        let y = index as u32 / width;
        let mut sum = 0.;
        let mut highest = 0_f32;
        let mut count = 0;
        let mut scattering = 0;
        for v in y.saturating_sub(1)..=(y + 1).min(height - 1) {
            for u in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                let j = (v * width + u) as usize;
                let q = &film.pixels[j];
                if j != index && affinity(p, q) > 0.5 {
                    sum += q.variance;
                    highest = highest.max(q.variance);
                    if luminance(q.volume) > 0.5 * luminance(q.beauty) {
                        scattering += 1;
                    }
                    count += 1;
                }
            }
        }
        // Volume intersections also mark a guide reactive for temporal
        // reuse. That flag alone cannot distinguish smoke from glass.
        let scattering = count >= 3 && 2 * scattering > count && p.roughness >= 0.28;
        let mut variance = p.variance;
        if count >= 3 {
            // A missed free flight makes both the estimated radiance and
            // its sample variance too small. Use the local trimmed mean
            // only where most compatible neighbours see scattering.
            let scale = if scattering {
                1.
            } else {
                0.1
            };
            variance = variance.max(scale * (sum - highest) / (count - 1) as f32);
        }
        // Express colour differences on approximately the same scale as
        // luminance variance. Retain a chromatic term for equal-luma edges.
        let luma = p.beauty.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        Self {
            rgb: p.beauty.lerp(Vec3::splat(luma), 0.5),
            variance: variance + (0.001 + 0.01 * luma).powi(2),
            scattering,
        }
    }

    fn distance(self, other: Self) -> f32 {
        let expected = self.variance + other.variance;
        let difference = self.rgb.distance_squared(other.rgb) / 3.;
        // Cap the subtraction for unequal noise. A single very uncertain
        // sample should not automatically match every nearby patch.
        let correction = expected.min(3. * self.variance.min(other.variance));
        (difference - correction) / expected
    }
}

fn affinity(p: &Pixel, q: &Pixel) -> f32 {
    if p.object != q.object
        || p.material != q.material
        || p.shading != q.shading
        || p.reactive != q.reactive
        || q.emission.max_element() > 0.
    {
        return 0.;
    }
    if p.object == 0 {
        return 1.;
    }
    let depth = (p.depth - q.depth).abs() / (0.035 * p.depth.max(0.01));
    let align = p.normal.dot(q.normal).clamp(0., 1.);
    align.powi(32) * (-depth - 12. * p.albedo.distance(q.albedo)).exp()
}

pub(super) struct Patches<'a> {
    pixels: &'a [Pixel],
    signals: Vec<Signal>,
    width: i32,
    height: i32,
}

impl Patches<'_> {
    // Intersect the two 3x3 footprints at image boundaries. Never wrap rows.
    fn weight(&self, x: i32, y: i32, u: i32, v: i32) -> f32 {
        let left = (-1).max(-x.min(u));
        let right = 1.min(self.width - 1 - x.max(u));
        let top = (-1).max(-y.min(v));
        let bottom = 1.min(self.height - 1 - y.max(v));
        let mut sum = 0.;
        let mut count = 0.;
        for dy in top..=bottom {
            for dx in left..=right {
                let i = ((y + dy) * self.width + x + dx) as usize;
                let j = ((v + dy) * self.width + u + dx) as usize;
                let distance = self.signals[i].distance(self.signals[j]);
                sum += distance.min(32.);
                count += 1.;
                if dx == 0 && dy == 0 {
                    sum += 3. * distance;
                    count += 3.;
                }
            }
        }
        (-1.5 * (sum / count).max(0.)).exp()
    }

    // Limit restored detail to values supported by at least two compatible
    // neighbours. The bound is symmetric so both dark misses and bright
    // fireflies are handled. Work from the immutable filtered image.
    fn supported_detail(&self, i: usize, base: &[Vec3], candidate: Vec3) -> Vec3 {
        let p = &self.pixels[i];
        let x = i as i32 % self.width;
        let y = i as i32 / self.width;
        if (p.reactive && !self.signals[i].scattering) || p.roughness < 0.28 {
            return candidate;
        }
        let mut taps = [(0_f32, 0_usize); 8];
        let mut count = 0;
        for v in (y - 1).max(0)..=(y + 1).min(self.height - 1) {
            for u in (x - 1).max(0)..=(x + 1).min(self.width - 1) {
                let j = (v * self.width + u) as usize;
                if i != j && affinity(p, &self.pixels[j]) > 0.45 {
                    taps[count] = (luminance(base[j]), j);
                    count += 1;
                }
            }
        }
        if count < 5 {
            return candidate;
        }
        let neighbours = &mut taps[..count];
        neighbours.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let lo = neighbours[1];
        let hi = neighbours[count - 2];
        let center = neighbours[count / 2].0;
        if hi.0 - lo.0 > 0.6 * center + 0.003 {
            return candidate;
        }
        let margin = 0.04 * self.signals[i].variance.sqrt();
        let value = luminance(candidate);
        let anchor = if value < lo.0 - margin {
            lo
        } else if value > hi.0 + margin {
            hi
        } else {
            return candidate;
        };
        let amount = margin / (value - anchor.0).abs().max(1e-8);
        base[anchor.1].lerp(candidate, amount)
    }

    pub(super) fn scattering(&self, i: usize) -> bool {
        let p = &self.pixels[i];
        self.signals[i].scattering
            && p.reactive
            && p.object != 0
            && p.samples > 16
            && p.emission.max_element() <= 0.
            && p.variance > 0.
    }

    // Average opposite taps in the reconstructed image. A pair cancels
    // first-order slope exactly. Prefer the tangent to a smoke ridge and
    // reject curvature above the sampling uncertainty, even at its crest.
    fn smooth_scattering(&self, i: usize, image: &[Vec3]) -> Vec3 {
        let p = &self.pixels[i];
        let center = image[i];
        if !self.scattering(i) {
            return center;
        }
        let x = i as i32 % self.width;
        let y = i as i32 / self.width;
        let mut sum = center;
        let mut total = 1.;
        for (dx, dy) in [(1_i32, 0_i32), (0, 1), (1, 1), (-1, 1)] {
            if x < dx.abs() || x + dx.abs() >= self.width || y < dy || y + dy >= self.height {
                continue;
            }
            let offset = (dy * self.width + dx) as usize;
            let a = i - offset;
            let b = i + offset;
            let left = &self.pixels[a];
            let right = &self.pixels[b];
            if left.samples <= 16
                || right.samples <= 16
                || affinity(p, left) < 0.5
                || affinity(p, right) < 0.5
            {
                continue;
            }
            let slope = (image[a] - image[b]) * 0.5;
            let mean = (image[a] + image[b]) * 0.5;
            let curvature = mean - center;
            let variance = 0.5 * p.variance + 0.25 * (left.variance + right.variance);
            let distance = (dx * dx + dy * dy) as f32;
            // Compare RGB mean square to the local variance. A change
            // in slope costs less than a deviation from the pair mean.
            let difference = 0.045 * slope.length_squared() + 0.22 * curvature.length_squared();
            let weight = (-0.55 * distance - difference / (3. * variance)).exp();
            sum += 2. * weight * mean;
            total += 2. * weight;
        }
        sum / total
    }

    // A camera miss can contain a noisy scattering integral on top of a
    // perfectly sharp visible environment. Filter only the volume AOV.
    fn background_volume(&self, index: usize) -> Vec3 {
        let p = &self.pixels[index];
        let x = index as i32 % self.width;
        let y = index as i32 / self.width;
        let mut sum = Vec3::ZERO;
        let mut total = 0.;
        for v in (y - 2).max(0)..=(y + 2).min(self.height - 1) {
            for u in (x - 2).max(0)..=(x + 2).min(self.width - 1) {
                let j = (v * self.width + u) as usize;
                let q = &self.pixels[j];
                if q.object != 0 || q.reactive || q.samples < 2 {
                    continue;
                }
                let delta = q.volume - p.volume;
                let noise = self.signals[index].variance + self.signals[j].variance;
                let distance = ((x - u).pow(2) + (y - v).pow(2)) as f32;
                let weight = (-0.28 * distance - delta.length_squared() / (18. * noise)).exp();
                sum += delta * weight;
                total += weight;
            }
        }
        (p.beauty + sum / total.max(1.)).max(Vec3::ZERO)
    }

    fn resolve(&self, index: usize) -> Estimate {
        let p = &self.pixels[index];
        if p.emission.max_element() > 0. || p.samples < 2 {
            return Estimate::raw(p);
        }
        let x = index as i32 % self.width;
        let y = index as i32 / self.width;
        let mut rgb = p.beauty;
        let mut total = 1.;
        let mut variance = self.signals[index].variance;
        // The following wavelet pass already covers distant neighbours.
        // Use a compact disk for the expensive patch comparisons.
        for v in (y - 2).max(0)..=(y + 2).min(self.height - 1) {
            let radius = if (y - v).abs() == 2 {
                1
            } else {
                2
            };
            for u in (x - radius).max(0)..=(x + radius).min(self.width - 1) {
                let j = (v * self.width + u) as usize;
                if j == index {
                    continue;
                }
                // The centre contributes four of twelve taps. Reject
                // incompatible pairs before visiting the rest of the patch.
                if self.signals[index].distance(self.signals[j]) > 24. {
                    continue;
                }
                let q = &self.pixels[j];
                let guide = affinity(p, q);
                if guide < 0.001 {
                    continue;
                }
                let weight = guide * self.weight(x, y, u, v);
                rgb += weight * q.beauty;
                total += weight;
                variance += weight * weight * self.signals[j].variance;
            }
        }
        Estimate {
            rgb: rgb / total,
            variance: variance / (total * total),
        }
    }
}

impl Film {
    /// Offline disk search with 3x3 patches. Uses the per-pixel variance as
    /// a bandwidth heuristic. Leaves raw film and auxiliary channels intact.
    pub fn spatial_patch(&self) -> Vec<Vec3> {
        let [width, height] = self.size();
        let patches = Patches {
            pixels: &self.pixels,
            signals: (0..self.pixels.len())
                .into_par_iter()
                .map(|index| Signal::new(self, index))
                .collect(),
            width: width as i32,
            height: height as i32,
        };
        let estimates =
            (0..self.pixels.len()).into_par_iter().map(|index| patches.resolve(index)).collect();
        let mut result = atrous(self, estimates, Some(&patches));
        if self.pixels.iter().all(|p| p.samples <= 16) {
            return result;
        }
        let mut base = result.clone();
        let has_volume = self.pixels.iter().any(|p| {
            p.object == 0 && p.volume.max_element() > 0.
        });
        result.par_iter_mut().enumerate().for_each(|(i, rgb)| {
            let p = &self.pixels[i];
            if p.samples <= 16 {
                return;
            }
            if p.emission.max_element() > 0. {
                if has_volume && p.object == 0 && !p.reactive {
                    *rgb = patches.background_volume(i);
                }
                return;
            }
            // Return coherent high-contrast residuals to the image as the
            // estimate settles. Retain the local noise floor on dark misses.
            let delta = luminance(p.beauty - *rgb);
            let confidence = 1. - 16. / p.samples as f32;
            let power = delta * delta;
            let noise = patches.signals[i].variance;
            let stride = width as usize;
            let mut contrast = 0_f32;
            for j in [i.wrapping_sub(1), i + 1, i.wrapping_sub(stride), i + stride] {
                if j >= base.len() || (i % stride).abs_diff(j % stride) > 1 {
                    continue;
                }
                let change = luminance(base[i] - base[j]);
                contrast = contrast.max(change * change);
            }
            // Restore detail at supported edges, leaving isolated residuals
            // in smooth regions and low-signal shadows suppressed.
            let support = contrast / (contrast + 4. * noise);
            let detail = confidence * support * power / (power + 2. * noise);
            *rgb = patches.supported_detail(i, &base, rgb.lerp(p.beauty, detail));
        });
        if patches.signals.iter().any(|signal| {
            signal.scattering
        }) {
            base.par_iter_mut().enumerate().for_each(|(i, rgb)| {
                *rgb = patches.smooth_scattering(i, &result);
            });
            return base;
        }
        result
    }
}

impl Film {
    /// Variance-guided radiance reconstruction for thin films. Guide
    /// across the footprint of the lens, then integrate along the silhouette.
    pub fn spatial_interior(&self) -> Vec<Vec3> {
        let image = self.spatial_interference();
        let [width, height] = self.size().map(|n| {
            n as usize
        });
        let axis = self.geometry.camera.axis().as_vec3();
        let right = Vec3::Z.cross(axis).normalize_or_zero();
        let down = right.cross(axis);
        let mut guide = image.clone();
        guide.par_iter_mut().enumerate().for_each(|(i, color)| {
            let p = &self.pixels[i];
            if p.samples < 2 || !p.reactive {
                return;
            }
            let x = i % width;
            let y = i / width;
            let mut sum = Vec3::ZERO;
            let mut total = 0.;
            for v in y.saturating_sub(2)..=(y + 2).min(height - 1) {
                for u in x.saturating_sub(2)..=(x + 2).min(width - 1) {
                    let j = v * width + u;
                    let radius = u.abs_diff(x).pow(2) + v.abs_diff(y).pow(2);
                    let weight = affinity(p, &self.pixels[j]) * (-0.34 * radius as f32).exp();
                    sum += image[j] * weight;
                    total += weight;
                }
            }
            if total > 0. {
                *color = sum / total;
            }
        });

        let mut result = image.clone();
        result.par_iter_mut().enumerate().for_each(|(i, out)| {
            let p = &self.pixels[i];
            if p.samples < 2 || p.emission.max_element() > 0. {
                return;
            }
            let x = i % width;
            let y = i / width;
            // Pinhole IDs can miss a partial film pixel. Borrow the nearby
            // film normal for orientation only. Never borrow its radiance.
            let mut normal = p.normal;
            if !p.reactive {
                let mut nearest = 17;
                for v in y.saturating_sub(4)..=(y + 4).min(height - 1) {
                    for u in x.saturating_sub(4)..=(x + 4).min(width - 1) {
                        let q = &self.pixels[v * width + u];
                        let d = u.abs_diff(x).pow(2) + v.abs_diff(y).pow(2);
                        if d < nearest && q.reactive {
                            nearest = d;
                            normal = q.normal;
                        }
                    }
                }
                if nearest == 17 {
                    return;
                }
            }
            let projected = glam::Vec2::new(normal.dot(right), normal.dot(down));
            let radial = projected.normalize_or_zero();
            let rim = ((projected.length() - 0.79) * 6.).clamp(0., 1.);
            let level = luminance(guide[i]).max(0.);
            // At grazing angles, a few paths see the sun through another
            // film. Both bright paths and dark misses need tangent support.
            let deviation = p.variance.sqrt().min((0.52 + 0.52 * rim) * level + 0.008);
            let range = 0.002 + (0.048 + 0.115 * rim) * level + (0.92 + 0.65 * rim) * deviation;
            let mut sum = Vec3::ZERO;
            let mut total = 0.;
            for v in y.saturating_sub(5)..=(y + 5).min(height - 1) {
                for u in x.saturating_sub(5)..=(x + 5).min(width - 1) {
                    let j = v * width + u;
                    let q = &self.pixels[j];
                    let geometry = affinity(p, q);
                    if geometry <= 0. {
                        continue;
                    }
                    let offset = glam::Vec2::new(u as f32 - x as f32, v as f32 - y as f32);
                    let across = offset.dot(radial);
                    let spatial = 0.055 * offset.length_squared() + 0.59 * rim * across * across;
                    let noise = q.variance.sqrt().min(deviation + (0.07 + 0.38 * rim) * level);
                    let color = (guide[j] - guide[i]).abs().max_element() / (range + 0.35 * noise);
                    let detail = (image[j] - image[i]).abs().max_element();
                    let edge = (detail / (2.5 * range + 2. * noise)).powi(2);
                    let distance = color * color + edge;
                    let weight = geometry.sqrt() * (-spatial).exp() / (1. + distance + 0.25 * distance * distance);
                    sum += image[j] * weight;
                    total += weight;
                }
            }
            if total > 1. {
                *out = sum / total;
            }
        });
        result
    }

    /// Preserve chromatic fringes and fine HDR highlights. Use the normal
    /// patch reconstruction on diffuse receivers, where indirect spikes dominate.
    pub fn spatial_interference(&self) -> Vec<Vec3> {
        let mut result = self.spatial_patch();
        let [width, height] = self.size().map(|v| {
            v as usize
        });
        result.par_iter_mut().enumerate().for_each(|(i, out)| {
            let p = &self.pixels[i];
            if !p.reactive || p.samples < 2 || p.emission.max_element() > 0. {
                return;
            }
            let x = i % width;
            let y = i / width;
            let mut sum = p.beauty;
            let mut weight = 1.;
            let mut support = 0.;
            let mut upper = Vec3::ZERO;
            let mut lower = Vec3::splat(f32::INFINITY);
            for v in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for u in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let j = v * width + u;
                    if i == j {
                        continue;
                    }
                    let q = &self.pixels[j];
                    let guide = affinity(p, q);
                    if guide <= 0. {
                        continue;
                    }
                    // Compare channels before mixing. A luminance-only
                    // distance can erase a red/green interference boundary.
                    let delta = (q.beauty - p.beauty).abs().max_element();
                    let noise = (p.variance + q.variance).min(5. * p.variance.min(q.variance)) + 0.000001;
                    let w = guide.sqrt() * (-0.22 * delta * delta / noise).exp();
                    support += w;
                    upper = upper.max(q.beauty);
                    lower = lower.min(q.beauty);
                    sum += q.beauty * w;
                    weight += w;
                }
            }
            // Restore supported colour detail from the short filter. A
            // noisy, isolated path should stay with the patch estimate.
            let detail = sum / weight;
            let level = luminance(detail);
            let variance = p.variance / (0.003 + level).powi(2);
            // Low-noise colour edges need no broad luminance filter.
            let confidence = (support / 2.).min(1.) / (1. + 10. * (variance - 0.004).max(0.));
            if support > 0. {
                let margin = Vec3::splat(0.25 * p.variance.sqrt());
                *out = out.lerp(detail.clamp(lower - margin, upper + margin), confidence);
            }
        });
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scattering_pixel() -> Pixel {
        Pixel {
            object: 1,
            depth: 1.,
            normal: Vec3::Z,
            reactive: true,
            roughness: 0.8,
            samples: 256,
            variance: 0.000025,
            ..Default::default()
        }
    }

    fn filter(pixels: &[Pixel], image: &[Vec3], index: usize) -> Vec3 {
        let signals = pixels
            .iter()
            .map(|p| Signal {
                rgb: p.beauty,
                variance: p.variance,
                scattering: true,
            })
            .collect();
        let patches = Patches {
            pixels,
            signals,
            width: 5,
            height: 5,
        };
        patches.smooth_scattering(index, image)
    }

    #[test]
    fn scattering_removes_grain_along_a_narrow_ridge_and_keeps_the_valley() {
        let pixels = [scattering_pixel(); 25];
        let mut image = [Vec3::splat(0.01); 25];
        for row in image.chunks_exact_mut(5) {
            row[1] = Vec3::splat(0.08);
            row[3] = Vec3::splat(0.08);
        }
        image[11] += Vec3::splat(0.005);
        let crest = filter(&pixels, &image, 11);
        assert!((crest.x - 0.08).abs() < 0.003);
        assert!((filter(&pixels, &image, 12).x - 0.01).abs() < 1e-6);
        assert!((filter(&pixels, &image, 13).x - 0.08).abs() < 1e-6);
    }

    #[test]
    fn scattering_preserves_ramps_at_borders_and_requires_compatible_pairs() {
        let mut pixels = [scattering_pixel(); 25];
        let mut image = [Vec3::ZERO; 25];
        for (i, color) in image.iter_mut().enumerate() {
            *color = Vec3::splat(0.01 + i as f32 * 0.0005);
        }
        for (i, color) in image.iter().enumerate() {
            assert!(filter(&pixels, &image, i).distance(*color) < 1e-6);
        }
        pixels[6].emission = Vec3::X;
        pixels[7].object = 2;
        pixels[8].reactive = false;
        pixels[11].samples = 1;
        image[12] += Vec3::splat(0.004);
        assert_eq!(filter(&pixels, &image, 12), image[12]);
        assert_eq!(filter(&pixels, &image, 6), image[6]);
        pixels[13].variance = 0.;
        assert_eq!(filter(&pixels, &image, 13), image[13]);
    }
}
