//! Offline variance-guided reconstruction in scene-linear light.
mod patch;
mod temporal_patch;
use super::{Film, Motion, Pixel};
use glam::{Vec2, Vec3};
use rayon::prelude::*;
pub use temporal_patch::PatchTemporal;

fn luminance(rgb: Vec3) -> f32 {
    rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[derive(Clone, Copy)]
struct Estimate {
    rgb: Vec3,
    variance: f32,
}

impl Estimate {
    fn raw(p: &Pixel) -> Self {
        Self {
            rgb: p.beauty,
            variance: p.variance,
        }
    }
}

// A separable B3-spline à-trous kernel. Propagate the variance of the
// weighted estimate, retaining the original guides at every scale.
fn spatial(film: &Film, values: Vec<Estimate>) -> Vec<Vec3> {
    atrous(film, values, None)
}

fn atrous(film: &Film, mut values: Vec<Estimate>, patches: Option<&patch::Patches<'_>>) -> Vec<Vec3> {
    let patch_guided = patches.is_some();
    // Patch estimates already average multiple spatial samples. Reduce the
    // variance floor to avoid smearing narrow highlights a second time.
    let floor = if patch_guided {
        0.003
    } else {
        0.06
    };
    let [w, h] = film.size().map(|n| n as i32);
    let mut next = values.clone();
    for step in [1, 2, 4] {
        for (dx, dy) in [(step, 0), (0, step)] {
            next.par_iter_mut().enumerate().for_each(|(i, out)| {
                let p = film.pixels[i];
                let center = values[i];
                *out = center;
                if p.emission.max_element() > 0.
                    || (patch_guided && (p.samples < 2 || (step > 2 && p.samples >= 64)))
                {
                    return;
                }
                let x = i as i32 % w;
                let y = i as i32 / w;
                // The final directional pass can remove residual scattering
                // noise. Reduce the wider wavelet footprint to retain folds.
                let mut total = if step == 2 && patches.is_some_and(|guide| {
                    guide.scattering(i)
                }) {
                    24.
                } else {
                    6.
                };
                let mut rgb = center.rgb * total;
                let mut variance = center.variance * total * total;
                for k in [-2_i32, -1, 1, 2] {
                    let u = x + k * dx;
                    let v = y + k * dy;
                    if u < 0 || u >= w || v < 0 || v >= h {
                        continue;
                    }
                    let j = (u + w * v) as usize;
                    let q = film.pixels[j];
                    if p.object != q.object || p.reactive != q.reactive || q.emission.max_element() > 0.
                    {
                        continue;
                    }
                    if patch_guided && (p.material != q.material || p.shading != q.shading) {
                        continue;
                    }
                    let other = values[j];
                    let mut weight = (3 - k.abs()).pow(2) as f32;
                    if p.object != 0 {
                        let align = p.normal.dot(q.normal).clamp(0., 1.);
                        let scale = p.depth.max(0.01) * 0.012 * (step as f32);
                        let delta = (p.depth - q.depth).abs() / scale;
                        weight *= align.powi(32) * (-delta - 8. * p.albedo.distance(q.albedo)).exp();
                    }
                    let noise =
                        (center.variance + other.variance + floor * (p.variance + q.variance)).sqrt();
                    let limit = 2.5 * noise + 0.001 + 0.015 * luminance(center.rgb);
                    let diff = (luminance(center.rgb) - luminance(other.rgb)).abs();
                    weight *= (-diff / limit).exp();
                    rgb += other.rgb * weight;
                    variance += weight * weight * other.variance;
                    total += weight;
                }
                out.rgb = rgb / total;
                out.variance = variance / (total * total);
            });
            std::mem::swap(&mut values, &mut next);
        }
    }
    values.into_iter().map(|v| v.rgb).collect()
}

impl Film {
    /// Film-only outlier suppression before the à-trous pass. Bound an
    /// isolated indirect spike by the brightest compatible neighbour.
    /// Keep direct, emissive, glass and volume signals intact.
    pub fn spatial_robust(&self) -> Vec<Vec3> {
        let [width, height] = self.size();
        let values = self
            .pixels
            .par_iter()
            .enumerate()
            .map(|(index, p)| {
                let mut value = Estimate::raw(p);
                let y = luminance(p.indirect);
                if p.reactive
                    || p.object == 0
                    || y < 0.01
                    || p.variance < 0.04 * y * y
                    || p.emission.max_element() > 0.
                    || p.transmission.max_element() > 0.
                {
                    return value;
                }
                let col = index as u32 % width;
                let row = index as u32 / width;
                let mut high = 0f32;
                let mut count = 0;
                for v in row.saturating_sub(1)..=(row + 1).min(height - 1) {
                    for u in col.saturating_sub(1)..=(col + 1).min(width - 1) {
                        let j = (v * width + u) as usize;
                        let q = &self.pixels[j];
                        if j != index
                            && p.object == q.object
                            && !q.reactive
                            && p.normal.dot(q.normal) > 0.94
                            && (p.depth - q.depth).abs() < 0.015 * p.depth
                        {
                            high = high.max(luminance(q.indirect));
                            count += 1;
                        }
                    }
                }
                let limit = high * 1.5 + 0.006;
                if count >= 5 && y > limit && (y - high).powi(2) <= 6.25 * p.variance {
                    let scale = limit / y;
                    value.rgb -= p.indirect * (1. - scale);
                    value.variance *= scale * scale;
                }
                value
            })
            .collect();
        spatial(self, values)
    }

    /// Antialias partially covered silhouettes after midpoint-guided filtering.
    /// Each pair exchanges equal amounts of scene-linear radiance. Pixels
    /// with fully static or fully covered neighbourhoods remain unchanged.
    pub fn spatial_shutter(&self) -> Vec<Vec3> {
        let mut rgb = self.spatial_robust();
        let width = self.size()[0] as usize;
        let partial = |p: &Pixel| {
            let f = p.stream_coverage;
            4. * f * (1. - f)
        };
        if width <= 1 {
            return rgb;
        }
        for stride in [1, width] {
            let input = rgb.clone();
            rgb.par_iter_mut().enumerate().for_each(|(i, value)| {
                let p = &self.pixels[i];
                if p.reactive || p.emission.max_element() > 0. {
                    return;
                }
                for j in [i.wrapping_sub(stride), i + stride] {
                    if j >= input.len() || (stride == 1 && i / width != j / width) {
                        continue;
                    }
                    let q = &self.pixels[j];
                    if q.reactive || q.emission.max_element() > 0. {
                        continue;
                    }
                    let exchange = 0.25 * partial(p).max(partial(q));
                    *value += exchange * (input[j] - input[i]);
                }
            });
        }
        rgb
    }

    pub fn spatial(&self) -> Vec<Vec3> {
        spatial(self, self.pixels.iter().map(Estimate::raw).collect())
    }
}

#[derive(Clone, Copy)]
struct HistoryPixel {
    estimate: Estimate,
    moments: Vec2,
    count: u32,
    object: u32,
    material: u32,
    shading: u32,
    normal: Vec3,
    reactive: bool,
}

impl HistoryPixel {
    fn new(p: &Pixel) -> Self {
        let y = luminance(p.beauty);
        Self {
            estimate: Estimate::raw(p),
            moments: Vec2::new(y, y * y),
            count: 1,
            object: p.object,
            material: p.material,
            shading: p.shading,
            normal: p.normal,
            reactive: p.reactive,
        }
    }
}

// A shutter edge can give a background pixel a bright, high-variance
// estimate even if its centre ray misses the moving foreground. Once the
// current frame is confidently dark, that old variance cannot justify reuse.
fn plausible_history(old: Estimate, current: Estimate) -> bool {
    let y = luminance(current.rgb);
    let difference = luminance(old.rgb) - y;
    let deviation = (old.variance + current.variance).sqrt();
    let tolerance = 0.04 * y + 0.005;
    difference.abs() <= 4. * deviation + tolerance
        && difference <= 4. * current.variance.sqrt() + y + tolerance
}

/// SVGF-style temporal moments followed by edge-aware wavelet reconstruction.
/// Use one instance per continuous shot. Reset at cuts or lighting changes.
#[derive(Default)]
pub struct Temporal {
    motion: Motion,
    previous: Vec<HistoryPixel>,
}

impl Temporal {
    pub fn reset(&mut self) {
        self.motion.reset();
        self.previous.clear();
    }

    pub fn filter(&mut self, film: &mut Film) -> Vec<Vec3> {
        self.motion.update(film);
        let [w, h] = film.size();
        let history: Vec<_> = film
            .pixels
            .par_iter_mut()
            .enumerate()
            .map(|(i, p)| {
                let mut state = HistoryPixel::new(p);
                if !p.motion_valid || p.reactive {
                    return state;
                }
                let xy = Vec2::new((i % w as usize) as f32, (i / w as usize) as f32) + 0.5;
                let uv = xy + p.motion;
                if uv.min_element() < 0. || uv.x >= w as f32 || uv.y >= h as f32 {
                    return state;
                }
                let q = self.previous[uv.y as usize * w as usize + uv.x as usize];
                if q.object != p.object
                    || q.material != p.material
                    || q.shading != p.shading
                    || q.reactive
                    || q.normal.dot(p.normal) < 0.92
                {
                    return state;
                }
                if !plausible_history(q.estimate, state.estimate) {
                    return state;
                }
                p.accepted = true;
                state.count = (q.count + 1).min(12);
                let a = 1. / state.count as f32;
                state.moments = q.moments.lerp(state.moments, a);
                state.estimate.rgb = q.estimate.rgb.lerp(p.beauty, a);
                let variance = (state.moments.y - state.moments.x.powi(2)).max(0.);
                state.estimate.variance =
                    (q.estimate.variance * (1. - a).powi(2) + p.variance * a * a).max(variance * a);
                state
            })
            .collect();
        let values = history.iter().map(|s| s.estimate).collect();
        self.previous = history;
        spatial(film, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_film() -> Film {
        use super::super::capture::Geometry;
        let geometry = Geometry {
            camera: crate::Camera {
                target: glam::DVec3::ZERO,
                radius: 1.,
                azimuth: 0.,
                elevation: 0.,
                zoom: 1.,
                perspective: false,
            },
            size: [5, 5],
            scene: 0,
            objects: Default::default(),
            labels: Default::default(),
            streams: Default::default(),
            prior: Default::default(),
        };
        let background = Pixel {
            beauty: Vec3::splat(0.1),
            direct: Vec3::splat(0.09),
            indirect: Vec3::splat(0.01),
            depth: 1.,
            normal: Vec3::Z,
            object: 1,
            ..Default::default()
        };
        Film {
            geometry,
            pixels: vec![background; 25],
        }
    }

    #[test]
    fn interference_preserves_equal_luminance_edges() {
        let mut film = test_film();
        let red = Vec3::X;
        let green = Vec3::Y * (0.2126 / 0.7152);
        for (i, p) in film.pixels.iter_mut().enumerate() {
            p.reactive = true;
            p.variance = 0.0001;
            p.samples = 128;
            p.beauty = if i % 5 <= 2 {
                red
            } else {
                green
            };
        }
        film.pixels[12].beauty *= 0.98;
        for rgb in [film.spatial_interference(), film.spatial_interior()] {
            assert!(rgb[12].x > 0.985 && rgb[12].y < 0.002);
            assert!(rgb[13].x < 0.002);
        }
        assert_eq!(film.pixels[12].beauty.x, 0.98);
    }

    #[test]
    fn interior_smooths_along_the_rim_without_crossing_objects() {
        let mut film = test_film();
        for (i, p) in film.pixels.iter_mut().enumerate() {
            p.reactive = i % 5 >= 2;
            p.object = if p.reactive {
                2
            } else {
                1
            };
            p.normal = Vec3::Y;
            p.variance = 0.0025;
            p.samples = 128;
            p.beauty = if p.reactive {
                Vec3::X * 0.2
            } else {
                Vec3::Z * 0.2
            };
        }
        film.pixels[12].beauty.x = 0.24;
        film.pixels[11].beauty.z = 0.24;
        let image = film.spatial_interior();
        assert!(image[12].x < 0.235 && image[12].z < 0.0001);
        assert!(image[11].z < 0.235 && image[11].x < 0.0001);
    }

    #[test]
    fn patch_recovers_missed_scattering_against_a_diffuse_wall() {
        let mut film = test_film();
        for p in &mut film.pixels {
            p.object = 1;
            p.reactive = true;
            p.samples = 512;
            p.roughness = 0.8;
            p.volume = Vec3::new(0.022, 0.032, 0.049);
            p.beauty = p.volume + Vec3::new(0.001, 0.002, 0.006);
            p.variance = 0.00007;
        }
        let p = &mut film.pixels[12];
        p.volume *= 0.29;
        p.beauty = p.volume + Vec3::new(0.001, 0.002, 0.006);
        p.variance = 0.000017;
        let image = film.spatial_patch();
        assert!((image[12].y - 0.034).abs() < 0.003);
    }

    #[test]
    fn patch_filters_scattering_without_blurring_the_environment_or_wick() {
        let mut film = test_film();
        for (i, p) in film.pixels.iter_mut().enumerate() {
            p.object = 0;
            p.reactive = false;
            p.samples = 128;
            p.emission = Vec3::splat(0.01);
            p.volume = Vec3::splat(0.03);
            if i == 12 {
                p.emission = Vec3::X;
                p.volume = Vec3::splat(0.012);
            }
            if i == 13 {
                p.object = 1;
                p.volume = Vec3::ZERO;
            }
            p.beauty = p.emission + p.volume;
            p.variance = 0.0001;
        }
        let image = film.spatial_patch();
        assert!(image[12].y > 0.025 && image[12].y <= 0.03);
        assert!((image[12].x - image[12].y - 1.).abs() < 1e-6);
        assert_eq!(image[13], film.pixels[13].beauty);
        assert_eq!(film.pixels[12].volume.y, 0.012);
    }

    #[test]
    fn patch_rejects_isolated_dark_and_bright_caustic_residuals() {
        let mut film = test_film();
        for p in &mut film.pixels {
            p.samples = 256;
            p.roughness = 0.5;
            p.variance = 0.00001;
        }
        for value in [0., 0.7] {
            film.pixels[12].beauty = Vec3::splat(value);
            let filtered = film.spatial_patch();
            assert!((filtered[12].x - 0.1).abs() < 0.005);
            assert_eq!(film.pixels[12].beauty.x, value);
        }
        for row in 0..5 {
            film.pixels[5 * row + 2].beauty = Vec3::splat(0.7);
        }
        assert!(film.spatial_patch()[12].x > 0.6);
    }

    #[test]
    fn patch_denoises_flat_areas_and_respects_guides_and_image_edges() {
        let mut film = test_film();
        for (i, p) in film.pixels.iter_mut().enumerate() {
            p.variance = 0.04;
            p.samples = 16;
            if i % 5 > 2 {
                p.beauty = Vec3::splat(0.5);
                p.material = 2;
            }
        }
        film.pixels[0].beauty = Vec3::splat(0.25);
        film.pixels[7].emission = Vec3::ONE;
        film.pixels[7].beauty = Vec3::ONE;
        film.pixels[12].reactive = true;
        film.pixels[12].beauty = Vec3::splat(0.4);
        let before = film.beauty();
        let after = film.spatial_patch();
        assert_eq!(film.beauty(), before);
        assert!(after[0].x < 0.16);
        assert_eq!(after[7], before[7]);
        assert_eq!(after[12], before[12]);
        for (i, value) in after.iter().enumerate() {
            if i % 5 > 2 {
                assert!(value.distance(before[i]) < 1e-6);
            }
        }
        for size in [[1, 5], [5, 1], [1, 1]] {
            film.geometry.size = size;
            film.pixels.truncate((size[0] * size[1]) as usize);
            assert!(film.spatial_patch().iter().all(|v| { v.is_finite() }));
        }
    }

    #[test]
    fn robust_filter_rejects_isolated_indirect_light_and_protects_glass() {
        let mut film = test_film();
        film.pixels[12].beauty += Vec3::ONE;
        film.pixels[12].indirect += Vec3::ONE;
        film.pixels[12].variance = 1.;
        assert!(film.spatial_robust()[12].max_element() < 0.12);
        assert_eq!(film.pixels[12].beauty, Vec3::splat(1.1));
        film.pixels[12].reactive = true;
        assert!((film.spatial_robust()[12].x - 1.1).abs() < 1e-5);
        film.pixels[12].reactive = false;
        film.pixels[12].indirect = Vec3::splat(0.01);
        film.pixels[12].direct += Vec3::ONE;
        assert_eq!(film.spatial_robust(), film.spatial());
        let baseline = film.spatial_robust();
        assert_eq!(film.spatial_shutter(), baseline);
        film.pixels[12].stream_coverage = 0.5;
        let resolved = film.spatial_shutter();
        assert!(resolved[12].x < baseline[12].x);
        assert_eq!(resolved[0], baseline[0]);
        let original: Vec3 = baseline.iter().sum();
        let filtered: Vec3 = resolved.iter().sum();
        assert!(filtered.distance(original) < 1e-5);
        film.pixels[12].reactive = true;
        assert_eq!(film.spatial_shutter(), film.spatial_robust());
    }

    #[test]
    fn high_variance_highlight_cannot_trail_across_a_dark_background() {
        let edge = Estimate {
            rgb: Vec3::splat(0.2),
            variance: 0.05,
        };
        let background = Estimate {
            rgb: Vec3::splat(0.004),
            variance: 0.000001,
        };
        assert!(!plausible_history(edge, background));
        assert!(plausible_history(background, background));
        assert!(plausible_history(edge, edge));
    }
}
