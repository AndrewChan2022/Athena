//! Scene-linear luminance shaping shared by live film delivery and EXR development.
use anyhow::Result;
use glam::Vec3;
use athena_prism::raytracing::path::Grade;

pub struct Look {
    pub grade: Grade,
    pub glow: bool,
    pub curve: Option<Curve>,
}

#[derive(Clone, Copy)]
pub struct Curve {
    pub knee: f32,
    pub strength: f32,
    pub tail: f32,
    pub shadow_gain: f32,
}

impl Curve {
    pub fn map(self, color: Vec3) -> Vec3 {
        let y = color.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        if y <= 0. {
            return Vec3::ZERO;
        }
        // The shadow transition ends below middle grey. Both ends have
        // zero slope in the gain, avoiding a seam through smooth gradients.
        let t = (y / 0.05).min(1.);
        let shadow = 1. + (self.shadow_gain - 1.) * (1. - t).powi(2) * (1. + 2. * t);
        let excess = (y - self.knee).max(0.);
        // Retain some slope for metal reflections even well above the
        // diffuse range. The display transform applies the final shoulder.
        let compressed = excess / (1. + self.strength * excess);
        let shoulder = y.min(self.knee) + compressed + self.tail * (excess - compressed);
        color * (shadow * shoulder / y)
    }
}

impl Look {
    pub fn apply(&self, source: &[Vec3], size: [u32; 2]) -> Result<Vec<Vec3>> {
        let mut pixels = self.grade.apply(source, size)?;
        if self.glow {
            halation(&mut pixels, size);
        }
        if let Some(curve) = self.curve {
            for pixel in &mut pixels {
                *pixel = curve.map(*pixel);
            }
        }
        Ok(pixels)
    }
}

// Spread a small fraction of bright radiance through the lens. Three
// box passes approximate a Gaussian at each radius on a quarter-size grid.
fn blur(rows: &mut [Vec3], work: &mut [Vec3], width: usize, radius: usize) {
    let height = rows.len() / width;
    let norm = 1. / (2 * radius + 1) as f32;
    for y in 0..height {
        let start = width * y;
        let mut sum = Vec3::ZERO;
        for x in 0..radius {
            sum += rows[start + x];
        }
        for x in 0..width {
            if x + radius < width {
                sum += rows[start + x + radius];
            }
            if x > radius {
                sum -= rows[start + x - radius - 1];
            }
            work[x * height + y] = sum.max(Vec3::ZERO) * norm;
        }
    }
}

fn halation(pixels: &mut [Vec3], [width, height]: [u32; 2]) {
    let stride = 4;
    let w = (width as usize).div_ceil(stride);
    let h = (height as usize).div_ceil(stride);
    let mut bright = vec![Vec3::ZERO; w * h];
    for (i, pixel) in pixels.iter_mut().enumerate() {
        let x = i % width as usize;
        let y = i / width as usize;
        let peak = pixel.max_element();
        if peak > 0.42 {
            let spill = *pixel * (0.105 * (1. - 0.42 / peak));
            bright[x / stride + w * (y / stride)] += spill / (stride * stride) as f32;
            *pixel -= spill;
        }
    }
    let mut work = bright.clone();
    for (scale, weight) in [(0.06, 0.31), (0.16, 0.69)] {
        let radius = ((h as f32 * scale).round() as usize).min(w.min(h));
        let mut layer = bright.clone();
        for _ in 0..3 {
            blur(&mut layer, &mut work, w, radius);
            blur(&mut work, &mut layer, h, radius);
        }
        for (i, pixel) in pixels.iter_mut().enumerate() {
            let x = (((i % width as usize) as f32 + 0.5) / stride as f32 - 0.5).max(0.);
            let y = (((i / width as usize) as f32 + 0.5) / stride as f32 - 0.5).max(0.);
            let row = |j: usize| {
                let start = j * w;
                layer[start + x as usize].lerp(layer[start + (x as usize + 1).min(w - 1)], x.fract())
            };
            *pixel += row(y as usize).lerp(row((y as usize + 1).min(h - 1)), y.fract()) * weight;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glow_only_spreads_bright_sources_and_does_not_wrap() {
        let mut data = vec![Vec3::splat(0.18); 173 * 81];
        halation(&mut data, [173, 81]);
        for pixel in &data {
            assert_eq!(*pixel, Vec3::splat(0.18));
        }
        data[40 * 173] = Vec3::splat(5.);
        halation(&mut data, [173, 81]);
        assert!(data[40 * 173].x < 5.);
        assert!(data[40 * 173 + 5].x > 0.18);
        assert_eq!(data[41 * 173 - 1], Vec3::splat(0.18));
        for pixel in &data {
            assert!(pixel.is_finite());
        }
    }

    #[test]
    fn a_centered_light_redistributes_energy_inside_the_image() {
        let mut pixels = vec![Vec3::ZERO; 320 * 160];
        pixels[80 * 320 + 160] = Vec3::new(4., 2., 1.);
        halation(&mut pixels, [320, 160]);
        let mut sum = glam::DVec3::ZERO;
        for pixel in pixels {
            sum += pixel.as_dvec3();
        }
        assert!(sum.abs_diff_eq(glam::DVec3::new(4., 2., 1.), 1e-4));
    }
}
