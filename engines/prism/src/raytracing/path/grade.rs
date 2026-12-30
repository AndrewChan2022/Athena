//! Display preparation for scene-linear RGB. Never changes the raw film or EXR.
use anyhow::{Result, ensure};
use glam::Vec3;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Grade {
    pub exposure_ev: f32,
    pub balance: Vec3,
    pub contrast: f32,
    pub saturation: f32,
    pub shadow_tint: Vec3,
    pub highlight_tint: Vec3,
    pub diffusion: f32,
    pub vignette: f32,
}

impl Default for Grade {
    fn default() -> Self {
        Self {
            exposure_ev: 0.,
            balance: Vec3::ONE,
            contrast: 1.,
            saturation: 1.,
            shadow_tint: Vec3::ONE,
            highlight_tint: Vec3::ONE,
            diffusion: 0.,
            vignette: 0.,
        }
    }
}

// Separable, symmetric B-spline passes at increasing scales. Redistribute
// between valid taps, retaining missing edge weights at the centre. This
// keeps both integrated energy and a uniform field fixed.
fn diffuse(rgb: &mut [Vec3], width: usize, strength: f32) {
    let height = rgb.len() / width;
    let mut layer = rgb.to_vec();
    let mut work = layer.clone();
    let mut stride = 1;
    loop {
        for horizontal in [true, false] {
            work.par_iter_mut().enumerate().for_each(|(i, pixel)| {
                let x = i % width;
                let y = i / width;
                let mut value = layer[i];
                for offset in [-2_isize, -1, 1, 2] {
                    let delta = offset * stride as isize;
                    let (u, v) = if horizontal {
                        (x.wrapping_add_signed(delta), y)
                    } else {
                        (x, y.wrapping_add_signed(delta))
                    };
                    if u < width && v < height {
                        let weight = if offset.abs() == 1 {
                            0.25
                        } else {
                            0.0625
                        };
                        value += (layer[u + v * width] - layer[i]) * weight;
                    }
                }
                *pixel = value;
            });
            std::mem::swap(&mut layer, &mut work);
        }
        if stride * 48 >= height {
            break;
        }
        stride *= 2;
    }
    rgb.par_iter_mut().zip(layer).for_each(|(pixel, blur)| {
        *pixel = pixel.lerp(blur, strength);
    });
}

impl Grade {
    pub fn apply(&self, input: &[Vec3], [w, h]: [u32; 2]) -> Result<Vec<Vec3>> {
        ensure!(w > 0 && h > 0 && u64::from(w) * u64::from(h) == input.len() as u64, "invalid plate size");
        ensure!((-16.0..=16.).contains(&self.exposure_ev), "grade exposure outside ±16 EV");
        ensure!((0.1..=3.).contains(&self.contrast), "invalid grade contrast");
        ensure!((0.0..=4.).contains(&self.saturation), "invalid grade saturation");
        ensure!((0.0..=1.).contains(&self.diffusion), "invalid diffusion fraction");
        ensure!((0.0..=4.).contains(&self.vignette), "invalid corner falloff");
        for gain in [self.balance, self.shadow_tint, self.highlight_tint] {
            ensure!(gain.is_finite() && gain.min_element() >= 0., "invalid colour gain");
        }
        let mut pixels = input.to_vec();
        for rgb in &pixels {
            ensure!(rgb.is_finite(), "non-finite grade input");
        }
        if self.diffusion > 0. {
            diffuse(&mut pixels, w as usize, self.diffusion);
        }
        let gain = self.balance * self.exposure_ev.exp2();
        let luma = Vec3::new(0.2126, 0.7152, 0.0722);
        pixels.par_iter_mut().enumerate().for_each(|(i, rgb)| {
            let x = (i % w as usize) as f32;
            let y = (i / w as usize) as f32;
            let u = (x + 0.5) * 2. / w as f32 - 1.;
            let v = (y + 0.5) * 2. / h as f32 - 1.;
            let radius = 0.5 * (u * u + v * v);
            let color = rgb.max(Vec3::ZERO) * gain * (-self.vignette * radius * radius).exp2();
            let y = color.dot(luma);
            let tone = y / (y + 0.18);
            let tint = self.shadow_tint.lerp(self.highlight_tint, tone);
            let scale = (y.max(1e-8) / 0.18).powf(self.contrast - 1.);
            let chroma = color - Vec3::splat(y);
            // Limit saturation along the constant-luminance direction.
            let limit = y / (-chroma.min_element()).max(1e-12);
            let sat = self.saturation.min(limit);
            *rgb = (Vec3::splat(y) + chroma * sat).max(Vec3::ZERO) * tint * scale;
        });
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_grade_and_diffusion_conserve_energy() -> Result<()> {
        let mut src = vec![Vec3::ZERO; 57 * 103];
        src[0] = Vec3::new(4., 2., 0.);
        src[51 * 57 + 28] = Vec3::new(1., 1., 8.);
        let original = src.clone();
        let neutral = Grade::default().apply(&src, [57, 103])?;
        assert!(neutral[51 * 57 + 28].abs_diff_eq(src[51 * 57 + 28], 1e-6));
        let grade = Grade {
            diffusion: 0.25,
            ..Default::default()
        };
        let filtered = grade.apply(&src, [57, 103])?;
        let mut sum = glam::DVec3::ZERO;
        for rgb in &filtered {
            sum += rgb.as_dvec3();
        }
        assert!(sum.abs_diff_eq(glam::DVec3::new(5., 3., 8.), 1e-5), "{sum}");
        assert!(filtered[1].x > 0. && filtered[56].x == 0.);
        assert_eq!(original, src);
        Ok(())
    }

    #[test]
    fn grade_stops_pivot_and_invalid_input() -> Result<()> {
        let mut g = Grade {
            exposure_ev: 1.,
            contrast: 1.25,
            ..Default::default()
        };
        let mid = g.apply(&[Vec3::splat(0.09)], [1, 1])?;
        assert!(mid[0].abs_diff_eq(Vec3::splat(0.18), 1e-6));
        g.saturation = 0.;
        let grey = g.apply(&[Vec3::X], [1, 1])?;
        assert_eq!(grey[0].min_element(), grey[0].max_element());
        g.exposure_ev = f32::NAN;
        assert!(g.apply(&[Vec3::X], [1, 1]).is_err());
        Ok(())
    }
}
