//! Screen-space approximation to finite optical resolution and stray light.
//! Work on linear radiance before display mapping. Keep raw and EXR unchanged.
use glam::{DVec3, Vec3};

fn sweep(input: &[Vec3], output: &mut [Vec3], length: usize, stride: usize, radius: usize) {
    let weight = 1.0 / (2 * radius + 1) as f64;
    for line in 0..input.len() / length {
        let start = (line / stride) * length * stride + line % stride;
        let read = |index: usize| {
            input[start + index.min(length - 1) * stride].as_dvec3()
        };
        let mut sum = DVec3::ZERO;
        for k in 0..=radius * 2 {
            sum += read(k.saturating_sub(radius));
        }
        for i in 0..length {
            output[start + i * stride] = (sum * weight).as_vec3();
            sum += read(i + radius + 1) - read(i.saturating_sub(radius));
        }
    }
}

fn diffuse(image: &mut [Vec3], scratch: &mut [Vec3], width: usize, radius: usize) {
    sweep(image, scratch, width, 1, radius);
    sweep(scratch, image, image.len() / width, width, radius);
}

// Keep the support of a bright line or emitter. An isolated path with
// no similar neighbour would otherwise scatter through the entire halo.
fn reject_spikes(image: &mut [Vec3], width: usize) {
    let height = image.len() / width;
    if width < 3 || height < 3 {
        return;
    }
    let peaks: Vec<f32> = image.iter().copied().map(Vec3::max_element).collect();
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let i = x + width * y;
            let mut top = 0.0_f32;
            let mut second = 0.0_f32;
            for row in [i - width, i, i + width] {
                for j in row - 1..=row + 1 {
                    if i != j {
                        second = second.max(top.min(peaks[j]));
                        top = top.max(peaks[j]);
                    }
                }
            }
            let limit = second * 1.95 + 0.002;
            if peaks[i] > limit {
                image[i] *= limit / peaks[i];
            }
        }
    }
}

pub(crate) fn develop(rgb: &mut [Vec3], size: [u32; 2], exposure: f32) {
    let width = size[0] as usize;
    reject_spikes(rgb, width);
    let scale = width as f32 / 768.;
    let mut halo = Vec::with_capacity(rgb.len());
    let limit = 14. / exposure.max(0.001);
    for p in rgb.iter_mut() {
        // Bound the energy that can spill from a saturated photosite.
        *p = p.min(Vec3::splat(limit));
        halo.push(*p);
    }
    let mut scratch = vec![Vec3::ZERO; rgb.len()];
    let mut sharp = halo.clone();
    diffuse(&mut sharp, &mut scratch, width, scale.round().max(1.) as usize);
    for (c, blurred) in rgb.iter_mut().zip(sharp) {
        *c = c.lerp(blurred, 0.6);
    }
    for (sigma, weight) in [(4.0, 0.044), (17.0, 0.025)] {
        let radius = (sigma * scale).round().max(1.) as usize;
        for _ in 0..3 {
            diffuse(&mut halo, &mut scratch, width, radius);
        }
        for (c, soft) in rgb.iter_mut().zip(&halo) {
            *c = c.lerp(*soft, weight);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_light_survives_diffusion_on_non_square_frame() {
        let color = Vec3::new(0.05, 0.4, 0.3);
        let mut image = vec![color; 13 * 7];
        develop(&mut image, [13, 7], 1.);
        for pixel in image {
            assert!(pixel.abs_diff_eq(color, 1e-6));
        }
    }

    #[test]
    fn outlier_does_not_bloom_but_thin_light_remains() {
        let mut pixels = [Vec3::splat(0.002); 81];
        pixels[10] = Vec3::splat(24.);
        for index in 38..=42 {
            pixels[index] = Vec3::ONE;
        }
        reject_spikes(&mut pixels, 9);
        assert!(pixels[10].x < 0.01);
        assert_eq!(pixels[40], Vec3::ONE);
    }

    #[test]
    fn single_source_spreads_symmetrically_without_crossing_rows() {
        let mut image = vec![Vec3::ZERO; 35];
        image[17] = Vec3::ONE;
        diffuse(&mut image, &mut [Vec3::ZERO; 35], 7, 1);
        assert!(image[16].abs_diff_eq(image[18], 1e-6));
        assert!(image[10].abs_diff_eq(image[24], 1e-6));
        assert!(image[16].x > 0.);
        assert!(image[20].length() < 1e-6);
        let energy = image.iter().copied().sum::<Vec3>();
        assert!(energy.abs_diff_eq(Vec3::ONE, 1e-5));
    }
}
