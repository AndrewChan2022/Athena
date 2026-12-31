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
            // Near the noise floor a lone bright path can dominate the
            // aerosol signal. Preserve the wider allowance on highlights.
            let strength = (second * 32.).min(1.);
            let limit = second * (1.24 + 0.71 * strength) + 0.00055 + 0.00145 * strength;
            if peaks[i] > limit {
                image[i] *= limit / peaks[i];
            }
        }
    }
}

// A smooth shoulder retains midtones and approaches the sensor ceiling
// without a slope discontinuity at the knee. Inputs are exposed radiance.
fn shoulder(x: Vec3, knee: f32, ceiling: f32) -> Vec3 {
    let start = Vec3::splat(knee);
    let range = ceiling - knee;
    let excess = (x - start).max(Vec3::ZERO);
    x.min(start) + range * (Vec3::ONE - (-excess / range).exp())
}

// Energy fractions in the R, G and B sensor bands. A mixture of three
// normalized point-spread functions approximates longitudinal color and
// broad stray light. The residual weight stays in the focused image.
const LOBES: [(f32, Vec3); 3] = [
    (1.0, Vec3::new(0.117, 0.094, 0.166)),
    (4.0, Vec3::new(0.036, 0.025, 0.040)),
    (16.0, Vec3::new(0.015, 0.011, 0.013)),
];

fn spread(rgb: &mut [Vec3], width: usize, scale: f32) {
    let source = rgb.to_vec();
    let mut halo = vec![Vec3::ZERO; rgb.len()];
    let mut scratch = vec![Vec3::ZERO; rgb.len()];
    for (sigma, weight) in LOBES {
        let radius = (sigma * scale).round().max(1.) as usize;
        halo.copy_from_slice(&source);
        for _ in 0..3 {
            diffuse(&mut halo, &mut scratch, width, radius);
        }
        for ((c, original), soft) in rgb.iter_mut().zip(&source).zip(&halo) {
            *c += weight * (*soft - *original);
        }
    }
}

// Filter only the scattered portion of a sky ray. Opposite samples
// cancel a linear slope, and a pair that crosses a ridge has little
// influence. Keep the analytic through-light at the original pixel.
pub(crate) fn resolve_mist(
    rgb: &mut [Vec3],
    pixels: &[athena_prism::raytracing::path::Pixel],
    width: usize,
    exposure: f32,
) {
    let exposure = exposure.max(0.001);
    let height = rgb.len() / width;
    if width < 5 || height < 5 {
        return;
    }
    let eligible = |i: usize| {
        let pixel = &pixels[i];
        pixel.object == 0
            && pixel.volume.max_element() > 0.
            && pixel.emission.max_element() * exposure < 0.18
            && (pixel.beauty - pixel.emission - pixel.volume).abs().max_element() * exposure < 0.0001
    };
    let axes = [1, width, width - 1, width + 1];
    let mut layer = vec![Vec3::ZERO; rgb.len()];
    for y in 2..height - 2 {
        for x in 2..width - 2 {
            let i = x + width * y;
            if !eligible(i) {
                continue;
            }
            let center = pixels[i].volume.max(Vec3::ZERO);
            let mut sum = center;
            let mut total = 1.;
            let mut support = 0.0_f32;
            for stride in axes {
                for distance in 1..=2 {
                    let offset = stride * distance;
                    if !eligible(i - offset) || !eligible(i + offset) {
                        continue;
                    }
                    let a = pixels[i - offset].volume;
                    let b = pixels[i + offset].volume;
                    let pair = 0.5 * (a + b);
                    // A bright fold on one side must not raise the
                    // noise floor of the dark valley alongside it.
                    let level = pair.max_element().min(center.max_element());
                    let scale = 0.00036 / exposure + 0.16 * level;
                    let noise = scale * scale + pixels[i].variance;
                    let slope = a - b;
                    let error = (pair - center).length_squared() + 0.12 * slope.length_squared();
                    let weight = noise / (noise + 0.28 * error) / distance as f32;
                    sum += 2. * weight * pair;
                    total += 2. * weight;
                    support = support.max(a.max_element().min(b.max_element()));
                }
            }
            if total > 1. && support * exposure < 0.18 {
                let filtered = sum / total;
                let bound = 1.28 * support + 0.001 / exposure;
                let gain = bound / bound.max(filtered.max_element());
                layer[i] = filtered * gain;
                rgb[i] = pixels[i].emission + layer[i];
            }
        }
    }
    // Separate the broad wash from the narrow folds on the reconstructed
    // layer. Only restore a ridge with support on both sides along at
    // least one tangent. Never sharpen a raw path or a surface boundary.
    let radius = (width / 192).clamp(2, 12);
    if height <= 2 * radius {
        return;
    }
    for y in radius..height - radius {
        for x in radius..width - radius {
            let i = x + width * y;
            let c = layer[i];
            let level = c.max_element();
            if level <= 0. {
                continue;
            }
            let mut support = 0.0_f32;
            let mut base = Vec3::ZERO;
            let mut pairs = 0;
            let mut shoulder = Vec3::ZERO;
            for stride in axes {
                let reach = radius * stride;
                let left = layer[i - reach];
                let right = layer[i + reach];
                if left.max_element() <= 0. || right.max_element() <= 0. {
                    continue;
                }
                let near_left = layer[i - 2 * stride];
                let near_right = layer[i + 2 * stride];
                if near_left.max_element() <= 0. || near_right.max_element() <= 0. {
                    continue;
                }
                base += left + right;
                shoulder += near_left + near_right;
                pairs += 1;
                support = support.max(left.max_element().min(right.max_element()));
            }
            if pairs < 3 {
                continue;
            }
            let agreement = (support / level).min(1.);
            let confidence = level * level / (level * level + 2. * pixels[i].variance + 1e-12);
            let detail = (level - base.max_element() / (2. * pairs as f32)) / level;
            // Favor the short-scale ridge over the broad pedestal, with
            // the same support and uncertainty gates on both bands.
            let fine = (level - shoulder.max_element() / (2. * pairs as f32)) / level;
            let lift = 0.16 * detail.max(0.) + 0.78 * fine.max(0.);
            let scale = 1. + agreement * confidence * lift.min(0.32);
            rgb[i] = pixels[i].emission + c * scale;
        }
    }
}

// Suppress high-frequency sampling noise in dim scattered light.
// Work in linear exposure units. Keep structure where the local variance
// exceeds a shot-noise estimate, without borrowing from adjacent frames.
fn low_light(rgb: &mut [Vec3], width: usize) {
    let height = rgb.len() / width;
    if width < 5 || height < 5 {
        return;
    }
    let source = rgb.to_vec();
    let weights = [1., 4., 6., 4., 1.];
    for y in 2..height - 2 {
        for x in 2..width - 2 {
            let i = x + y * width;
            let center = source[i];
            if center.max_element() >= 0.2 {
                continue;
            }
            let mut mean = Vec3::ZERO;
            let mut second = 0.;
            for (j, wy) in weights.iter().enumerate() {
                let first = i - 2 * width - 2 + j * width;
                for (k, wx) in weights.iter().enumerate() {
                    let value = source[first + k];
                    let weight = wx * wy / 256.;
                    mean += weight * value;
                    second += weight * value.length_squared();
                }
            }
            let variance = (second - mean.length_squared()).max(0.);
            let noise = 0.000023 + 0.0016 * mean.element_sum();
            let blend = noise / (noise + variance);
            rgb[i] = center.lerp(mean, blend * (1. - 5. * center.max_element()));
        }
    }
}

pub(crate) fn develop(rgb: &mut [Vec3], size: [u32; 2], exposure: f32) {
    let width = size[0] as usize;
    reject_spikes(rgb, width);
    let gain = exposure.max(0.001);
    for pixel in rgb.iter_mut() {
        // Bound charge feeding the halo while preserving color through
        // the transition. Never modify the underlying film or EXR.
        *pixel = shoulder(pixel.max(Vec3::ZERO) * gain, 5., 17.);
    }
    low_light(rgb, width);
    spread(rgb, width, width as f32 / 768.);
    for pixel in rgb {
        *pixel = shoulder(*pixel, 2., 8.) / gain;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sensor_shoulder_is_linear_then_monotone_and_bounded() {
        let mut previous = 0.;
        for i in 0..200 {
            let x = i as f32 * 0.25;
            let y = shoulder(Vec3::splat(x), 2., 8.).x;
            if x <= 2. {
                assert_eq!(x, y);
            }
            assert!(y >= previous && y <= 8.);
            previous = y;
        }
        assert!(previous > 7.99);
    }

    #[test]
    fn spectral_spread_keeps_each_band_normalized() {
        let width = 111;
        let center = 55 * width + 55;
        let mut image = vec![Vec3::ZERO; width * width];
        image[center] = Vec3::ONE;
        spread(&mut image, width, 1.);
        let mut total = DVec3::ZERO;
        for pixel in &image {
            assert!(pixel.is_finite() && pixel.min_element() >= -1e-7);
            total += pixel.as_dvec3();
        }
        assert!(total.abs_diff_eq(DVec3::ONE, 1e-5));
        assert!(image[center].z < image[center].y);
        assert!(image[center + 4].z > image[center + 4].y);
    }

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
    fn tealight_reconstruction_preserves_sky_and_one_pixel_folds() {
        use athena_prism::raytracing::path::Pixel;

        let mut pixels = [Pixel::default(); 81];
        let mut image = [Vec3::ZERO; 81];
        for (i, p) in pixels.iter_mut().enumerate() {
            let level = if i / 9 == 4 {
                0.024
            } else {
                0.001
            };
            p.volume = Vec3::splat(level);
            p.emission = Vec3::splat(0.003 * (i % 9) as f32);
            p.beauty = p.emission + p.volume;
            image[i] = p.beauty;
        }
        // A core sample belongs to the fold. A single unsupported peak
        // in the next row must not grow into a second ridge.
        pixels[31].volume += Vec3::splat(0.03);
        pixels[31].beauty += Vec3::splat(0.03);
        image[31] = pixels[31].beauty;
        pixels[50].object = 3;
        resolve_mist(&mut image, &pixels, 9, 1.);
        assert!(image[40].x > pixels[40].emission.x + 0.021);
        assert!(image[31].x < pixels[31].emission.x + 0.004);
        assert_eq!(image[50], pixels[50].beauty);
        assert!((image[58].x - pixels[58].beauty.x).abs() < 0.0001);
    }

    #[test]
    fn tealight_mist_preserves_a_dim_ridge_and_flat_sky() {
        use athena_prism::raytracing::path::Pixel;

        let mut pixels = [Pixel::default(); 169];
        let mut image = [Vec3::ZERO; 169];
        for (i, pixel) in pixels.iter_mut().enumerate() {
            let level = if i / 13 == 6 {
                0.003
            } else {
                0.001
            };
            pixel.volume = Vec3::splat(level);
            pixel.emission = Vec3::new(0.009, 0.006, 0.002);
            pixel.beauty = pixel.emission + pixel.volume;
            image[i] = pixel.beauty;
        }
        resolve_mist(&mut image, &pixels, 13, 1.);
        let center = 6 * 13 + 6;
        let ridge = image[center] - pixels[center].emission;
        assert!(ridge.x > 0.0028 && ridge.x < 0.0037);
        assert!((ridge.x - ridge.z).abs() < 1e-6);
        let flat = 3 * 13 + 6;
        assert!(image[flat].abs_diff_eq(pixels[flat].beauty, 1e-6));
    }

    #[test]
    fn dim_noise_falls_while_a_sharp_edge_survives() {
        let mut pixels = vec![Vec3::splat(0.02); 17 * 9];
        for (i, color) in pixels.iter_mut().enumerate() {
            if i % 17 >= 9 {
                *color = Vec3::splat(0.15);
            } else if i % 2 == 0 {
                *color = Vec3::splat(0.024);
            }
        }
        low_light(&mut pixels, 17);
        let line = &pixels[68..85];
        assert!((line[4].x - line[5].x).abs() < 0.001);
        assert!(line[9].x - line[8].x > 0.12);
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
