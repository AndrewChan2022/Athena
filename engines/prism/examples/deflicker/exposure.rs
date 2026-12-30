//! Correct brief changes in reflected light without averaging moving contours.
use super::{Frame, Pixel, Point, Vec3, VecDeque, warp};
use rayon::prelude::*;

fn intensity(rgb: Vec3) -> f32 {
    let value = rgb.max(Vec3::ZERO);
    (value / (value + 0.24)).dot(Vec3::new(0.26, 0.57, 0.17))
}

fn neighbors(frame: &Frame, i: usize, step: usize, radius: usize, mut visit: impl FnMut(usize, f32)) {
    let x = i % frame.width;
    let y = i / frame.width;
    let p = frame.pixels[i];
    let start_x = x - step * radius.min(x / step);
    let start_y = y - step * radius.min(y / step);
    for v in (start_y..=(y + radius * step).min(frame.height - 1)).step_by(step) {
        for u in (start_x..=(x + radius * step).min(frame.width - 1)).step_by(step) {
            let j = v * frame.width + u;
            let q = frame.pixels[j];
            if !q.film || q.object != p.object || q.material != p.material {
                continue;
            }
            let distance = (u.abs_diff(x).pow(2) + v.abs_diff(y).pow(2)) as f32;
            visit(j, distance);
        }
    }
}

// Integrate the footprint of each coarse illumination sample before
// striding over the field. A separable tent at the sampling pitch cancels
// a periodic signal at that pitch regardless of subpixel phase. This is
// only a guide for exposure. Never replace the source radiance with it.
fn integrate_axis(frame: &Frame, light: &[f32], pitch: usize, vertical: bool) -> Vec<f32> {
    let stride = if vertical {
        frame.width
    } else {
        1
    };
    let length = if vertical {
        frame.height
    } else {
        frame.width
    };
    (0..light.len())
        .into_par_iter()
        .map(|i| {
            let p = frame.pixels[i];
            if !p.film || p.object == 0 {
                return light[i];
            }
            let coordinate = (i / stride) % length;
            let mut mass = 0.;
            let mut sum = 0.;
            let start = coordinate.saturating_sub(pitch - 1);
            let end = (coordinate + pitch).min(length);
            let origin = i - coordinate * stride;
            for tap in start..end {
                let j = origin + tap * stride;
                if j == i || frame.pixels[j].compatible(p) {
                    let weight = (pitch - coordinate.abs_diff(tap)) as f32;
                    sum += light[j] * weight;
                    mass += weight;
                }
            }
            sum / mass
        })
        .collect()
}

fn integrate(frame: &Frame, light: Vec<f32>, pitch: usize) -> Vec<f32> {
    if pitch == 1 {
        return light;
    }
    let rows = integrate_axis(frame, &light, pitch, false);
    integrate_axis(frame, &rows, pitch, true)
}

// A broad footprint follows film motion, not individual bright texels.
// Compute once per raw frame so the two temporal directions agree.
pub(super) fn illumination(frame: &Frame) -> Vec<f32> {
    let values: Vec<_> = frame.pixels.iter().map(|p| intensity(p.color)).collect();
    let step = ((frame.width + 108) / 216).max(1);
    let values = integrate(frame, values, step);
    // Keep the light footprint proportional to the shot, independent
    // of the integer spacing between coarse sampling positions.
    let radius = (frame.width as f32 / 38.).max(5.);
    (0..values.len())
        .into_par_iter()
        .map(|i| {
            let p = frame.pixels[i];
            if !p.film || p.object == 0 {
                return 0.;
            }
            let mut sum = 0.;
            let mut mass = 0.;
            neighbors(frame, i, step, 5, |j, distance| {
                let q = frame.pixels[j];
                let agreement = ((p.normal.dot(q.normal) - 0.8) * 5.).clamp(0., 1.);
                let weight = agreement * (1. - distance / (radius * radius)).max(0.);
                sum += values[j] * weight;
                mass += weight;
            });
            sum / mass.max(1.)
        })
        .collect()
}

fn reversal(before: f32, now: f32, after: f32) -> f32 {
    let a = before - now;
    let b = after - now;
    if a * b <= 0. {
        return 0.;
    }
    let change = a.abs().min(b.abs());
    // Preserve flashes and cuts. Suppress only a short reversal.
    let reject = (1. - (a.abs().max(b.abs()) / 0.16).powi(2)).max(0.);
    let visible = ((now - 0.11) / 0.12).clamp(0., 1.);
    // d(intensity) / d(log radiance) is at most 1/4. Keep a
    // margin below the inverse slope to avoid reversing the correction.
    (a.signum() * change * 3.98 * reject * visible).clamp(-0.20, 0.20)
}

fn follow(hit: Pixel, xy: Point, frame: &Frame, light: &[f32], forward: bool) -> Option<f32> {
    let (_, uv) = warp(hit, xy, frame, forward)?;
    let base = uv.floor();
    let t = uv - base;
    let mut result = 0.;
    for (offset, weight) in [
        (Point::ZERO, (1. - t.x) * (1. - t.y)),
        (Point::X, t.x * (1. - t.y)),
        (Point::Y, (1. - t.x) * t.y),
        (Point::ONE, t.x * t.y),
    ] {
        if weight <= 0. {
            continue;
        }
        let coord = base + offset;
        if !frame.nearest(coord)?.compatible(hit) {
            return None;
        }
        result += weight * light[coord.y as usize * frame.width + coord.x as usize];
    }
    Some(result)
}

fn exposure(
    frames: &VecDeque<Frame>,
    light: &VecDeque<Vec<f32>>,
    center: usize,
    i: usize,
) -> Option<f32> {
    let frame = &frames[center];
    let p = frame.pixels[i];
    if !p.valid || center == 0 || center + 1 >= frames.len() {
        return None;
    }
    let xy = Point::new((i % frame.width) as f32, (i / frame.width) as f32);
    let before = follow(p, xy, &frames[center - 1], &light[center - 1], false)?;
    let after = follow(p, xy, &frames[center + 1], &light[center + 1], true)?;
    Some(reversal(before, light[center][i], after))
}

// Restore contrast at the scale of a window edge. The fine band is
// attenuated independently, so single-pixel grain is never sharpened.
fn contour(frame: &Frame, rgb: &[Vec3], values: &[f32], i: usize) -> Vec3 {
    let center = values[i];
    let mut inner = 0.;
    let mut mass = 0.;
    let mut low = center;
    let mut high = center;
    let mut color = Vec3::ZERO;
    let mut minimum = rgb[i];
    let mut maximum = rgb[i];
    let mut support = 0.0_f32;
    neighbors(frame, i, 1, 1, |j, d| {
        if frame.pixels[j].compatible(frame.pixels[i]) {
            let weight = 1. / (1. + d + (d - 1.).max(0.));
            if j != i {
                support = support.max(values[j]);
            }
            minimum = minimum.min(rgb[j]);
            maximum = maximum.max(rgb[j]);
            inner += weight * values[j];
            color += weight * rgb[j] / (0.24 + rgb[j].max_element().max(0.));
            mass += weight;
            low = low.min(values[j]);
            high = high.max(values[j]);
        }
    });
    if mass < 2. {
        return rgb[i];
    }
    inner /= mass;
    let mut outer = 0.;
    let mut total = 0.;
    neighbors(frame, i, 2, 2, |j, d| {
        if frame.pixels[j].compatible(frame.pixels[i]) {
            let weight = 1. / (1. + d * 0.08);
            outer += values[j] * weight;
            total += weight;
        }
    });
    let strength = ((high - 0.18) / 0.22).clamp(0., 1.) * ((support - 0.15) / 0.15).clamp(0., 1.);
    let band = inner - outer / total.max(1.);
    let edge = ((high - low - 0.12) / 0.32).clamp(0., 1.);
    let detail = (0.82 * band * (0.65 + 0.35 * edge)).clamp(low - center, high - center);
    let fine = color / mass;
    let filtered = fine * (0.24 / (1. - fine.max_element()).max(0.001));
    // Keep strong edges. Average more of the fine band inside
    // the reflected pane, where variance dominates changes in color.
    // Suppress chromatic speckle more strongly than luminance detail.
    let luma = Vec3::new(0.26, 0.57, 0.17);
    let equalized = filtered * ((0.01 + rgb[i].dot(luma)) / (0.01 + filtered.dot(luma)).max(0.01));
    let base = rgb[i].lerp(filtered.lerp(equalized, 0.51 * edge), 0.70 * strength);
    let log_gain = (detail / (0.08 + center * (1. - center))).clamp(-0.50, 0.50);
    (base * (strength * log_gain).exp()).clamp(minimum, maximum)
}

pub(super) fn balance(
    frames: &VecDeque<Frame>,
    light: &VecDeque<Vec<f32>>,
    center: usize,
    rgb: &[Vec3],
) -> Vec<Vec3> {
    let frame = &frames[center];
    let values: Vec<_> = rgb.iter().copied().map(intensity).collect();
    (0..rgb.len())
        .into_par_iter()
        .map(|i| {
            let p = frame.pixels[i];
            if !p.film || p.object == 0 {
                return rgb[i];
            }
            let gain = exposure(frames, light, center, i).unwrap_or(0.);
            contour(frame, rgb, &values, i) * gain.exp()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_ramps_cuts_and_flashes() {
        assert_eq!(reversal(0.24, 0.26, 0.28), 0.);
        assert_eq!(reversal(0.24, 0.24, 0.48), 0.);
        assert_eq!(reversal(0.24, 0.9, 0.26), 0.);
        assert_eq!(reversal(0.25, 0.3, 0.27), reversal(0.27, 0.3, 0.25));
        assert!(reversal(0.24, 0.27, 0.25) < 0.);
        assert!(reversal(0.27, 0.24, 0.26) > 0.);
    }

    fn wall(level: f32) -> Frame {
        let pixel = Pixel {
            color: Vec3::splat(level),
            normal: Vec3::Z,
            depth: 1.,
            object: 1,
            valid: true,
            film: true,
            ..Default::default()
        };
        Frame {
            width: 13,
            height: 13,
            pixels: vec![pixel; 169],
        }
    }

    #[test]
    fn sampling_pitch_does_not_turn_a_translating_stripe_into_a_pulse() {
        let frame = wall(0.1);
        for pitch in [2, 3, 4, 5] {
            for phase in 0..pitch {
                let mut signal = vec![0.; frame.pixels.len()];
                for (i, value) in signal.iter_mut().enumerate() {
                    if (i % frame.width + phase) % pitch == 0 {
                        *value = 1.;
                    }
                }
                let fitted = integrate(&frame, signal, pitch);
                assert!((fitted[84] - 1. / pitch as f32).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn integrated_guide_stops_at_a_surface_change() {
        let mut frame = wall(0.1);
        let mut signal = vec![0.25; frame.pixels.len()];
        for (i, p) in frame.pixels.iter_mut().enumerate() {
            if i % frame.width > 6 {
                p.object = 8;
                signal[i] = 0.9;
            }
        }
        let fitted = integrate(&frame, signal.clone(), 5);
        for (a, b) in fitted.iter().zip(signal) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn requires_two_visible_neighbors_on_the_same_film() {
        let mut frames = VecDeque::from([wall(0.20), wall(0.23), wall(0.20)]);
        let light = frames.iter().map(illumination).collect();
        let rgb = vec![Vec3::splat(0.23); 169];
        let result = balance(&frames, &light, 1, &rgb);
        assert!(result[84].x < 0.23 && result[84].x > 0.20);
        assert!(exposure(&frames, &light, 0, 84).is_none());
        assert!(exposure(&frames, &light, 2, 84).is_none());
        frames[0].pixels[84].object = 2;
        assert!(exposure(&frames, &light, 1, 84).is_none());
        frames[0].pixels[84].object = 1;
        frames[2].pixels[84].valid = false;
        assert!(exposure(&frames, &light, 1, 84).is_none());
    }

    #[test]
    fn preserves_isolated_glints_and_limits_contour_overshoot() {
        let frame = wall(0.03);
        let mut rgb = vec![Vec3::splat(0.03); 169];
        rgb[84] = Vec3::splat(9.);
        let values: Vec<_> = rgb.iter().copied().map(intensity).collect();
        assert_eq!(contour(&frame, &rgb, &values, 84), rgb[84]);
        for row in rgb.chunks_mut(13) {
            row[6] = Vec3::splat(0.35);
            row[7..].fill(Vec3::splat(0.9));
        }
        let values: Vec<_> = rgb.iter().copied().map(intensity).collect();
        let mut previous = 0.;
        for i in 78..91 {
            let value = contour(&frame, &rgb, &values, i).x;
            assert!(value >= previous && (0.03..=0.9).contains(&value));
            previous = value;
        }
    }

    #[test]
    fn avoids_cross_material_light_leaks() {
        let mut frame = wall(0.2);
        for row in frame.pixels.chunks_mut(13) {
            for pixel in &mut row[7..] {
                pixel.material = 2;
                pixel.color = Vec3::splat(8.);
            }
        }
        let light = illumination(&frame);
        assert!((light[84] - intensity(Vec3::splat(0.2))).abs() < 1e-5);
        let rgb: Vec<_> = frame.pixels.iter().map(|p| p.color).collect();
        assert!((contour(&frame, &rgb, &light, 84) - rgb[84]).length() < 1e-5);
    }
}
