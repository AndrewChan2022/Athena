//! Denoise along a reflection without blurring its outline.
//! All taps use the current frame. The direction is continuous so a moving
//! edge cannot switch abruptly between horizontal and diagonal filters.
use super::{Frame, Vec3};
use rayon::prelude::*;

fn guide(c: Vec3) -> Vec3 {
    let v = c.max(Vec3::ZERO);
    v / (v + 0.24)
}

fn luma(v: Vec3) -> f32 {
    v.dot(Vec3::new(0.26, 0.57, 0.17))
}

fn filter_at(frame: &Frame, rgb: &[Vec3], compressed: &[Vec3], i: usize) -> Vec3 {
    let p = frame.pixels[i];
    let w = frame.width;
    let x = i % w;
    let y = i / w;
    if !p.film || p.object == 0 || x < 2 || y < 2 || x + 2 >= w || y + 2 >= frame.height {
        return rgb[i];
    }
    let center = compressed[i];
    let level = luma(center);
    let mut dx = 0.;
    let mut dy = 0.;
    let mut inner = Vec3::ZERO;
    // Require two bright neighbors so an isolated glint cannot
    // turn on the filter for itself or for nearby dark pixels.
    let mut peak = 0.0_f32;
    let mut support = 0.0_f32;
    let mut min_color = center;
    let mut max_color = center;
    for row in 0..3 {
        for col in 0..3 {
            let j = i - w - 1 + row * w + col;
            if !frame.pixels[j].compatible(p) {
                return rgb[i];
            }
            let value = luma(compressed[j]);
            let x = col as f32 - 1.;
            let y = row as f32 - 1.;
            dx += value * x * (2. - y.abs());
            dy += value * y * (2. - x.abs());
            inner += compressed[j] * ((2. - x.abs()) * (2. - y.abs()) / 16.);
            min_color = min_color.min(compressed[j]);
            max_color = max_color.max(compressed[j]);
            if i != j {
                support = support.max(peak.min(value));
                peak = peak.max(value);
            }
        }
    }
    let strength = ((support - 0.15) / 0.17).clamp(0., 1.);
    if strength == 0. {
        return rgb[i];
    }
    // A one-pixel change can turn the 3x3 gradient at a curved edge.
    // Estimate a broader direction as well, using the derivative of a
    // separable binomial kernel. A ramp has the same slope at both scales.
    let smooth = [1., 4., 6., 4., 1.];
    let derivative = [-1., -2., 0., 2., 1.];
    let mut broad = 0.;
    let mut middle = 0.;
    let mut mass = 0.;
    let mut wide_x = 0.;
    let mut wide_y = 0.;
    for row in 0..5 {
        for col in 0..5 {
            let j = i - 2 * w - 2 + row * w + col;
            if frame.pixels[j].compatible(p) {
                let value = luma(compressed[j]);
                broad += value;
                middle += smooth[col] * smooth[row] * value / 256.;
                mass += 1.;
                wide_x += derivative[col] * smooth[row] * value;
                wide_y += derivative[row] * smooth[col] * value;
            }
        }
    }
    // Do not infer a direction from an incomplete or opposing stencil.
    let local_slope = (dx * dx + dy * dy).sqrt();
    if mass == 25. && dx * wide_x + dy * wide_y > 0. {
        dx = 0.45 * dx + 0.55 * wide_x / 16.;
        dy = 0.45 * dy + 0.55 * wide_y / 16.;
    }
    let magnitude = dx * dx + dy * dy;
    let mut sum = Vec3::ZERO;
    let mut total = 0.;
    for (step, dot, length) in [(1, dx, 1.), (w, dy, 1.), (w + 1, dx + dy, 2.), (w - 1, dx - dy, 2.)] {
        let alignment = dot * dot / ((magnitude + 0.02) * length);
        let weight = (1. - alignment).powi(5) / length;
        let a = compressed[i - step];
        let b = compressed[i + step];
        let mismatch = (luma(a) - level).abs().max((luma(b) - level).abs());
        let trust = weight / (1. + (mismatch / 0.34).powi(4));
        sum += ((a + b) * 0.5 - center) * trust;
        total += trust;
    }
    let along = sum / total.max(1.);
    // Restore contrast from two low-pass estimates. Boosting the
    // center sample itself would sharpen one-pixel reversals as well.
    let band = luma(inner) - broad / mass;
    let mut outer = 0.;
    let mut count = 0.0_f32;
    if mass == 25. && x >= 4 && y >= 4 && x + 4 < w && y + 4 < frame.height {
        for row in 0..9 {
            for col in 0..9 {
                let j = i - 4 * w - 4 + row * w + col;
                if frame.pixels[j].compatible(p) {
                    outer += luma(compressed[j]);
                    count += 1.;
                }
            }
        }
    }
    // Fade the wider band near silhouettes. A tap entering or
    // leaving the surface should not toggle the entire correction.
    let coverage = ((count - 65.) / 16.).clamp(0., 1.);
    let soft_band = (middle - outer / count.max(1.)) * coverage;
    // Smooth the high-frequency color residual separately from luma.
    // Taper the extra correction where the color itself forms a contour.
    let fine = inner - center;
    let chroma = fine - Vec3::splat(luma(fine));
    let chroma_weight = 0.33 / (1. + (chroma.length() / 0.09).powi(2));
    // Avoid boosting low-contrast grain away from a window edge.
    let confidence = magnitude / (magnitude + 0.12);
    let contrast = Vec3::splat((0.405 * band + 0.257 * soft_band) * (0.82 + 0.18 * confidence));
    // A fully resolved step should see no cross-edge exchange.
    let span = (luma(max_color) - luma(min_color)).max(0.01);
    let slope = ((local_slope / span - 3.72) / 0.26).clamp(0., 1.);
    // Scale the fine footprint between the preview and full-HD widths.
    let footprint = ((frame.width as f32 - 768.) / 1152.).clamp(0., 1.);
    let cross = 0.15 + (0.41 + 0.11 * footprint) * (1. - slope);
    let correction = along * 0.32 + fine * cross + chroma * chroma_weight + contrast;
    let restored = center + correction * strength;
    // Keep subpixel ripples from sticking to the local maximum during
    // the transition to a resolved step. Leave both endpoints intact.
    let transition = strength * slope * (1. - slope);
    let c = restored.clamp(min_color, max_color).lerp(center + along, transition);
    let decoded = 0.24 * c / (Vec3::ONE - c).max(Vec3::splat(1e-6));
    // Preserve unchanged components exactly, including HDR values
    // whose compressed representation rounds to one.
    Vec3::select(c.cmpeq(center), rgb[i], decoded)
}

pub(super) fn filter(frame: &Frame, rgb: &[Vec3]) -> Vec<Vec3> {
    let compressed: Vec<_> = rgb.iter().copied().map(guide).collect();
    (0..rgb.len()).into_par_iter().map(|i| filter_at(frame, rgb, &compressed, i)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::Pixel;

    fn surface() -> Frame {
        let p = Pixel {
            film: true,
            normal: Vec3::Z,
            object: 3,
            depth: 2.,
            ..Default::default()
        };
        Frame {
            pixels: vec![p; 121],
            width: 11,
            height: 11,
        }
    }

    #[test]
    fn suppresses_tangent_ripple_without_softening_a_straight_edge() {
        let frame = surface();
        let mut rgb = vec![Vec3::splat(0.08); frame.pixels.len()];
        for row in rgb.chunks_mut(frame.width) {
            row[5..].fill(Vec3::splat(0.75));
        }
        let stable = filter(&frame, &rgb);
        assert!((stable[60].x - 0.75).abs() < 1e-5);
        assert!((stable[59].x - 0.08).abs() < 1e-5);
        rgb[60] = Vec3::splat(0.82);
        let result = filter(&frame, &rgb);
        assert!(result[60].x < 0.82 && result[60].x >= 0.75);
    }

    #[test]
    fn rejects_material_boundaries_and_skips_the_background() {
        let mut frame = surface();
        let mut rgb = vec![Vec3::splat(0.04); 121];
        rgb[60] = Vec3::new(1., 0.85, 0.9);
        rgb[61] = Vec3::splat(0.9);
        frame.pixels[61].material = 2;
        frame.pixels[59].film = false;
        let result = filter(&frame, &rgb);
        assert_eq!(result[60], rgb[60]);
        assert_eq!(result[59], rgb[59]);
        assert_eq!(result[61], rgb[61]);
    }

    #[test]
    fn leaves_an_isolated_glint_in_place() {
        let frame = surface();
        let mut rgb = vec![Vec3::splat(0.01); 121];
        rgb[60] = Vec3::splat(9.);
        let result = filter(&frame, &rgb);
        assert_eq!(result[60], rgb[60]);
        assert!((result[59] - rgb[59]).abs().max_element() < 1e-5);
    }
}
