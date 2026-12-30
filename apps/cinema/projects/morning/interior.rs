//! World-space radiance for the back of the soap-film studio.
//! Distances are on a unit-depth image plane. Edge widths approximate
//! defocus on the different planes of the set, before environment sampling.
use glam::{Vec2, Vec3};

fn ramp(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn band(x: f32, half: f32, blur: f32) -> f32 {
    ramp(0.5 + (half - x.abs()) / blur)
}

fn spot(x: f32, z: f32) -> f32 {
    (-x * x - z * z).exp()
}

fn cupboard(x: f32, z: f32) -> Vec3 {
    let sunlight = spot((x + 0.21 - 0.36 * z) / 0.17, (z - 0.06) / 0.31);
    let mut base = Vec3::new(0.019, 0.033, 0.028)
        + Vec3::new(0.037, 0.039, 0.032) * sunlight;
    // Side light grazes the inset panels and catches the bevels.
    let shaft = band(x - 0.58 * z + 0.155, 0.079, 0.15);
    let mottle = (72. * x + 1.3 * (19. * z).sin()).sin() * (43. * z + 21. * x).sin();
    base *= 0.84 + 0.28 * shaft + 0.036 * mottle;
    for edge in [-0.30, -0.165, 0.199, 0.39] {
        base *= 1. - 0.43 * band(x - edge, 0.005, 0.019);
        base *= 1. + 0.41 * band(x - edge - 0.009, 0.003, 0.015);
    }
    let recess = band(x + 0.4, 0.57, 0.024);
    base *= 1. - 0.53 * recess * band(z - 0.066, 0.012, 0.018);
    base *= 1. - 0.38 * recess * band(z - 0.032, 0.004, 0.011);
    base *= 1. + 0.19 * recess * band(z - 0.022, 0.004, 0.011);
    let rear = Vec3::new(0.014, 0.012, 0.009)
        + Vec3::new(0.035, 0.044, 0.043) * sunlight;
    base.lerp(rear, ramp((z - 0.093) / 0.02) * recess)
}

fn shelf(mut color: Vec3, x: f32, z: f32) -> Vec3 {
    // A brushed metal canister with a narrow rim and a broad window catchlight.
    let steel = x + 0.229 - 0.055 * (z - 0.16);
    let silhouette = band(steel, 0.063, 0.032) * band(z - 0.182, 0.079, 0.019);
    let shine = spot((steel + 0.021) / 0.014, (z - 0.195) / 0.085);
    let body = Vec3::new(0.081, 0.088, 0.089) * (0.85 - 7. * steel).max(0.2)
        + Vec3::new(0.21, 0.235, 0.26) * shine;
    color = color.lerp(body, silhouette);
    color *= 1. - 0.45 * silhouette * band(z - 0.132, 0.005, 0.016);

    let cup = x + 0.052;
    let handle = Vec2::new((cup - 0.036) / 0.019, (z - 0.143) / 0.023);
    let loop_mask = band(handle.length() - 1., 0.24, 0.78);
    color = color.lerp(Vec3::new(0.047, 0.074, 0.091), loop_mask);
    let glaze = Vec3::new(0.022, 0.052, 0.068)
        + Vec3::new(0.195, 0.216, 0.242) * spot((cup + 0.017) / 0.013, (z - 0.15) / 0.041);
    let ceramic = band(cup, 0.034 + 0.075 * (z - 0.143), 0.019)
        * band(z - 0.143, 0.037, 0.018);
    color = color.lerp(glaze, ceramic);
    color += Vec3::splat(0.057) * ceramic * band(z - 0.177, 0.004, 0.011);

    let fruit = Vec2::new((x - 0.105) / 0.032, (z - 0.128) / 0.03);
    let amber = Vec3::new(0.075, 0.034, 0.016)
        + Vec3::new(0.38, 0.245, 0.166) * spot(fruit.x + 0.53, fruit.y - 0.45);
    color *= 1. - 0.72 * spot(fruit.x - 0.55, (fruit.y + 0.67) * 2.2);
    color = color.lerp(amber, ramp((1.19 - fruit.length()) / 0.52));

    let lip = band(z - 0.088, 0.021, 0.013) * band(x + 0.40, 0.57, 0.017);
    let light = 0.6 + 0.65 * spot((x + 0.175) / 0.21, 0.)
        + 1.3 * band(z - 0.106, 0.004, 0.012);
    let wood = Vec3::new(0.042, 0.025, 0.012) * light * (1. + 0.2 * (270. * z).sin());
    let grain = 1. + 0.07 * (457. * z + (29. * x).sin()).cos();
    let contact = 1. - 0.49 * spot((cup - 0.018) / 0.052, (z - 0.108) / 0.008)
        - 0.55 * spot((steel - 0.037) / 0.073, (z - 0.108) / 0.009)
        - 0.45 * spot((x - 0.134) / 0.039, (z - 0.109) / 0.011);
    color.lerp(wood * grain * contact, lip)
}

fn tabletop(x: f32, z: f32) -> Vec3 {
    // Bow the grain around two knots. A diagonal window shadow crosses
    // the boards continuously in both transmitted and reflected views.
    let knot = spot((x + 0.12) / 0.095, (z + 0.195) / 0.019)
        - 0.64 * spot((x - 0.22) / 0.075, (z + 0.154) / 0.012);
    let layer = z + 0.009 * knot + 0.0017 * (17. * x + 26. * z).sin();
    let rings = (613. * layer + 1.25 * (177. * layer).sin()).cos();
    let grain = 0.97 + 0.12 * (371. * layer - 7. * x).sin()
        - 0.28 * rings.max(0.).powi(2) - 0.25 * knot.abs();
    let joint = band(z + 0.182 - 0.019 * x, 0.0018, 0.005);
    let sun = 1. - 0.70 * band(x + 1.87 * z + 0.133, 0.051, 0.052)
        - 0.25 * band(x + 1.87 * z + 0.60, 0.045, 0.067);
    let light = 0.53 + 0.55 * spot((x + 0.076) / 0.36, (z + 0.14) / 0.07);
    Vec3::new(0.63, 0.405, 0.245) * grain * (1. - 0.66 * joint) * sun * light
}

pub(super) fn radiance(dir: Vec3) -> Vec3 {
    let depth = dir.y.max(0.29);
    let x = dir.x / depth;
    let z = dir.z / depth - 0.067 * x;
    if dir.z <= -0.54 {
        return Vec3::ZERO;
    }
    let back = cupboard(x, z);
    if z > 0.05 {
        return shelf(back, x, z);
    }
    let top = ramp((-z - 0.147) / 0.006);
    let light = ramp((dir.z + 0.54) / 0.28);
    back.lerp(tabletop(x, z) * light, top)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_has_finite_radiance_and_a_shadow_on_the_boards() {
        for y in -70..70 {
            for x in -100..100 {
                let dir = Vec3::new(x as f32 * 0.01, 1., y as f32 * 0.01).normalize();
                let rgb = radiance(dir);
                assert!(rgb.is_finite() && rgb.min_element() >= 0.);
            }
        }
        assert!(tabletop(0.167, -0.16).x < 0.6 * tabletop(-0.05, -0.16).x);
    }
}
