//! Twilight panorama, practical light and ceramic support for the final shot.
use super::look::softbox;
use glam::{DMat4, DVec3, Vec2, Vec3};
use athena_prism::{Material, geometry::solids, raytracing::path::Rectangle};
use athena::Bridge;

pub(super) const TABLE_Z: f64 = -0.31;

fn band(distance: f32, width: f32) -> f32 {
    (-(distance / width).powi(2)).exp()
}

// Evaluate in world space so parallax comes from the set and camera,
// while the far hills, cloud layers and sky stay at infinity.
pub(super) fn sky(dir: Vec3, _: Vec3) -> Vec3 {
    let x = dir.x;
    let z = dir.z;
    let ridge = -0.135 + 0.007 * (14. * x).sin() + 0.003 * (41. * x + 0.7).cos();
    let haze = ((z - ridge) * 84. + 0.5).clamp(0., 1.);
    let horizon = z + 0.099;
    let blue = Vec3::new(0.012, 0.024, 0.064);
    let violet = Vec3::new(0.038, 0.04, 0.084);
    let mut sky = blue.lerp(violet, band(horizon - 0.046, 0.14));
    let sun = band(x - 0.18, 0.31) * dir.y.max(0.);
    sky += Vec3::new(0.11, 0.032, 0.007) * band(horizon, 0.041) * (0.22 + sun);
    let cloud = horizon - 0.022 + 0.005 * (9. * x).sin() + 0.002 * (32. * x).cos();
    sky *= 1. - 0.28 * band(cloud, 0.012) - 0.12 * band(cloud - 0.03, 0.009);
    let hills = Vec3::new(0.013, 0.024, 0.048) + Vec3::new(0.011, 0.011, 0.018) * band(z - ridge, 0.045);
    hills.lerp(sky, haze)
}

pub(super) fn radiance(seconds: f64) -> [f32; 3] {
    // Ease up as the slit opens. Subpixel gaps should not reveal a
    // full-strength emitter a frame before the rim can be resolved.
    let t = ((seconds - 0.48) / 0.24).clamp(0., 1.) as f32;
    let power = 0.018 + 0.982 * t * t * (3. - 2. * t);
    (Vec3::new(5.4, 1.66, 0.31) * power).to_array()
}

pub(super) fn lights(key: f32, fill: f32, softness: f32) -> Vec<Rectangle> {
    let egg = DVec3::Z * 0.45;
    vec![
        softbox(
            egg,
            Vec3::new(4.8, 1.5, 0.77),
            Vec2::new(1.26, 0.44) * softness,
            Vec3::new(5.6, 1.95, 0.72) * key,
        ),
        softbox(egg, Vec3::new(-2.6, -3.4, 2.4), Vec2::new(2.5, 3.2), Vec3::new(4.25, 6.7, 10.2) * fill),
        softbox(
            egg,
            Vec3::new(-3.7, 0.87, 1.22),
            Vec2::new(1.2, 2.5),
            Vec3::new(1.36, 2.55, 4.53) * fill,
        ),
    ]
}

pub(super) fn furnish(bridge: &mut Bridge) -> (athena_prism::NodeId, athena_prism::NodeId) {
    let floor = TABLE_Z as f32;
    let table =
        solids::lathe(&[(0., -0.44), (5., -0.44), (5., floor - 0.016), (4.98, floor), (0., floor)], 160);
    let table_id = bridge.add_static(
        "walnut table",
        table,
        DMat4::from_translation(-DVec3::Y * 3.38),
        Material {
            metallic: 0.,
            roughness: 0.32,
            ..Material::paint([109, 82, 76])
        },
    );
    let mut profile = vec![
        (0., floor),
        (0.205, floor),
        (0.215, floor + 0.008),
        (0.211, -0.286),
        (0.19, -0.276),
        (0.115, -0.248),
        (0.081, -0.214),
        (0.079, -0.183),
        (0.092, -0.153),
        (0.138, -0.124),
    ];
    for i in 1..=100 {
        let t = i as f32 / 100.;
        let r = 0.138 + 0.198 * (1. - (1. - t).powi(3)) + 0.0014 * (47. * t).sin();
        profile.push((r, -0.124 + 0.297 * t));
    }
    // The inner lip supports the ellipsoid at z = 0.18.
    let seat = 0.383 * (1. + 0.105 * 0.31 / 0.49) * (1. - (0.31_f32 / 0.49).powi(2)).sqrt();
    profile.extend([
        (0.338, 0.18),
        (0.334, 0.188),
        (0.326, 0.19),
        (seat, 0.18),
        (0.297, 0.145),
        (0.257, 0.093),
        (0.202, 0.035),
        (0.14, -0.008),
        (0.08, -0.035),
        (0., -0.042),
    ]);
    let cup_id = bridge.add_static(
        "porcelain egg cup",
        solids::lathe(&profile, 144),
        DMat4::IDENTITY,
        Material {
            metallic: 0.,
            roughness: 0.23,
            ..Material::paint([194, 203, 207])
        },
    );
    (table_id, cup_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offline::{bridge::Stage, cache::Sample};
    use crate::shots::Shot;

    #[test]
    fn twilight_uses_the_cup_and_lower_landing_plane() {
        let mut stage = Stage::studio(7, false);
        assert!(stage.install_dawn().is_err());
        stage.install_fracture();
        stage.install_dawn().unwrap();
        let mut shot = Shot::new(7);
        for time in [0., 0.5, 1.7, 2., 2.4, 3.9] {
            let input = Sample::capture(&mut shot, time, &[]).unwrap();
            let (scene, _) = stage.publish(&input).unwrap();
            assert!(!scene.node(stage.backdrop).visible);
            let mut contacts = 0;
            let mut cup = false;
            let mut table = false;
            for draw in scene.draws() {
                let name = scene.node(draw.id).name.as_str();
                if !matches!(name, "shell exterior" | "porcelain egg cup" | "walnut table") {
                    continue;
                }
                let mut low = f64::INFINITY;
                let mut high = f64::NEG_INFINITY;
                for v in scene.meshes()[draw.mesh.index()].vertices() {
                    let p = draw.transform.transform_point3(Vec3::from(v.position).as_dvec3());
                    low = low.min(p.z);
                    high = high.max(p.z);
                }
                if name == "porcelain egg cup" {
                    cup = (low - TABLE_Z).abs() < 1e-6;
                } else if name == "walnut table" {
                    table = (high - TABLE_Z).abs() < 1e-6;
                } else {
                    assert!(low >= TABLE_Z - 1e-6);
                    if (low - TABLE_Z).abs() < 1e-6 {
                        contacts += 1;
                    }
                }
            }
            assert!(cup && table);
            assert_eq!(contacts, usize::from(time >= 2.4));
        }
    }

    #[test]
    fn horizon_is_finite_and_opening_light_has_no_step() {
        let mut previous = 0.;
        for i in 0..=100 {
            let direction = Vec3::new(0.12, 1., (i as f32 - 50.) / 100.).normalize();
            let value = sky(direction, Vec3::ONE);
            assert!(value.is_finite() && value.min_element() >= 0.);
            let red = radiance(i as f64 / 100.)[0];
            assert!(red >= previous && red - previous < 0.35);
            previous = red;
        }
    }
}
