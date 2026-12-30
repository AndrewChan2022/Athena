//! Daylight for cached tabletop shots. Window and lights share room coordinates.
use super::*;

impl Kitchen {
    pub(in super::super) fn tabletop(
        &self,
        frame: &mut SceneSample,
        gain: f32,
        fill: f32,
        softness: f32,
    ) {
        // The lens model uses metres, the physical set uses 5 cm per unit.
        if let Some(lens) = &mut frame.lens {
            lens.f_number *= super::super::soap::METRES as f32;
        }
        self.add_to(&mut frame.scene, &mut frame.lighting);
        frame.lighting.environment = Environment::default();
        frame.lighting.lights = daylight(gain, fill, softness);
    }
}

fn daylight(gain: f32, fill: f32, softness: f32) -> Vec<Rectangle> {
    // The beam crosses the upper rear pane. Spread the source about
    // its centre at constant emitted power as the penumbra changes.
    let mut lights = vec![
        Rectangle {
            center: DVec3::new(-11.2, -4.15, 7.35),
            u: Vec3::Y * (0.86 * softness),
            v: Vec3::Z * (0.81 * softness),
            radiance: Vec3::new(578., 528., 467.) * (gain / softness.powi(2)),
        },
        Rectangle {
            center: DVec3::new(-12.2, -6.48, 4.66),
            u: Vec3::Y * 8.24,
            v: Vec3::Z * 10.4,
            radiance: Vec3::new(2., 2.8, 4.3) * fill,
        },
        // A large overhead bounce from camera right opens up the steel
        // reflections and carries soft light into the rear of the room.
        Rectangle {
            center: DVec3::new(4.3, -2.4, 10.8),
            u: Vec3::X * 7.5,
            v: -Vec3::Y * 6.5,
            radiance: Vec3::new(1.12, 1.3, 1.59) * fill,
        },
        // Raking return along the cabinets, outside the camera frustum.
        Rectangle {
            center: DVec3::new(-5.4, 3.6, 4.2),
            u: Vec3::new(-2.6, 3.2, 0.),
            v: Vec3::new(0.8, 0.65, 3.6),
            radiance: Vec3::new(12., 13.8, 16.1) * fill,
        },
    ];
    let spin = DMat4::from_rotation_z(YAW);
    for light in &mut lights {
        light.center = spin.transform_point3(light.center);
        light.u = spin.transform_vector3(light.u.as_dvec3()).as_vec3();
        light.v = spin.transform_vector3(light.v.as_dvec3()).as_vec3();
    }
    lights
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_beam_clears_the_sash_and_sky() {
        let lights = daylight(1., 1., 1.);
        let undo = DMat4::from_rotation_z(-YAW);
        let key = &lights[0];
        let sky = &lights[1];
        let source = undo.transform_point3(key.center);
        assert!(undo.transform_point3(sky.center).x < source.x);
        assert!(source.x < -10.4);
        for u in [-0.5, 0.5] {
            for v in [-0.5, 0.5] {
                let corner = key.center + (key.u * u + key.v * v).as_dvec3();
                let local = undo.transform_point3(corner);
                let pane = local * (-10.08 / local.x);
                assert!((-5.28..-2.05).contains(&pane.y));
                assert!((5.35..8.05).contains(&pane.z));
            }
        }
    }

    #[test]
    fn softness_preserves_flux_and_fill_is_independent() {
        let base = daylight(1., 1., 1.);
        let changed = daylight(2., 0.5, 3.);
        for (i, (a, b)) in base.iter().zip(&changed).enumerate() {
            let normal = a.u.cross(a.v);
            assert!(normal.as_dvec3().dot(-a.center) > 0.);
            assert!(a.u.dot(a.v).abs() < 1e-5);
            assert_eq!(a.center, b.center);
            let multiplier = if i == 0 {
                2.
            } else {
                0.5
            };
            let expected = a.radiance * normal.length() * multiplier;
            let actual = b.radiance * b.u.cross(b.v).length();
            assert!(expected.abs_diff_eq(actual, 0.001));
        }
    }

    #[test]
    fn oak_tops_follow_the_cache_contact_plane() {
        let room = Kitchen::new(Viewpoint::Tabletop);
        let mut count = 0;
        for part in room.parts.iter().filter(|p| p.name == "oak plank") {
            let top = part
                .mesh
                .vertices()
                .iter()
                .map(|vertex| {
                    let local = Vec3::from(vertex.position).as_dvec3();
                    part.pose.transform_point3(local).z
                })
                .fold(f64::NEG_INFINITY, f64::max);
            assert!(top.abs() < 1e-6);
            assert!(matches!(
                part.optics,
                Some(Bsdf::Oak {
                    transported: false
                })
            ));
            count += 1;
        }
        assert_eq!(count, 6);
    }
}
