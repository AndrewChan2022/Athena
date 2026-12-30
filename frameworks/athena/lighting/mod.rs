//! Reusable studio lighting for offline shots.

use anyhow::Result;
use glam::{DVec3, Vec3};
use athena_prism::raytracing::path::{Environment, Lighting, Rectangle};

pub fn studio() -> Result<Lighting> {
    Ok(Lighting {
        environment: Environment::new([1, 1], vec![[0.13, 0.16, 0.23]])?,
        lights: vec![
            Rectangle {
                center: DVec3::new(-2.8, -2.1, 4.6),
                u: Vec3::new(2.5, 0., 1.8),
                v: Vec3::new(0.72, -2., -1.),
                radiance: Vec3::new(13., 10.8, 8.9),
            },
            Rectangle {
                center: DVec3::new(1.5, 2.2, 5.2),
                u: Vec3::X * 3.6,
                v: -Vec3::Y * 1.1,
                radiance: Vec3::new(12., 16., 23.),
            },
            Rectangle {
                center: DVec3::new(4.9, -2.2, 2.3),
                u: Vec3::Z * 3.5,
                v: Vec3::Y * 1.4,
                radiance: Vec3::new(6., 7., 9.),
            },
        ],
        ..Default::default()
    })
}
