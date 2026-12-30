//! Lighting and geometry for reproducible path tracing studies.
use super::demo::{self, Model};
use crate::{
    Camera, Material, Scene,
    geometry::{Surface, solids},
    raytracing::path::{Bsdf, Environment, Lighting, Rectangle},
};
use anyhow::Result;
use glam::{DMat4, DVec3, Vec2, Vec3};
use std::f64::consts::FRAC_PI_2;

fn quad(scene: &mut Scene, points: [Vec3; 4], color: [u8; 3]) {
    let mut surface = Surface::default();
    surface.flat(points);
    let mesh = scene.add_mesh(surface.finish());
    let material = Material {
        metallic: 0.,
        roughness: 0.52,
        ..Material::paint(color)
    };
    scene.add("Panel", Some(mesh), None, DMat4::IDENTITY, material);
}

pub fn cornell() -> (Model, Lighting) {
    let mut scene = Scene::default();
    let white = [214, 212, 204];
    let a = Vec3::new(-1., -1., 0.);
    let b = Vec3::new(1., -1., 0.);
    let c = Vec3::new(1., 1., 0.);
    let d = Vec3::new(-1., 1., 0.);
    let z = Vec3::Z * 2.;
    quad(&mut scene, [a, b, c, d], white);
    quad(&mut scene, [a + z, d + z, c + z, b + z], white);
    quad(&mut scene, [d, c, c + z, d + z], white);
    quad(&mut scene, [a, d, d + z, a + z], [193, 44, 35]);
    quad(&mut scene, [b, b + z, c + z, c], [55, 155, 66]);
    for (x, y, h, angle) in [(-0.38, 0.26, 1.21, 0.31), (0.37, -0.31, 0.61, -0.29)] {
        let boundary = [
            Vec2::new(-0.30, -0.30),
            Vec2::new(0.30, -0.30),
            Vec2::new(0.30, 0.30),
            Vec2::new(-0.30, 0.30),
        ];
        let mesh = scene.add_mesh(solids::extrude(&boundary, &[], h as f32, false));
        let pose = DMat4::from_translation(DVec3::new(x, y, h * 0.5)) * DMat4::from_rotation_z(angle);
        scene.add("Block", Some(mesh), None, pose, Material::paint(white));
    }
    let mut lighting = Lighting::default();
    for draw in scene.draws() {
        lighting.materials.insert(draw.id, Bsdf::Lambert);
    }
    lighting.lights.push(Rectangle {
        center: DVec3::new(0., -0.05, 1.985),
        u: Vec3::X * 0.62,
        v: -Vec3::Y * 0.56,
        radiance: Vec3::new(15., 14.4, 13.4),
    });
    let mut model = Model::new(scene);
    model.view.camera = Camera {
        target: DVec3::Z,
        radius: 1.23,
        azimuth: -FRAC_PI_2,
        elevation: 0.,
        zoom: 0.952,
        perspective: true,
    };
    (model, lighting)
}

/// An original lat-long HDR studio map with warm and cool overhead strips.
/// The example can also load a Radiance .hdr file instead of this map.
pub fn studio_map() -> Result<Environment> {
    let mut pixels = Vec::new();
    for y in 0..128 {
        for x in 0..256 {
            let mut c = Vec3::new(0.16, 0.19, 0.26);
            if y < 48 {
                c *= 1.7;
            } else if y > 73 {
                c *= 0.22;
            }
            if (17..51).contains(&y) && (25..39).contains(&x) {
                c = Vec3::new(11., 14., 19.);
            }
            if (30..57).contains(&y) && (80..115).contains(&x) {
                c = Vec3::new(5.6, 5.1, 4.5);
            }
            if (8..17).contains(&y) && (150..220).contains(&x) {
                c = Vec3::splat(8.);
            }
            pixels.push(c.to_array());
        }
    }
    Environment::new([256, 128], pixels)
}

pub fn studio() -> Result<Lighting> {
    Ok(Lighting {
        environment: studio_map()?,
        lights: vec![
            Rectangle {
                center: DVec3::new(-2.5, -2., 3.6),
                u: Vec3::X * 2.3,
                v: -Vec3::Y * 1.4,
                radiance: Vec3::new(8., 7.5, 7.),
            },
            Rectangle {
                center: DVec3::new(3.6, 0., 2.2),
                u: Vec3::Z * 3.,
                v: Vec3::Y * 0.85,
                radiance: Vec3::new(5., 6., 8.),
            },
        ],
        ..Default::default()
    })
}

fn floor(scene: &mut Scene, z: f32) {
    quad(
        scene,
        [
            Vec3::new(-40., -40., z),
            Vec3::new(40., -40., z),
            Vec3::new(40., 40., z),
            Vec3::new(-40., 40., z),
        ],
        [51, 59, 73],
    );
}

pub fn laboratory() -> Result<(Model, Lighting)> {
    let mut scene = Scene::default();
    let mut lighting = studio()?;
    floor(&mut scene, 0.);
    let mesh = scene.add_mesh(solids::sphere(0.49));
    for (i, (name, color, metallic, roughness)) in [
        ("Copper", [251, 167, 124], 1., 0.14),
        ("Ceramic", [18, 164, 151], 0., 0.24),
        ("Glass", [255; 3], 0., 0.04),
        ("Brass", [244, 187, 96], 1., 0.39),
        ("Porcelain", [232, 221, 205], 0., 0.6),
    ]
    .into_iter()
    .enumerate()
    {
        let material = Material {
            metallic,
            roughness,
            ..Material::paint(color)
        };
        let pose = DMat4::from_translation(DVec3::new((i as f64 - 2.) * 1.13, 0., 0.49));
        let id = scene.add(name, Some(mesh), None, pose, material);
        if name == "Glass" {
            lighting.materials.insert(
                id,
                Bsdf::Glass {
                    ior: 1.52,
                },
            );
        }
    }
    let mut model = Model::new(scene);
    model.view.camera = Camera {
        target: DVec3::new(0., 0., 0.48),
        radius: 2.55,
        azimuth: -FRAC_PI_2,
        elevation: 0.30,
        zoom: 1.65,
        perspective: true,
    };
    Ok((model, lighting))
}

pub fn product() -> Result<(Model, Lighting)> {
    let mut model = demo::build("bearing")?;
    floor(&mut model.scene, -0.466);
    model.view.camera = Camera {
        target: DVec3::new(0., 0., -0.14),
        radius: 1.8,
        azimuth: -1.15,
        elevation: 0.63,
        zoom: 1.11,
        perspective: true,
    };
    Ok((model, studio()?))
}

/// A sealed glass sphere with a water core and trapped air. A contrasting
/// amber sphere and floor stripes make refraction and attenuation visible.
pub fn glass() -> Result<(Model, Lighting)> {
    let mut scene = Scene::default();
    let mut lighting = studio()?;
    floor(&mut scene, 0.);
    for i in -5..=5 {
        let x = i as f32 * 0.38;
        let stripe = Vec3::new(x, -4., 0.0003);
        let width = Vec3::X * 0.022;
        let length = Vec3::new(-1.4, 12., 0.);
        quad(
            &mut scene,
            [stripe, stripe + width, stripe + width + length, stripe + length],
            [198, 169, 115],
        );
    }
    let sphere = scene.add_mesh(solids::sphere(1.));
    let center = DVec3::new(-0.38, 0.1, 0.69);
    for (name, p, r, ior, absorption) in [
        ("Borosilicate", center, 0.69, 1.47, [0.06, 0.015, 0.01]),
        ("Water", center, 0.63, 1.333, [1.52, 0.24, 0.09]),
        ("Bubble", center + DVec3::new(0.11, -0.08, 0.31), 0.205, 1., [0.; 3]),
        ("Amber", DVec3::new(0.67, -0.12, 0.345), 0.345, 1.52, [0.19, 1.54, 5.8]),
    ] {
        let transform = DMat4::from_translation(p) * DMat4::from_scale(DVec3::splat(r));
        let id = scene.add(name, Some(sphere), None, transform, Material::paint([255; 3]));
        lighting.materials.insert(
            id,
            Bsdf::Medium {
                ior,
                absorption,
            },
        );
    }
    let mut model = Model::new(scene);
    model.view.camera = Camera {
        target: DVec3::new(-0.02, 0., 0.62),
        radius: 1.27,
        azimuth: -1.34,
        elevation: 0.32,
        zoom: 1.37,
        perspective: true,
    };
    Ok((model, lighting))
}

/// Focused transmission from an overhead softbox onto a diffuse floor.
pub fn caustic() -> (Model, Lighting, (DVec3, f32)) {
    let mut scene = Scene::default();
    let mut lighting = Lighting::default();
    floor(&mut scene, 0.);
    let plane = scene.draws()[0].id;
    scene.node_mut(plane).material = Material::paint([114, 142, 158]);
    lighting.materials.insert(plane, Bsdf::Lambert);
    let center = DVec3::new(0., 0., 0.98);
    let radius = 0.45;
    let sphere = scene.add_mesh(solids::sphere(radius));
    let glass = scene.add(
        "Lens",
        Some(sphere),
        None,
        DMat4::from_translation(center),
        Material::paint([255; 3]),
    );
    lighting.materials.insert(
        glass,
        Bsdf::Medium {
            ior: 1.50,
            absorption: [0.10, 0.42, 1.85],
        },
    );
    lighting.lights.push(Rectangle {
        center: DVec3::new(-0.8, 0.2, 4.),
        u: Vec3::X * 0.72,
        v: -Vec3::Y * 0.72,
        radiance: Vec3::new(55., 52., 48.),
    });
    let mut model = Model::new(scene);
    model.view.camera = Camera {
        target: DVec3::new(0.08, 0., 0.55),
        radius: 1.18,
        azimuth: -1.25,
        elevation: 0.54,
        zoom: 1.45,
        perspective: true,
    };
    (model, lighting, (center, radius))
}
