//! Presentation only. Every moving object comes from an Impulse snapshot.
use crate::simulation::Shot;
use glam::{DMat4, DVec3, Vec2};
use athena_prism::{AntiAliasing, Camera, Material, View, animation::ease, geometry::solids};
use athena::{Bridge, bead};

const TEAL: [u8; 3] = [9, 78, 85];
const SLATE: [u8; 3] = [19, 36, 46];
const BRASS: [u8; 3] = [225, 158, 78];

fn gold() -> Material {
    Material {
        roughness: 0.31,
        metallic: 0.78,
        ..Material::paint([254, 149, 44])
    }
}

fn disc(stage: &mut Bridge, r: f32, h: f32, z: f64, paint: Material) {
    let mesh = solids::extrude(&solids::circle(r, 192), &[], h, true);
    stage.add_static("Plinth", mesh, DMat4::from_translation(z * DVec3::Z), paint);
}

fn base(stage: &mut Bridge) {
    disc(stage, 0.435, 0.055, -0.032, Material::paint([10, 72, 78]));
    disc(stage, 0.436, 0.003, -0.013, Material::metal(BRASS));
    disc(
        stage,
        0.429,
        0.005,
        -0.0025,
        Material {
            roughness: 0.87,
            metallic: 0.04,
            ..Material::paint([8, 47, 52])
        },
    );
    for (r, w) in [(0.207, 0.001), (0.214, 0.002), (0.39, 0.0015), (0.42, 0.004)] {
        stage.add_static(
            "Inlaid brass",
            solids::ring(r - w, r, 0.0007),
            DMat4::IDENTITY,
            Material::metal(BRASS),
        );
    }
}

fn mount(stage: &mut Bridge) {
    let center = DVec3::new(0.6, 0.6, 0.48);
    let half = Vec2::splat(0.357);
    for (width, z, h, color) in
        [(0.026, -0.021, 0.04, SLATE), (0.027, 0.0, 0.005, BRASS), (0.027, -0.036, 0.003, BRASS)]
    {
        let outer = solids::rounded_rect(half + width, width + 0.004);
        let inner = solids::rounded_rect(half, 0.004);
        let mesh = solids::extrude(&outer, &[inner], h, false);
        let material = if color == BRASS {
            Material::metal(color)
        } else {
            Material::paint(color)
        };
        stage.add_static("Frame", mesh, DMat4::from_translation(center + z * DVec3::Z), material);
    }
    for x in [-0.366, 0.366] {
        for y in [-0.366, 0.366] {
            let axis = DVec3::new(x, y, 0.0);
            let leg = solids::extrude(&solids::circle(0.012, 32), &[], 0.45, true);
            stage.add_static(
                "Post",
                leg,
                DMat4::from_translation(center + axis - DVec3::Z * 0.255),
                Material::metal(BRASS),
            );
        }
    }
}

pub fn stage(shot: Shot) -> Bridge {
    let mut stage = Bridge::default();
    match shot {
        Shot::Bounce => {
            base(&mut stage);
            stage.add_surface("Elastic gold", gold());
        }
        Shot::Spill => {
            mount(&mut stage);
            stage.add_surface(
                "Satin",
                Material {
                    roughness: 0.77,
                    ..Material::paint(TEAL)
                },
            );
            stage.add_surface("Liquid gold", gold());
            stage.add_group("Droplets", bead(), gold());
        }
        Shot::Break => {
            stage.add_group("Striker", solids::sphere(1.0), gold());
            stage.add_group("Aureole", bead(), Material::metal(BRASS));
            stage.add_group("Porcelain", bead(), Material::paint([247, 232, 195]));
            stage.add_group("Enamel", bead(), Material::paint(TEAL));
        }
    }
    stage
}

pub fn view(shot: Shot, u: f64, sample: &athena_impulse::core::snapshot::Snapshot) -> View {
    let t = ease(u);
    let (target, radius, azimuth, elevation) = match shot {
        Shot::Bounce => {
            let points = &sample.surfaces[0].points;
            let center = points.iter().copied().sum::<DVec3>() / points.len() as f64;
            let rise = ease((center.z - 0.115) / 0.28);
            (DVec3::Z * (0.145 + 0.12 * rise), 0.252 + 0.093 * rise, -1.10 + 0.51 * t, 0.32 + 0.13 * t)
        }
        Shot::Spill => (
            DVec3::new(0.6, 0.6, 0.558 - 0.078 * ease(u * 3.0)),
            0.389 + 0.048 * t + 0.107 * ease((u - 0.67) / 0.33),
            -1.06 - 0.81 * t,
            0.27 + 0.53 * t,
        ),
        Shot::Break => (DVec3::Y * (0.135 * t), 0.287 + 0.105 * t, -0.72 - 0.34 * t, 0.18 + 0.18 * t),
    };
    let mut view = View::new(Camera {
        target,
        radius,
        azimuth,
        elevation,
        zoom: 1.0,
        perspective: true,
    });
    view.aa = AntiAliasing::Msaa4;
    view.ao = false;
    view.shadows = true;
    view.key = [-0.56, -0.54, 0.91];
    view.exposure = 0.78;
    view.background = [10, 23, 34];
    view
}
