use super::demo::{Model, Motion};
use anyhow::Result;
use glam::{DMat4, DVec3, Vec2, Vec3};
use crate::{
    Material, Mesh, NodeId, Scene,
    geometry::{section::clip, solids::*},
    scene::MeshId,
};
use std::f64::consts::TAU;

const STEEL: Material = Material {
    color: [162, 183, 201],
    roughness: 0.24,
    metallic: 0.86,
    opacity: 1.,
    unlit: false,
};
const DARK: Material = Material {
    color: [56, 71, 94],
    roughness: 0.26,
    metallic: 0.76,
    opacity: 1.,
    unlit: false,
};
const BRASS: Material = Material {
    color: [235, 156, 57],
    roughness: 0.27,
    metallic: 0.72,
    opacity: 1.,
    unlit: false,
};
const TEAL: Material = Material {
    color: [29, 115, 134],
    roughness: 0.32,
    metallic: 0.46,
    opacity: 1.,
    unlit: false,
};

fn cad_model(scene: Scene) -> Model {
    let mut model = Model::new(scene);
    model.view.lines.mode = crate::LineMode::Features;
    model
}

fn put(scene: &mut Scene, name: &str, mesh: Mesh, z: f64, material: Material) -> NodeId {
    let m = scene.add_mesh(mesh);
    scene.add(name, Some(m), None, DMat4::from_translation(DVec3::Z * z), material)
}

fn place(
    scene: &mut Scene,
    name: &str,
    mesh: MeshId,
    parent: Option<NodeId>,
    p: DVec3,
    material: Material,
) -> NodeId {
    scene.add(name, Some(mesh), parent, DMat4::from_translation(p), material)
}

fn radial(i: usize, n: usize, r: f64, z: f64) -> DVec3 {
    let a = TAU * (i as f64 + 0.5) / n as f64;
    DVec3::new(a.cos() * r, a.sin() * r, z)
}

pub fn coupling(exploded: bool) -> Model {
    let mut s = Scene::default();
    let mut travel = vec![];
    let part = s.add_mesh(flange());
    let upper = place(&mut s, "Upper flange", part, None, DVec3::Z * 0.18, TEAL);
    let lower = place(&mut s, "Lower flange", part, None, -DVec3::Z * 0.18, DARK);
    travel.extend([(upper, 0.40), (lower, -0.40)]);
    let gasket = put(&mut s, "Copper gasket", ring(0.56, 1.09, 0.055), 0., BRASS);
    travel.push((gasket, 0.));
    let neck = put(
        &mut s,
        "Upper journal",
        lathe(
            &[
                (0.54, -0.27),
                (0.95, -0.27),
                (0.95, -0.20),
                (0.77, -0.12),
                (0.77, 0.15),
                (0.735, 0.2),
                (0.705, 0.2),
                (0.705, 0.27),
                (0.54, 0.27),
            ],
            112,
        ),
        0.60,
        STEEL,
    );
    travel.push((neck, 0.69));
    let base = put(&mut s, "Drive collar", ring(0.54, 0.82, 0.4), -0.53, STEEL);
    travel.push((base, -0.69));
    let lip = put(&mut s, "Retaining ring", ring(0.54, 0.745, 0.055), 0.8975, BRASS);
    travel.push((lip, 0.82));
    let socket = |n| {
        extrude(&circle(0.157, n), &[circle(0.087, 6)], 0.13, true)
    };
    let bolt = s.add_mesh(socket(40).curved(0.157, 40, 320, socket));
    let spacing = s.add_mesh(ring(0.12, 0.195, 0.038));
    let shaft = |n| {
        extrude(&circle(0.123, n), &[], 0.72, true)
    };
    let insert = s.add_mesh(shaft(36).curved(0.123, 36, 288, shaft));
    let nut = s.add_mesh(extrude(&circle(0.18, 6), &[circle(0.115, 32)], 0.16, false));
    for i in 0..8 {
        let p = DMat4::from_translation(DVec3::new(
            1.19 * (TAU * i as f64 / 8.).cos(),
            1.19 * (TAU * i as f64 / 8.).sin(),
            0.,
        ));
        let group = s.add(format!("Fastener {}", i + 1), None, None, p, DARK);
        place(&mut s, "Socket head", bolt, Some(group), DVec3::Z * 0.433, DARK);
        place(&mut s, "Bolt shank", insert, Some(group), DVec3::Z * 0.008, DARK);
        let washer =
            s.add("Washer", Some(spacing), None, p * DMat4::from_translation(DVec3::Z * 0.349), STEEL);
        let fastener =
            s.add("Hex nut", Some(nut), None, p * DMat4::from_translation(-DVec3::Z * 0.41), STEEL);
        travel.extend([(group, 1.43), (washer, 0.57), (fastener, -0.75)]);
    }
    let mut model = cad_model(s);
    model.view.shadows = true;
    model.view.camera.zoom = 1.26;
    model.view.camera.elevation = 0.64;
    if exploded {
        model.view.camera.elevation = 0.40;
        model.view.camera.zoom = 0.84;
        model.motion = Motion::Lift(travel);
        model.seek(0.46);
    }
    model
}

pub fn bearing(ghost: bool) -> Model {
    let mut s = Scene::default();
    let outer = lathe(
        &[
            (1.30, -0.45),
            (1.56, -0.45),
            (1.62, -0.39),
            (1.62, 0.39),
            (1.56, 0.45),
            (1.30, 0.45),
            (1.245, 0.39),
            (1.245, 0.23),
            (1.33, 0.13),
            (1.36, 0.),
            (1.33, -0.13),
            (1.245, -0.23),
            (1.245, -0.39),
        ],
        144,
    );
    put(
        &mut s,
        "Outer race",
        outer,
        0.,
        if ghost {
            Material {
                opacity: 0.33,
                ..TEAL
            }
        } else {
            STEEL
        },
    );
    put(&mut s, "Inner race", ring(0.52, 0.801, 0.93), 0., STEEL);
    put(&mut s, "Inner groove", ring(0.60, 0.62, 0.008), 0.467, DARK);
    let ball = s.add_mesh(sphere(0.234));
    let clip = s.add_mesh(extrude(&rounded_rect(Vec2::new(0.161, 0.049), 0.028), &[], 0.37, true));
    let rivet = s.add_mesh(sphere(0.035));
    for i in 0..12 {
        let center = radial(i, 12, 1.025, 0.);
        place(
            &mut s,
            "Ball",
            ball,
            None,
            center,
            Material {
                roughness: 0.14,
                ..STEEL
            },
        );
        let theta = TAU * i as f64 / 12.;
        let rot = DMat4::from_rotation_z(theta);
        let link = rot * DMat4::from_translation(DVec3::X * 1.025);
        s.add("Cage link", Some(clip), None, link, BRASS);
        s.add("Rivet", Some(rivet), None, link * DMat4::from_translation(DVec3::Z * 0.186), DARK);
    }
    for z in [-0.16, 0.16] {
        put(&mut s, "Separator", ring(1.19, 1.23, 0.054), z, BRASS);
        put(&mut s, "Separator", ring(0.82, 0.86, 0.054), z, BRASS);
    }
    if ghost {
        let glass = Material {
            opacity: 0.24,
            ..Material::paint([69, 150, 195])
        };
        put(
            &mut s,
            "Guard",
            extrude(&rounded_rect(Vec2::splat(1.91), 0.42), &[circle(0.65, 96)], 1.10, true),
            0.,
            glass,
        );
    }
    let mut model = cad_model(s);
    model.view.camera.elevation = 0.79;
    model.view.camera.zoom = 1.19;
    model.view.shadows = !ghost;
    model
}

pub fn gears(shadow: bool) -> Model {
    let mut s = Scene::default();
    let gear = s.add_mesh(gear(24));
    let mut drives = vec![];
    for i in 0..2 {
        let x = if i == 0 {
            -1.075
        } else {
            1.075
        };
        let angle = if i == 0 {
            0.
        } else {
            TAU / 48.
        };
        let transform = DMat4::from_translation(DVec3::X * x) * DMat4::from_rotation_z(angle);
        let id = s.add(
            "Spur gear",
            Some(gear),
            None,
            transform,
            if i == 0 {
                TEAL
            } else {
                BRASS
            },
        );
        drives.push((
            id,
            if i == 0 {
                1.
            } else {
                -1.
            },
        ));
        let m = s.add_mesh(ring(0.27, 0.39, 0.46));
        place(&mut s, "Boss", m, Some(id), DVec3::ZERO, STEEL);
        let m = s.add_mesh(ring(0.105, 0.268, 0.56));
        place(&mut s, "Key sleeve", m, Some(id), DVec3::ZERO, DARK);
    }
    let mut model = cad_model(s);
    model.view.camera.azimuth = -1.22;
    model.view.camera.elevation = 0.95;
    model.view.camera.zoom = 1.18;
    if shadow {
        let floor = extrude(&rounded_rect(Vec2::new(2.67, 1.62), 0.20), &[], 0.14, true);
        put(&mut model.scene, "Base", floor, -0.44, Material::paint([156, 176, 192]));
        model.view.camera.zoom = 0.97;
        model.view.shadows = true;
        model.view.key = [0.3, -0.82, 0.61];
    } else {
        model.motion = Motion::Turn(drives);
    }
    model
}

pub fn materials() -> Model {
    let mut scene = Scene::default();
    let sphere = scene.add_mesh(sphere(0.44));
    for j in 0..4 {
        for i in 0..6 {
            let material = Material {
                roughness: 0.07 + 0.17 * i as f32,
                metallic: j as f32 / 3.,
                ..Material::paint([207, 127, 57])
            };
            let p = DVec3::new(i as f64 - 2.5, j as f64 - 1.5, 0.);
            place(&mut scene, "BRDF sample", sphere, None, p, material);
        }
    }
    let mut model = cad_model(scene);
    model.view.camera.elevation = 1.22;
    model.view.camera.azimuth = -TAU / 4.;
    model.view.camera.zoom = 1.38;
    model
}

pub fn section(offset: f32) -> Result<Model> {
    let source = flange();
    let cut = clip(&source, Vec3::new(0.27, -1., 0.).normalize(), offset)?;
    let mut scene = Scene::default();
    put(&mut scene, "Machined plate", cut.body, 0., Material::metal([112, 151, 201]));
    if let Some(cap) = cut.cap {
        put(&mut scene, "Section cap", cap, 0., Material::paint([243, 130, 43]));
    }
    let mut model = cad_model(scene);
    model.view.camera.elevation = 0.51;
    model.view.camera.azimuth = -1.29;
    model.view.camera.zoom = 1.21;
    model.view.edges = 0.65;
    Ok(model)
}
