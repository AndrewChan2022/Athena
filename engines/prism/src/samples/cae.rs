use super::demo::{Model, Motion};
use anyhow::Result;
use glam::{DMat4, DQuat, DVec3};
use crate::{
    Material, Mode, Scene,
    geometry::{
        hex::{self, Attribute, Volume},
        solids,
    },
};
use std::f64::consts::TAU;

pub fn beam(bands: bool) -> Result<Model> {
    let volume = hex::beam(42, 7, 8, 1.27);
    let (origin, mut mesh) = volume.skin(Attribute::Height, |_| {
        true
    })?;
    let mut samples = mesh.vertices().to_vec();
    for vertex in &mut samples {
        let u = (vertex.position[0] + origin.x as f32) / 4.8 + 0.5;
        vertex.value = 1.27 * u * u * (3. - u) * 0.5;
    }
    mesh.patch(0, &samples)?;
    let mut s = Scene::default();
    let m = s.add_mesh(mesh);
    s.add("Cantilever", Some(m), None, DMat4::IDENTITY, Material::paint([46, 151, 188]));
    let mut model = Model::new(s);
    model.view.mode = Mode::Scalar;
    model.view.edges = if bands {
        0.
    } else {
        0.48
    };
    model.view.field.bands = if bands {
        9
    } else {
        0
    };
    model.view.field.range = [0., 1.27];
    model.legend = "Displacement";
    model.view.camera.elevation = 0.46;
    model.view.camera.azimuth = -1.87;
    model.view.camera.zoom = 1.20;
    model.cells = volume.cells.len();
    Ok(model)
}

pub fn arrows() -> Model {
    let mut s = Scene::default();
    let arrow = s.add_mesh(solids::lathe(
        &[(0.0001, 0.), (0.024, 0.), (0.024, 0.27), (0.065, 0.27), (0.0001, 0.42)],
        12,
    ));
    for j in -6..=6 {
        for i in -6..=6 {
            let p = DVec3::new(i as f64 * 0.35, j as f64 * 0.35, 0.);
            let r = p.length();
            if r > 2.21 {
                continue;
            }
            let v = DVec3::new(-p.y, p.x, 1.23 * (-0.7 * r * r).exp());
            let q = DQuat::from_rotation_arc(DVec3::Z, v.normalize());
            let color = crate::view::palette((r / 2.21) as f32, 0);
            let transform =
                DMat4::from_scale_rotation_translation(DVec3::splat(v.length() * 0.49), q, p);
            s.add("Velocity sample", Some(arrow), None, transform, Material::paint(color));
        }
    }
    let mut model = Model::new(s);
    model.view.camera.elevation = 1.04;
    model.view.camera.zoom = 1.14;
    model
}

pub fn annulus(sequence: bool) -> Result<Model> {
    let (n, w, h) = (48, 5, 12);
    let mut volume = hex::beam(n, w, h, 0.);
    for (index, p) in volume.points.iter_mut().enumerate() {
        let i = index as u32 % (n + 1);
        let j = index as u32 / (n + 1) % (w + 1);
        let k = index as u32 / ((n + 1) * (w + 1));
        let u = i as f64 / n as f64;
        let v = j as f64 / w as f64;
        let t = k as f64 / h as f64;
        let theta = 0.45 + u * TAU * 0.83 + t * (0.20 + 0.12 * (u * TAU * 3.).sin());
        let r = 1.68 - 0.80 * v + 0.13 * (theta * 5.).cos() * (1. - v);
        *p = DVec3::new(r * theta.cos(), r * theta.sin(), 1.16 * t - 0.58);
    }
    let mut model = if sequence {
        let mut scene = Scene::default();
        let mut order = Vec::new();
        for i in 0..12 {
            let (origin, mesh) = volume.skin(Attribute::Corner, |c| {
                (c.group - 1) / 4 == i
            })?;
            let m = scene.add_mesh(mesh);
            let paint = Material::paint(
                [[52, 128, 154], [102, 177, 177], [225, 146, 60], [73, 99, 142]][i as usize % 4],
            );
            order.push(scene.add(
                format!("Sector {}", i + 1),
                Some(m),
                None,
                DMat4::from_translation(origin),
                paint,
            ));
        }
        let mut model = Model::new(scene);
        model.motion = Motion::Reveal(order);
        model.seek(0.68);
        model
    } else {
        let mut model = volume_model(&volume, "Annular sweep", false)?;
        model.view.field.range = [0.54, 1.];
        model
    };
    model.view.edges = 0.45;
    model.view.camera.elevation = 0.68;
    model.view.camera.azimuth = -0.96;
    model.view.camera.zoom = 1.18;
    model.cells = volume.cells.len();
    Ok(model)
}

pub fn volume_model(volume: &Volume, name: &str, rotate: bool) -> Result<Model> {
    let (origin, mesh) = volume.skin(Attribute::Corner, |_| {
        true
    })?;
    let mut scene = Scene::default();
    let m = scene.add_mesh(mesh);
    let mut transform = DMat4::from_translation(origin);
    if rotate {
        transform *= DMat4::from_rotation_x(TAU / 4.);
    }
    scene.add(name, Some(m), None, transform, Material::paint([67, 133, 186]));
    let mut model = Model::new(scene);
    model.view.mode = Mode::Scalar;
    model.view.edges = 0.34;
    model.view.field.range = [0.5, 1.];
    model.view.field.invalid = true;
    model.legend = "Min corner Jacobian";
    model.cells = volume.cells.len();
    model.view.camera.zoom = 1.13;
    Ok(model)
}
