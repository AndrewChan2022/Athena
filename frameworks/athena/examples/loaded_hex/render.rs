//! Prism receives cellwise Cauchy stress on the actual deformed boundary.
//! Preserve original Gmsh IDs, including discontinuities between adjacent cells.
use anyhow::{Result, ensure};
use glam::DMat4;
use athena_prism::{
    Camera, Material, Mesh, Mode, Renderer, Scene, View, Viewport,
    capture::Headless,
    geometry::hex::{Attribute, Volume},
};
use std::collections::HashMap;

pub fn stress(volume: &Volume, values: &[f64]) -> Result<()> {
    ensure!(values.len() == volume.cells.len(), "stress count differs from mesh");
    let by_id: HashMap<_, _> =
        volume.cells.iter().zip(values).map(|(cell, s)| (cell.id, *s as f32)).collect();
    let maximum = values.iter().copied().fold(0.0, f64::max) as f32;
    let (_, skin) = volume.skin(Attribute::Region, |_| true)?;
    let mut vertices = skin.vertices().to_vec();
    for v in &mut vertices {
        v.value = by_id[&v.element];
    }
    let mut scene = Scene::default();
    let id = scene.add_mesh(Mesh::new(vertices)?);
    scene.add(
        "von Mises stress (Pa)",
        Some(id),
        None,
        DMat4::IDENTITY,
        Material::paint([215, 220, 229]),
    );
    let mut camera = Camera::fit(scene.bounds());
    camera.azimuth = -1.10;
    camera.elevation = 0.68;
    camera.zoom = 1.075;
    let mut view = View::new(camera);
    view.mode = Mode::Scalar;
    view.field.range = [0.0, maximum.max(f32::MIN_POSITIVE)];
    view.background = [245, 248, 250];
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    for (name, edge) in [("stress", 0.0), ("mesh", 0.72)] {
        view.edges = edge;
        renderer.render(&scene, &view, [1400, 1050], &mut port)?;
        gpu.read(&port)?.save(format!("target/loaded_hex/{name}.png"))?;
    }
    Ok(())
}
