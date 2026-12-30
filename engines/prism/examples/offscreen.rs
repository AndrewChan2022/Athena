use anyhow::Result;
use glam::DMat4;
use athena_prism::{
    Camera, Material, Renderer, Scene, View, Viewport, capture::Headless, geometry::solids,
};

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    println!("{:?}", gpu.info);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(solids::flange());
    scene.add("Mounting flange", Some(mesh), None, DMat4::IDENTITY, Material::metal([169, 193, 224]));
    let mut view = View::new(Camera::fit(scene.bounds()));
    view.shadows = true;
    let mut port = Viewport::default();
    renderer.render(&scene, &view, [801, 600], &mut port)?;
    println!("{}", port.plan().unwrap().describe());
    gpu.read(&port)?.save("target/flange.png")?;
    Ok(())
}
