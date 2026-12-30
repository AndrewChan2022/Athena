#![cfg(all(feature = "desktop", not(target_arch = "wasm32")))]
use anyhow::Result;
use glam::DMat4;
use athena_prism::{
    Camera, Material, Mode, Renderer, Scene, Vertex, View, Viewport,
    capture::Headless,
    geometry::solids,
    gpu::schedule::{Stage, Variant},
    view::palette,
};

#[test]
fn scalar_path_has_no_lighting_or_post_aa() {
    let scene = Scene::default();
    let mut view = View::new(Camera::fit(scene.bounds()));
    view.mode = Mode::Scalar;
    view.shadows = true;
    let plan = Variant::new([800, 600], &view, false).compile().unwrap();
    assert_eq!(plan.passes.len(), 2);
    assert_eq!(plan.passes[0].op, Stage::Scalar);
    assert_eq!(plan.passes[1].op, Stage::Finish);
}

#[test]
#[ignore = "explicit GPU regression suite"]
fn real_gpu() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    println!("{} {:?}", gpu.info.name, gpu.info.backend);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(solids::sphere(1.));
    let id = scene.add("ball", Some(mesh), None, DMat4::IDENTITY, Material::metal([190, 105, 45]));
    let mut view = View::new(Camera::fit(scene.bounds()));
    view.shadows = true;
    view.aa = athena_prism::AntiAliasing::Ssaa4;
    let mut port = Viewport::default();
    let size = [319, 241];
    renderer.render(&scene, &view, size, &mut port)?;
    let a = gpu.read(&port)?;
    assert_ne!(a.get_pixel(159, 120), a.get_pixel(2, 2));
    let generation = port.generation;
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(a.as_raw(), gpu.read(&port)?.as_raw());
    assert_eq!(port.upload.geometry_bytes, 0);
    assert_eq!(port.upload.instance_bytes, 0);
    assert!(port.upload.shadow_reused);
    scene.node_mut(id).local = DMat4::from_rotation_z(0.6);
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(port.generation, generation);
    assert_eq!(port.upload.geometry_bytes, 0);
    assert_eq!(port.upload.instance_bytes, 96);
    assert!(!port.upload.shadow_reused);
    let mut vertex = scene.meshes()[0].vertices()[0];
    vertex.value = 1.;
    scene.mesh_mut(mesh).patch(0, &[vertex])?;
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(port.upload.geometry_bytes, size_of::<Vertex>() as u64);
    let mut other = scene.meshes()[0].vertices()[300];
    other.value = 0.25;
    scene.mesh_mut(mesh).patch_many(&[(0, &[vertex]), (300, &[other])])?;
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(port.upload.geometry_bytes, 2 * size_of::<Vertex>() as u64);
    assert_eq!(port.upload.allocations, 0);
    scene.mesh_mut(mesh).patch(1, &[vertex])?;
    scene.mesh_mut(mesh).patch(2, &[vertex])?;
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(port.upload.geometry_bytes, std::mem::size_of_val(scene.meshes()[0].vertices()) as u64);
    view.mode = Mode::Scalar;
    renderer.render(&scene, &view, size, &mut port)?;
    let scalar = gpu.read(&port)?;
    let center = scalar.get_pixel(159, 120);
    for (c, expected) in center.0.iter().zip(palette(0., 0)) {
        assert!(c.abs_diff(expected) <= 1);
    }
    view.mode = Mode::Studio;
    let mut shell = Material::paint([30, 150, 240]);
    shell.opacity = 0.35;
    let larger = DMat4::from_scale(glam::DVec3::splat(1.21));
    scene.add("shell", Some(mesh), None, larger, shell);
    renderer.render(&scene, &view, size, &mut port)?;
    assert_eq!(port.plan().unwrap().passes.len(), 8);
    assert_ne!(a.get_pixel(159, 120), gpu.read(&port)?.get_pixel(159, 120));
    assert!(renderer.render(&scene, &view, [0, 0], &mut port).is_err());
    Ok(())
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn inspection_preserves_aliases_and_ids() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(solids::sphere(1.));
    let material = Material::paint([115, 144, 230]);
    let root = scene.add("parent", None, None, DMat4::IDENTITY, material);
    let node = scene.add("test", Some(mesh), Some(root), DMat4::IDENTITY, material);
    let mut view = View::new(Camera::fit(scene.bounds()));
    view.shadows = true;
    // This test exercises the single-sample display attachment and its alias.
    view.aa = athena_prism::AntiAliasing::Fxaa;
    let size = [319, 241];
    let mut port = Viewport::default();
    for mode in [Mode::Studio, Mode::Scalar] {
        view.mode = mode;
        renderer.render(&scene, &view, size, &mut port)?;
        let reference = gpu.read(&port)?;
        assert!(port.plan().unwrap().slot("object").is_none());
        let data = gpu.inspect(&renderer, &scene, &view, size)?;
        assert_eq!(data.buffers["output"], *reference.as_raw());
        assert_eq!(data.buffers.len(), data.plan.resources.len());
        let center = (120 * 319 + 159) * 4;
        let id = u32::from_le_bytes(data.buffers["object"][center..center + 4].try_into()?);
        assert_eq!(data.objects[id as usize - 1], node);
        assert_eq!(&data.buffers["object"][..4], &[0; 4]);
        if mode == Mode::Studio {
            assert_eq!(data.plan.slot("paint"), data.plan.slot("display"));
            assert_eq!(&data.buffers["paint"][center..center + 3], &material.color);
            assert_ne!(data.buffers["paint"], data.buffers["display"]);
            assert_eq!(data.buffers["normal"].len(), 319 * 241 * 8);
            assert_eq!(data.buffers["sun"].len(), 1536 * 1536 * 4);
        } else {
            assert!(!data.buffers.contains_key("sun"));
            assert!(!data.buffers.contains_key("ao"));
        }
    }
    Ok(())
}
