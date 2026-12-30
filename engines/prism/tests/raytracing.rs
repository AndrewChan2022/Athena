#![cfg(feature = "rt")]
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, Mesh, Scene, Vertex, View,
    capture::{Headless, read_texture},
    raytracing::{Pass, Renderer, Settings},
};

#[test]
#[ignore = "requires Vulkan ray queries"]
fn hardware_triangle() -> anyhow::Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("{:?}", gpu.info);
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue)?;
    let mut scene = Scene::default();
    let points = [Vec3::new(-1., 0., -1.), Vec3::new(1., 0., -1.), Vec3::Z];
    let vertices = points.map(|p| {
        Vertex::new(p, -Vec3::Y)
    });
    let mesh = scene.add_mesh(Mesh::new(vertices.to_vec())?);
    let id = scene.add("triangle", Some(mesh), None, DMat4::IDENTITY, Material::paint([200, 60, 20]));
    let mut camera = Camera::fit(scene.bounds());
    camera.azimuth = -std::f64::consts::FRAC_PI_2;
    camera.elevation = 0.;
    let view = View::new(camera);
    let settings = Settings {
        pass: Pass::Normals,
        ..Default::default()
    };
    let frame = renderer.render(&scene, &view, [129, 97], settings)?;
    assert_eq!(frame.stats.blas_builds, 1);
    let image = read_texture(&gpu.device, &gpu.queue, &frame.image)?;
    let [x, y, z, alpha] = image.get_pixel(64, 48).0;
    assert!(x.abs_diff(128) <= 1 && z.abs_diff(128) <= 1);
    assert_eq!([y, alpha], [0, 255]);
    assert_eq!(image.get_pixel(0, 0).0[..3], view.background);
    let stable = renderer.render(&scene, &view, [129, 97], settings)?;
    assert_eq!(stable.stats.tlas_builds, 0);
    scene.node_mut(id).material.color = [50, 170, 190];
    let recolored = renderer.render(&scene, &view, [129, 97], settings)?;
    assert_eq!(recolored.stats.tlas_builds, 0);
    assert_eq!(recolored.stats.blas_builds, 0);
    scene.node_mut(id).local = DMat4::from_translation(DVec3::X * 1.2);
    let moved = renderer.render(&scene, &view, [129, 97], settings)?;
    assert_eq!(moved.stats.blas_builds, 0);
    assert_eq!(moved.stats.tlas_builds, 1);
    let image = read_texture(&gpu.device, &gpu.queue, &moved.image)?;
    assert_eq!(image.get_pixel(64, 48).0[..3], view.background);
    scene.mesh_mut(mesh).patch(0, &vertices)?;
    let edited = renderer.render(&scene, &view, [129, 97], settings)?;
    assert_eq!(edited.stats.blas_builds, 1);
    assert_eq!(edited.stats.tlas_builds, 1);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn reflected_blocker_shadow_and_occlusion() -> anyhow::Result<()> {
    use athena_prism::geometry::{Surface, solids};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue)?;
    let mut scene = Scene::default();
    let mut quad = Surface::default();
    quad.flat([
        Vec3::new(-2., 0., -2.),
        Vec3::new(2., 0., -2.),
        Vec3::new(2., 0., 2.),
        Vec3::new(-2., 0., 2.),
    ]);
    let plane = scene.add_mesh(quad.finish());
    let mirror = Material {
        roughness: 0.04,
        metallic: 1.,
        ..Material::metal([225; 3])
    };
    // The central ray reflects from a 22.5-degree mirror toward (1,-1,0).
    scene.add("mirror", Some(plane), None, DMat4::from_rotation_z(std::f64::consts::FRAC_PI_8), mirror);
    let ball = scene.add_mesh(solids::sphere(0.36));
    let blocker = scene.add(
        "red",
        Some(ball),
        None,
        DMat4::from_translation(DVec3::new(0.5, -0.5, 0.)),
        Material {
            unlit: true,
            ..Material::paint([255, 0, 0])
        },
    );
    let mut view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    });
    view.key = [1., -1., 0.];
    view.shadows = true;
    let mut center = |scene: &Scene, pass| -> anyhow::Result<[u8; 4]> {
        let settings = Settings {
            pass,
            reach: 2.,
            samples: 128,
            ..Default::default()
        };
        let frame = renderer.render(scene, &view, [65, 65], settings)?;
        let image = read_texture(&gpu.device, &gpu.queue, &frame.image)?;
        Ok(image.get_pixel(32, 32).0)
    };
    let red = center(&scene, Pass::Reflection)?;
    assert!(red[0] > 210 && red[1] == 0 && red[2] == 0, "{red:?}");
    assert_eq!(center(&scene, Pass::Shadow)?[0], 0);
    let ao = center(&scene, Pass::Occlusion)?[0];
    assert!(ao > 100 && ao < 245, "AO {ao}");
    let beauty = center(&scene, Pass::Beauty)?;
    assert!(beauty[0] > 200 && beauty[1] == 0);
    scene.node_mut(blocker).visible = false;
    assert_eq!(center(&scene, Pass::Shadow)?[0], 255);
    assert_eq!(center(&scene, Pass::Occlusion)?[0], 255);
    assert_ne!(center(&scene, Pass::Reflection)?, red);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn gear_hubs_match_raster_visibility_and_share_blas() -> anyhow::Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut model = athena_prism::samples::demo::build("gears")?;
    let size = [320, 240];
    model.prepare_frame(size, false);
    let mut rt = Renderer::new(&gpu.device, &gpu.queue)?;
    let raster = athena_prism::Renderer::new(&gpu.device, &gpu.queue);
    let settings = Settings {
        pass: Pass::Normals,
        samples: 1,
        ..Default::default()
    };
    for step in 0..2 {
        model.seek(step as f64 * 0.07);
        let frame = rt.render(&model.scene, &model.view, size, settings)?;
        assert_eq!(frame.stats.instances, 6);
        assert_eq!(
            frame.stats.blas_builds,
            if step == 0 {
                5
            } else {
                0
            }
        );
        let image = read_texture(&gpu.device, &gpu.queue, &frame.image)?;
        let inspected = gpu.inspect(&raster, &model.scene, &model.view, size)?;
        let ids = &inspected.buffers["object"];
        assert_eq!(ids.len(), image.len());
        let mut mismatch = 0;
        let mut hits = 0;
        for (pixel, row) in image.pixels().zip(ids.as_chunks::<4>().0) {
            let rt_hit = pixel.0[..3] != model.view.background;
            let raster_hit = *row != [0; 4];
            hits += usize::from(rt_hit);
            mismatch += usize::from(rt_hit != raster_hit);
        }
        println!("gear hit mask: {hits} foreground pixels, {mismatch} mismatches");
        assert!(hits > 5000 && mismatch < 16);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn sparse_vertex_edits_match_a_fresh_acceleration_cache() -> anyhow::Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue)?;
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(athena_prism::geometry::solids::sphere_mesh(0.5, 32));
    let ball = scene.add("front", Some(mesh), None, DMat4::IDENTITY, Material::paint([230; 3]));
    let second = scene.add_mesh(athena_prism::geometry::solids::sphere_mesh(0.28, 24));
    let pose = DMat4::from_translation(DVec3::X * 0.85);
    scene.add("static", Some(second), None, pose, Material::paint([200; 3]));
    let mut camera = Camera::fit(scene.bounds());
    camera.azimuth = -std::f64::consts::FRAC_PI_2;
    camera.elevation = 0.;
    let view = View::new(camera);
    let settings = Settings {
        pass: Pass::Normals,
        ..Default::default()
    };
    let size = [129, 97];
    let first = renderer.render(&scene, &view, size, settings)?;
    assert_eq!(first.stats.uploaded_vertices, first.stats.triangles * 3);
    let original = read_texture(&gpu.device, &gpu.queue, &first.image)?;
    let vertices = scene.meshes()[mesh.index()].vertices();
    let mut edits = Vec::new();
    for (index, vertex) in vertices.iter().enumerate() {
        if vertex.position[1] < -0.45 {
            let mut edited = *vertex;
            edited.position[2] += 0.16;
            edited.normal = [0., -1., 0.];
            edits.push((index, [edited]));
        }
    }
    let mut regions = Vec::new();
    for (index, patch) in &edits {
        regions.push((*index, &patch[..]));
    }
    scene.mesh_mut(mesh).patch_many(&regions)?;
    let changed = renderer.render(&scene, &view, size, settings)?;
    let observed = read_texture(&gpu.device, &gpu.queue, &changed.image)?;
    assert_ne!(observed.as_raw(), original.as_raw());
    assert_eq!(changed.stats.uploaded_vertices, edits.len());
    assert_eq!(changed.stats.blas_builds, 1);
    assert_eq!(changed.stats.tlas_builds, 1);
    println!("edited {} of {} corners", edits.len(), first.stats.uploaded_vertices);
    let mut fresh = Renderer::new(&gpu.device, &gpu.queue)?;
    let reference = fresh.render(&scene, &view, size, settings)?;
    let expected = read_texture(&gpu.device, &gpu.queue, &reference.image)?;
    assert_eq!(observed.as_raw(), expected.as_raw());
    scene.node_mut(ball).material.color = [40; 3];
    let shading = renderer.render(&scene, &view, size, settings)?;
    assert_eq!(shading.stats.uploaded_vertices, 0);
    assert_eq!(shading.stats.tlas_builds, 0);
    Ok(())
}
