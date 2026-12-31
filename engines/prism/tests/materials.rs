#![cfg(feature = "rt")]

use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, NodeId, Scene, View,
    capture::Headless,
    geometry::Surface,
    raytracing::path::{
        Bsdf, Environment, Lighting, MaterialMaps, PathTracer, Rectangle, ResidentMesh, ResidentSample,
        Sampling, SceneSample, Settings, Shutter, TextureEncoding, TextureSet, UvMesh,
    },
};
use image::{GrayImage, Luma, Rgba, Rgba32FImage, RgbaImage};
use wgpu::util::DeviceExt;

const QUAD: &str = "v -1 0 -1
v 1 0 -1
v 1 0 1
v -1 0 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 -1 0
f 1/1/1 2/2/1 -2/-2/1 -1/-1/1";

fn relief() -> Result<UvMesh> {
    let mut map = GrayImage::new(3, 3);
    map.put_pixel(1, 1, Luma([255]));
    UvMesh::from_obj(QUAD)?.displace(&map, 4, 0.6, 0.)
}

#[test]
fn imported_uvs_and_displaced_geometry() -> Result<()> {
    let source = UvMesh::from_obj(QUAD)?;
    assert_eq!(source.uv.len(), 6);
    for (vertex, [u, v]) in source.mesh.vertices().iter().zip(source.uv) {
        assert_eq!(vertex.position, [2. * u - 1., 0., 1. - 2. * v]);
    }
    let raised = relief()?;
    assert_eq!(raised.mesh.vertices().len(), 6 * 256);
    assert_eq!(raised.uv.len(), raised.mesh.vertices().len());
    assert!((raised.mesh.bounds().min.y + 0.6).abs() < 1e-6);
    assert!(UvMesh::from_obj(&QUAD.replace("1/1/1", "1//1")).is_err());
    assert!(raised.displace(&GrayImage::new(1, 1), 12, 1., 0.).is_err());
    Ok(())
}

fn view() -> View {
    View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    })
}

fn panel(scene: &mut Scene, y: f32, reverse: bool) -> NodeId {
    let mut geometry = Surface::default();
    let mut corners = [
        Vec3::new(-20., y, -20.),
        Vec3::new(20., y, -20.),
        Vec3::new(20., y, 20.),
        Vec3::new(-20., y, 20.),
    ];
    if reverse {
        corners.reverse();
    }
    geometry.flat(corners);
    let mesh = scene.add_mesh(geometry.finish());
    scene.add("panel", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]))
}

fn mean(tracer: &mut PathTracer, scene: &Scene, mis: bool, bounces: u32) -> Result<Vec3> {
    let settings = Settings {
        mis,
        bounces,
        ..Default::default()
    };
    tracer.render(scene, &view(), [32, 32], settings, 128)?;
    let mut total = Vec3::ZERO;
    for pixel in tracer.read_linear()? {
        let rgb = Vec3::from(pixel);
        assert!(rgb.is_finite() && rgb.min_element() >= 0.);
        total += rgb;
    }
    Ok(total / 1024.)
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn real_silhouette_and_incremental_hdr_upload() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let raised = relief()?;
    let mesh = scene.add_mesh(raised.mesh);
    let id = scene.add(
        "relief",
        Some(mesh),
        None,
        DMat4::from_rotation_z(1.48),
        Material {
            unlit: true,
            ..Material::paint([255; 3])
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut set = TextureSet::default();
    let hdr = set.insert_hdr(Rgba32FImage::from_pixel(171, 111, Rgba([4., 2., 1., 1.])))?;
    let data = set.insert(RgbaImage::from_pixel(3, 1, Rgba([128; 4])), TextureEncoding::Linear)?;
    set.bind(
        id,
        raised.uv,
        MaterialMaps {
            color: Some(hdr),
            roughness: Some(data),
            ..Default::default()
        },
    )?;
    tracer.set_textures(&set)?;
    let mut previous = 0;
    for expected in [4., 8.] {
        let frame = tracer.render(&scene, &view(), [64, 64], Settings::default(), 4)?;
        let film = tracer.read_film()?;
        // A flat quad tilted by 1.48 radians ends at x=0.091.
        let sample = film.pixels()[32 * 64 + 41];
        assert!(sample.object > 0);
        assert!((sample.beauty.x - expected).abs() < 0.001);
        assert!((sample.roughness - 0.502).abs() < 0.001);
        assert_ne!(sample.material, previous);
        previous = sample.material;
        if expected == 4. {
            assert!(tracer.update_texture(hdr, Rgba32FImage::new(1, 1)).is_err());
            assert_eq!(tracer.samples(), 4);
            tracer.update_texture(hdr, Rgba32FImage::from_pixel(171, 111, Rgba([8., 2., 1., 1.])))?;
            assert_eq!(tracer.samples(), 0);
        } else {
            assert_eq!(frame.stats.blas_builds, 0);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn resident_uvs_follow_reordered_corners_and_preserve_ids() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., false);
    scene.node_mut(id).material.unlit = true;
    let mut set = TextureSet::default();
    let ramp = RgbaImage::from_raw(2, 1, vec![255, 0, 0, 255, 0, 255, 0, 255]).unwrap();
    let color = set.insert(ramp, TextureEncoding::Linear)?;
    set.bind_stream(
        id,
        MaterialMaps {
            color: Some(color),
            ..Default::default()
        },
    )?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_textures(&set)?;
    for epoch in 0..2 {
        let mut corners = Vec::new();
        let mut vertices = [(-2_f32, -2_f32), (2., -2.), (2., 2.), (-2., -2.), (2., 2.), (-2., 2.)];
        if epoch == 1 {
            vertices.rotate_left(3);
        }
        for (x, z) in vertices {
            let u = if x < 0. {
                0_f32
            } else {
                1_f32
            };
            let uv = u32::from(exr::prelude::f16::from_f32(u).to_bits());
            corners.extend([x.to_bits(), 0, z.to_bits(), uv, 0, (-1f32).to_bits(), 0, 77]);
        }
        let vertices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("resident UV test"),
            contents: bytemuck::cast_slice(&corners),
            usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_SRC,
        });
        tracer.render_resident_exposure(
            [32, 32],
            Settings::default(),
            4,
            Shutter::from_angle(0., 24., 0., 1)?,
            |_| {
                Ok(ResidentSample {
                    sample: SceneSample {
                        scene: scene.clone(),
                        view: view(),
                        lighting: Lighting::default(),
                        lens: None,
                        volume: None,
                    },
                    volume: None,
                    meshes: vec![ResidentMesh {
                        node: id,
                        epoch,
                        vertices: vertices.clone(),
                        instanced: false,
                    }],
                })
            },
        )?;
        let film = tracer.read_film()?;
        let left = film.pixels()[16 * 32 + 3];
        let right = film.pixels()[16 * 32 + 28];
        assert_eq!(left.object, 77);
        assert_eq!(right.object, 77);
        assert!(left.albedo.x > 0.75 && right.albedo.y > 0.75);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn layered_sampling_and_rough_transmission_match_reference() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., false);
    scene.node_mut(id).material.roughness = 0.54;
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    for bsdf in [
        Bsdf::Layered {
            ior: 1.5,
            anisotropy: 0.85,
            rotation: 0.6,
            clearcoat: 0.8,
            coat_roughness: 0.35,
        },
        Bsdf::RoughGlass {
            ior: 1.5,
            absorption: [0.; 3],
        },
    ] {
        tracer.set_materials([(id, bsdf.clone())].into())?;
        let reference = mean(&mut tracer, &scene, false, 1)?;
        let mis = mean(&mut tracer, &scene, true, 1)?;
        println!("{bsdf:?} continuation {reference} MIS {mis}");
        assert!(mis.abs_diff_eq(reference, 0.012));
        assert!(mis.max_element() < 1.01);
        assert!(mis.min_element() > 0.4);
    }
    let layered = Bsdf::Layered {
        ior: 1.5,
        anisotropy: 1.1,
        rotation: 0.,
        clearcoat: 0.,
        coat_roughness: 0.1,
    };
    assert!(tracer.set_materials([(id, layered)].into()).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn matched_slab_has_unit_energy_and_scattering_reduces_ballistic_light() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    for y in [-0.25, 0.25] {
        let mut corners = [
            Vec3::new(-40., y, -40.),
            Vec3::new(40., y, -40.),
            Vec3::new(40., y, 40.),
            Vec3::new(-40., y, 40.),
        ];
        if y > 0. {
            corners.reverse();
        }
        geometry.flat(corners);
    }
    let mesh = scene.add_mesh(geometry.finish());
    let node = scene.add("slab", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut tracer = PathTracer::new(
        &gpu.device,
        &gpu.queue,
        Lighting {
            environment: Environment::new([1, 1], vec![[1.; 3]])?,
            ..Default::default()
        },
    )?;
    for scattering in [0., 1.5] {
        tracer.set_materials(
            [(
                node,
                Bsdf::Subsurface {
                    ior: 1.,
                    scattering,
                    absorption: [0.; 3],
                },
            )]
            .into(),
        )?;
        let ballistic = mean(&mut tracer, &scene, false, 2)?;
        let multiple = mean(&mut tracer, &scene, true, 24)?;
        println!("rate {scattering} ballistic {ballistic}, integrated {multiple}");
        assert!((ballistic.x - (-0.5 * scattering).exp()).abs() < 0.01);
        assert!((multiple.x - 1.).abs() < 0.02);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn anisotropy_rotates_the_highlight() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let node = panel(&mut scene, 0., false);
    scene.node_mut(node).material.metallic = 1.;
    let mut tracer = PathTracer::new(
        &gpu.device,
        &gpu.queue,
        Lighting {
            lights: vec![Rectangle {
                center: DVec3::new(2., -3., 0.),
                u: Vec3::X * 0.5,
                v: -Vec3::Z * 0.5,
                radiance: Vec3::splat(10.),
            }],
            ..Default::default()
        },
    )?;
    let mut energy = Vec::new();
    for rotation in [0., std::f32::consts::FRAC_PI_2] {
        tracer.set_materials(
            [(
                node,
                Bsdf::Layered {
                    ior: 1.5,
                    anisotropy: 0.95,
                    rotation,
                    clearcoat: 0.,
                    coat_roughness: 0.3,
                },
            )]
            .into(),
        )?;
        energy.push(mean(&mut tracer, &scene, true, 1)?.x);
    }
    println!("orthogonal responses {energy:?}");
    assert!(energy[0].max(energy[1]) > energy[0].min(energy[1]) * 2.);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn mapped_emitter_agrees_on_both_mis_paths() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let wall = panel(&mut scene, 0., false);
    let mut surface = Surface::default();
    surface.flat([
        Vec3::new(0., -1., -1.5),
        Vec3::new(1.5, -1., -1.5),
        Vec3::new(1.5, -1., 1.5),
        Vec3::new(0., -1., 1.5),
    ]);
    let mesh = scene.add_mesh(surface.finish());
    let emitter =
        scene.add("texture light", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut lighting = Lighting::default();
    lighting.materials.insert(wall, Bsdf::Lambert);
    lighting.materials.insert(
        emitter,
        Bsdf::Emitter {
            radiance: [2.; 3],
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let mut set = TextureSet::default();
    let image = set.insert_hdr(Rgba32FImage::from_pixel(3, 2, Rgba([3., 0.5, 0., 1.])))?;
    set.bind(
        emitter,
        vec![[0.5; 2]; 6],
        MaterialMaps {
            color: Some(image),
            ..Default::default()
        },
    )?;
    tracer.set_textures(&set)?;
    verify_emitter(&mut tracer, &scene)
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn vertex_emitter_agrees_on_both_mis_paths() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let wall = panel(&mut scene, 0., false);
    let mut surface = Surface::default();
    surface.flat([
        Vec3::new(0., -1., -1.5),
        Vec3::new(1.5, -1., -1.5),
        Vec3::new(1.5, -1., 1.5),
        Vec3::new(0., -1., 1.5),
    ]);
    let mut corners = surface.finish().vertices().to_vec();
    for corner in &mut corners {
        corner.color = [255, 255, 0, 255];
    }
    let mesh = scene.add_mesh(athena_prism::Mesh::new(corners)?);
    let emitter = scene.add("colored light", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut lighting = Lighting::default();
    lighting.materials.insert(wall, Bsdf::Lambert);
    lighting.materials.insert(emitter, Bsdf::VertexEmitter {
        radiance: [6., 1., 4.],
    });
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    verify_emitter(&mut tracer, &scene)
}

fn verify_emitter(tracer: &mut PathTracer, scene: &Scene) -> Result<()> {
    let mut values = Vec::new();
    for mis in [false, true] {
        mean(tracer, scene, mis, 1)?;
        let mut lit = Vec3::ZERO;
        for (i, rgb) in tracer.read_linear()?.into_iter().enumerate() {
            if i % 32 < 16 {
                lit += Vec3::from(rgb) / 512.;
            } else {
                assert!(Vec3::from(rgb).abs_diff_eq(Vec3::new(6., 1., 0.), 0.001));
            }
        }
        assert!(lit.y > 0.05 && lit.z < 0.0001);
        assert!((lit.x / lit.y - 6.).abs() < 0.001);
        values.push(lit.x);
    }
    println!("emitter direct comparison {values:?}");
    assert!((values[0] - values[1]).abs() < 0.04);
    Ok(())
}
