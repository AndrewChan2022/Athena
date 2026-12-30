#![cfg(feature = "rt")]

use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, NodeId, Scene, View,
    capture::Headless,
    geometry::Surface,
    raytracing::path::{
        Backend, Environment, Lighting, MaterialMaps, PathTracer, Pixel, Sampling, Settings,
        TextureEncoding, TextureSet,
    },
};
use image::{Rgba, RgbaImage};

fn solid(rgb: [u8; 3]) -> RgbaImage {
    RgbaImage::from_pixel(1, 1, Rgba([rgb[0], rgb[1], rgb[2], 255]))
}

fn coords(scale: f32) -> Vec<[f32; 2]> {
    let a = [0., 0.];
    let b = [scale, 0.];
    let c = [scale, 1.];
    let d = [0., 1.];
    vec![a, b, c, a, c, d]
}

#[test]
fn reject_invalid_texture_resources() -> Result<()> {
    let mut set = TextureSet::default();
    assert!(set.insert(RgbaImage::new(0, 1), TextureEncoding::Linear).is_err());
    let id = set.insert(solid([120; 3]), TextureEncoding::Srgb)?;
    let maps = MaterialMaps {
        color: Some(id),
        ..Default::default()
    };
    assert!(set.bind(NodeId(0), coords(f32::NAN), maps).is_err());
    assert!(TextureSet::default().bind(NodeId(0), coords(1.), maps).is_err());
    let data = MaterialMaps {
        normal: Some(id),
        ..Default::default()
    };
    assert!(set.bind(NodeId(0), coords(1.), data).is_err());
    Ok(())
}

fn panel() -> (Scene, NodeId, View) {
    let mut geometry = Surface::default();
    geometry.flat([
        Vec3::new(-1., 0., -1.),
        Vec3::new(1., 0., -1.),
        Vec3::new(1., 0., 1.),
        Vec3::new(-1., 0., 1.),
    ]);
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(geometry.finish());
    let mut material = Material::paint([255; 3]);
    material.unlit = true;
    let node = scene.add("swatch", Some(mesh), None, DMat4::IDENTITY, material);
    let view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    });
    (scene, node, view)
}

fn sample(tracer: &mut PathTracer, scene: &Scene, view: &View, set: &TextureSet) -> Result<Pixel> {
    tracer.set_textures(set)?;
    assert_eq!(tracer.samples(), 0);
    tracer.render(scene, view, [64, 64], Settings::default(), 4)?;
    Ok(tracer.read_film()?.pixels()[32 * 64 + 32])
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn image_maps_match_film_guides_and_wavefront() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (scene, node, view) = panel();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut set = TextureSet::default();
    let color = set.insert(solid([128, 64, 255]), TextureEncoding::Srgb)?;
    let normal = set.insert(solid([204, 128, 230]), TextureEncoding::Linear)?;
    let data = set.insert(solid([64; 3]), TextureEncoding::Linear)?;
    let maps = MaterialMaps {
        color: Some(color),
        normal: Some(normal),
        roughness: Some(data),
        metallic: Some(data),
        ..Default::default()
    };
    set.bind(node, coords(1.), maps)?;
    let original = sample(&mut tracer, &scene, &view, &set)?;
    let expected = Vec3::new(0.21586, 0.05127, 1.);
    assert!(original.albedo.abs_diff_eq(expected, 0.0004));
    assert!(original.beauty.abs_diff_eq(expected, 0.0004));
    assert!((original.roughness - 64. / 255.).abs() < 0.0003);
    assert!((original.normal.x - 0.6).abs() < 0.01);
    set.bind(node, coords(-1.), maps)?;
    let mirror = sample(&mut tracer, &scene, &view, &set)?;
    assert_ne!(mirror.material, original.material);
    assert!(mirror.normal.x < -0.59 && mirror.normal.y < -0.79);
    assert_eq!(mirror.object, original.object);
    set.bind(node, coords(0.), maps)?;
    let flat = sample(&mut tracer, &scene, &view, &set)?;
    assert!(flat.normal.abs_diff_eq(-Vec3::Y, 1e-5));
    set.bind(node, vec![[0.; 2]; 3], maps)?;
    tracer.set_textures(&set)?;
    assert!(tracer.render(&scene, &view, [64, 64], Settings::default(), 4).is_err());
    set.bind(node, coords(1.), maps)?;
    tracer.set_textures(&set)?;
    tracer.set_sampling(None)?;
    for backend in [Backend::Wavefront, Backend::Specialized] {
        tracer.set_backend(backend)?;
        tracer.render(&scene, &view, [64, 64], Settings::default(), 4)?;
        assert!(Vec3::from(tracer.read_linear()?[32 * 64 + 32]).abs_diff_eq(expected, 0.0004));
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn linear_filter_minification_and_bump() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (scene, node, view) = panel();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut set = TextureSet::default();
    let mut ramp = RgbaImage::new(3, 1);
    ramp.put_pixel(2, 0, Rgba([255; 4]));
    let color = set.insert(ramp, TextureEncoding::Srgb)?;
    let maps = MaterialMaps {
        color: Some(color),
        ..Default::default()
    };
    set.bind(node, coords(4096.), maps)?;
    let distant = sample(&mut tracer, &scene, &view, &set)?;
    assert!(distant.beauty.abs_diff_eq(Vec3::splat(1. / 3.), 0.001));
    for u in [0., -1., 2.] {
        set.bind(node, vec![[u, 0.]; 6], maps)?;
        let seam = sample(&mut tracer, &scene, &view, &set)?;
        assert!(seam.albedo.abs_diff_eq(Vec3::splat(0.5), 0.001));
    }
    let mut relief = RgbaImage::new(2, 1);
    relief.put_pixel(1, 0, Rgba([255; 4]));
    let height = set.insert(relief, TextureEncoding::Linear)?;
    set.bind(
        node,
        coords(1.),
        MaterialMaps {
            bump: Some((height, 0.5)),
            ..Default::default()
        },
    )?;
    let bumped = sample(&mut tracer, &scene, &view, &set)?;
    assert!(bumped.normal.abs_diff_eq(Vec3::new(-0.5, -1., 0.).normalize(), 0.001));
    let cleared = sample(&mut tracer, &scene, &view, &TextureSet::default())?;
    assert!(cleared.normal.abs_diff_eq(-Vec3::Y, 1e-5));
    assert_eq!(cleared.albedo, Vec3::ONE);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn mapped_metal_matches_constant_metal_under_lighting() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut scene, node, view) = panel();
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut set = TextureSet::default();
    let white = set.insert(solid([255; 3]), TextureEncoding::Linear)?;
    set.bind(
        node,
        coords(1.),
        MaterialMaps {
            metallic: Some(white),
            ..Default::default()
        },
    )?;
    scene.node_mut(node).material = Material {
        metallic: 0.,
        ..Material::paint([190, 140, 90])
    };
    let mapped = sample(&mut tracer, &scene, &view, &set)?;
    scene.node_mut(node).material.metallic = 1.;
    let constant = sample(&mut tracer, &scene, &view, &TextureSet::default())?;
    assert!(mapped.beauty.max_element() > 0.);
    assert!(mapped.beauty.abs_diff_eq(constant.beauty, 1e-5));
    assert_eq!(mapped.diffuse, Vec3::ZERO);
    Ok(())
}
