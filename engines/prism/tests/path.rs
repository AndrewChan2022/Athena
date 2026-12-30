#![cfg(feature = "rt")]
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, Scene, View,
    capture::Headless,
    geometry::Surface,
    raytracing::path::{Bsdf, Environment, Lighting, PathTracer, Rectangle, Settings},
};

fn receiver() -> (Scene, View) {
    let mut scene = Scene::default();
    let mut plane = Surface::default();
    plane.flat([
        Vec3::new(-2., 0., -2.),
        Vec3::new(2., 0., -2.),
        Vec3::new(2., 0., 2.),
        Vec3::new(-2., 0., 2.),
    ]);
    let mesh = scene.add_mesh(plane.finish());
    scene.add("diffuse", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    });
    (scene, view)
}

fn mean(rgb: &[[f32; 3]]) -> f32 {
    let mut sum = 0.0;
    for color in rgb {
        sum += f64::from(color[0]);
    }
    (sum / rgb.len() as f64) as f32
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn white_furnace_and_progressive_history() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut scene, mut view) = receiver();
    let id = scene.draws()[0].id;
    let mut lights = Lighting {
        environment: Environment::new([8, 4], vec![[2., 1., 0.5]; 32])?,
        ..Default::default()
    };
    lights.materials.insert(id, Bsdf::Lambert);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    let settings = Settings::default();
    let size = [65, 63];
    let frame = tracer.render(&scene, &view, size, settings, 16)?;
    assert_eq!(frame.stats.blas_builds, 1);
    assert_eq!(frame.stats.tlas_builds, 1);
    let reference = tracer.read_linear()?;
    let red = mean(&reference);
    println!("white furnace red {red}, expected 2");
    assert!((red - 2.).abs() < 0.025);
    tracer.reset();
    tracer.accumulate(&scene, &view, size, settings, 5)?;
    tracer.accumulate(&scene, &view, size, settings, 11)?;
    assert_eq!(tracer.samples(), 16);
    assert_eq!(reference, tracer.read_linear()?);
    view.exposure = 0.25;
    tracer.accumulate(&scene, &view, size, settings, 1)?;
    assert_eq!(tracer.samples(), 17);
    view.camera.zoom = 1.2;
    tracer.accumulate(&scene, &view, size, settings, 1)?;
    assert_eq!(tracer.samples(), 1);
    scene.node_mut(id).material.color = [0; 3];
    tracer.accumulate(&scene, &view, size, settings, 2)?;
    assert_eq!(tracer.samples(), 2);
    assert_eq!(mean(&tracer.read_linear()?), 0.);
    Ok(())
}

fn variance(rgb: &[[f32; 3]]) -> f32 {
    let average = mean(rgb);
    let mut total = 0.;
    for color in rgb {
        total += (color[0] - average).powi(2);
    }
    total / rgb.len() as f32
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn area_light_agrees_with_quadrature_and_reduces_variance() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (scene, mut view) = receiver();
    view.camera.zoom = 1000.;
    let mut lighting = Lighting::default();
    lighting.materials.insert(scene.draws()[0].id, Bsdf::Lambert);
    lighting.lights.push(Rectangle {
        center: DVec3::new(0.8, -1., 0.),
        u: -Vec3::X * 0.4,
        v: Vec3::Z * 0.6,
        radiance: Vec3::splat(12.),
    });
    // Rectangle is parallel to a white Lambertian receiver at unit distance.
    let mut expected = 0.0;
    for i in 0..256 {
        for j in 0..256 {
            let x = 0.6 + 0.4 * (f64::from(i) + 0.5) / 256.;
            let z = -0.3 + 0.6 * (f64::from(j) + 0.5) / 256.;
            expected += 12. * 0.24 / (std::f64::consts::PI * 65536. * (1. + x * x + z * z).powi(2));
        }
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let mut settings = Settings {
        bounces: 1,
        mis: false,
        ..Default::default()
    };
    tracer.accumulate(&scene, &view, [129, 127], settings, 16)?;
    let naive = tracer.read_linear()?;
    settings.mis = true;
    tracer.accumulate(&scene, &view, [129, 127], settings, 16)?;
    assert_eq!(tracer.samples(), 16);
    let mis = tracer.read_linear()?;
    println!(
        "area integral {expected}, BSDF {} MIS {}, variance {} vs {}",
        mean(&naive),
        mean(&mis),
        variance(&naive),
        variance(&mis)
    );
    assert!((mean(&mis) - expected as f32).abs() < 0.003);
    assert!((mean(&naive) - expected as f32).abs() < 0.02);
    assert!(variance(&mis) < variance(&naive) * 0.02);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn glass_fresnel_and_ggx_furnace() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut scene, view) = receiver();
    let id = scene.draws()[0].id;
    let mut light = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    light.materials.insert(
        id,
        Bsdf::Glass {
            ior: 1.5,
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, light)?;
    let settings = Settings::default();
    tracer.accumulate(&scene, &view, [128, 128], settings, 16)?;
    let glass = mean(&tracer.read_linear()?);
    // Single air-to-glass interface. Normal incidence reflectance is 4%.
    let expected = 0.04 + 0.96 / 2.25;
    assert!((glass - expected).abs() < 0.005, "{glass}");
    let light = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, light)?;
    let m = &mut scene.node_mut(id).material;
    m.metallic = 1.;
    m.roughness = 0.2;
    tracer.accumulate(&scene, &view, [128, 128], settings, 16)?;
    let metal = mean(&tracer.read_linear()?);
    println!("glass {glass} vs {expected}, white conductor {metal}");
    assert!((0.98..=1.005).contains(&metal));
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn hdr_hotspot_and_indirect_bounce() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (scene, view) = receiver();
    let mut cells = vec![image::Rgb([0.; 3]); 16 * 8];
    // Negative Y is in front of the test receiver.
    cells[3 * 16 + 12] = image::Rgb([32., 4., 1.]);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/path-tests");
    std::fs::create_dir_all(&dir)?;
    let file = dir.join("single-texel.hdr");
    image::codecs::hdr::HdrEncoder::new(std::fs::File::create(&file)?).encode(&cells, 16, 8)?;
    let mut light = Lighting {
        environment: Environment::load_hdr(&file)?,
        ..Default::default()
    };
    light.materials.insert(scene.draws()[0].id, Bsdf::Lambert);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, light)?;
    let mut settings = Settings {
        mis: false,
        ..Default::default()
    };
    tracer.accumulate(&scene, &view, [128, 128], settings, 16)?;
    let naive = tracer.read_linear()?;
    settings.mis = true;
    tracer.accumulate(&scene, &view, [128, 128], settings, 16)?;
    let mis = tracer.read_linear()?;
    println!(
        "HDR BSDF {} MIS {}, variance {} vs {}",
        mean(&naive),
        mean(&mis),
        variance(&naive),
        variance(&mis)
    );
    assert!(mean(&mis) > 1.3 && (mean(&mis) - mean(&naive)).abs() < 0.08);
    assert!(variance(&mis) < variance(&naive) * 0.01);
    let (model, lights) = athena_prism::samples::path::cornell();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    settings.bounces = 1;
    tracer.accumulate(&model.scene, &model.view, [80, 80], settings, 16)?;
    let direct = mean(&tracer.read_linear()?);
    settings.bounces = 6;
    tracer.accumulate(&model.scene, &model.view, [80, 80], settings, 16)?;
    let bounced = mean(&tracer.read_linear()?);
    println!("Cornell red, direct {direct}, six bounces {bounced}");
    assert!(bounced > direct * 1.1);
    Ok(())
}

#[test]
fn reject_invalid_environment() {
    assert!(Environment::new([0, 1], Vec::new()).is_err());
    assert!(Environment::new([1, 2], vec![[0.; 3]]).is_err());
    assert!(Environment::new([1, 1], vec![[f32::NAN; 3]]).is_err());
    assert!(Environment::new([1, 1], vec![[-1.; 3]]).is_err());
}
