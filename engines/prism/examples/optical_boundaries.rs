//! Thick-walled vessels. The fill intentionally extends inside the glass.
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, Scene, View,
    capture::Headless,
    geometry::{Surface, solids},
    raytracing::path::{Bsdf, Lighting, PathTracer, Sampling, Settings},
    samples::path,
};
use std::path::PathBuf;

fn medium(ior: f32, absorption: [f32; 3], priority: u16) -> Bsdf {
    Bsdf::Boundary {
        ior,
        absorption,
        scattering: 0.,
        rough: false,
        priority,
    }
}

fn vessel(scene: &mut Scene, lights: &mut Lighting, origin: DVec3, h: f32, fill: f32, tint: [f32; 3]) {
    let wall = solids::lathe(
        &[
            (0., 0.),
            (0.445, 0.),
            (0.474, 0.015),
            (0.485, 0.05),
            (0.518, h - 0.013),
            (0.514, h - 0.004),
            (0.505, h),
            (0.490, h),
            (0.481, h - 0.009),
            (0.447, 0.164),
            (0.432, 0.132),
            (0.405, 0.123),
            (0., 0.123),
        ],
        192,
    );
    let water = solids::lathe(
        &[
            (0., 0.084),
            (0.462, 0.084),
            (0.487, fill + 0.026),
            (0.458, fill + 0.014),
            (0.446, fill + 0.004),
            (0.423, fill),
            (0., fill),
        ],
        192,
    );
    let clear = Material::paint([255; 3]);
    for (name, shape, optics) in [
        ("Borosilicate", wall, medium(1.47, [0.14, 0.035, 0.02], 20)),
        ("Liquid", water, medium(1.333, tint, 10)),
    ] {
        let mesh = scene.add_mesh(shape);
        let id = scene.add(name, Some(mesh), None, DMat4::from_translation(origin), clear);
        lights.materials.insert(id, optics);
    }
    let sphere = scene.add_mesh(solids::sphere_mesh(1., 80));
    for (x, y, z, r) in [
        (-0.23, -0.20, 0.78, 0.069),
        (0.19, -0.12, 0.53, 0.104),
        (0.11, -0.14, 0.84, 0.036),
        (-0.17, -0.2, 0.63, 0.029),
        (0.26, 0.05, 0.76, 0.024),
    ] {
        let p = origin + DVec3::new(x, y, z * f64::from(fill));
        let transform = DMat4::from_translation(p) * DMat4::from_scale(DVec3::splat(r));
        let id = scene.add("Air", Some(sphere), None, transform, clear);
        lights.materials.insert(id, medium(1., [0.; 3], 30));
    }
}

fn scene() -> Result<(Scene, Lighting, View)> {
    let mut scene = Scene::default();
    let mut lights = path::studio()?;
    for i in -13..=13 {
        let x = i as f32 * 0.25;
        let mut panel = Surface::default();
        let mut start = Vec3::new(x, -6., 0.001);
        let mut width = Vec3::X * 0.013;
        let mut length = Vec3::new(-1.7, 15., 0.);
        let mut color = [193, 156, 95];
        if i == -13 {
            start = Vec3::new(-40., -40., 0.);
            width = Vec3::X * 80.;
            length = Vec3::Y * 80.;
            color = [53, 65, 78];
        }
        panel.flat([start, start + width, start + width + length, start + length]);
        let mesh = scene.add_mesh(panel.finish());
        scene.add(
            "Table",
            Some(mesh),
            None,
            DMat4::IDENTITY,
            Material {
                roughness: 0.37,
                metallic: 0.,
                ..Material::paint(color)
            },
        );
    }
    vessel(&mut scene, &mut lights, DVec3::new(-0.59, 0.16, 0.), 1.51, 1.03, [2.45, 0.36, 0.16]);
    vessel(&mut scene, &mut lights, DVec3::new(0.57, -0.11, 0.), 1.04, 0.69, [0.15, 1.18, 4.2]);
    let view = View::new(Camera {
        target: DVec3::new(0., 0., 0.7),
        radius: 1.52,
        azimuth: -1.39,
        elevation: 0.27,
        zoom: 1.49,
        perspective: true,
    });
    Ok((scene, lights, view))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let output = PathBuf::from(args.next().unwrap_or_else(|| {
        "target/optical-boundaries.png".into()
    }));
    let samples = match args.next() {
        Some(value) => value.to_string_lossy().parse::<u32>()?,
        None => 256,
    };
    let (scene, lighting, view) = scene()?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let settings = Settings {
        bounces: 18,
        ..Default::default()
    };
    tracer.render(&scene, &view, [1280, 800], settings, samples)?;
    let film = tracer.read_film()?;
    film.write_png(&output, &film.spatial(), view.exposure)?;
    Ok(())
}
