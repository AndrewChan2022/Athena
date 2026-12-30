//! Export the actual Prism triangle stream, render the common fixture and profile native workloads.
use anyhow::Result;
use glam::{DMat4, DVec3};
use athena_prism::{
    AntiAliasing, LineMode, Material, Renderer, Scene, Viewport,
    capture::Headless, geometry::solids, samples::demo::{self, Model},
};
use std::{fs, io::Write, path::Path, time::Instant};

fn ring(root: &Path) -> Result<Model> {
    let profile = [(26., -8.), (50., -8.), (50., 8.), (26., 8.)];
    let mesh = solids::lathe(&profile, 256);
    let mut binary = fs::File::create(root.join("ring.bin"))?;
    for vertex in mesh.vertices() {
        for value in vertex.position.into_iter().chain(vertex.normal) {
            binary.write_all(&value.to_le_bytes())?;
        }
    }
    let mut scene = Scene::default();
    let part = scene.add_mesh(mesh);
    let material = Material {
        roughness: 0.36,
        metallic: 0.,
        ..Material::paint([160, 182, 204])
    };
    scene.add("Ring", Some(part), None, DMat4::IDENTITY, material);
    let mut model = Model::new(scene);
    let view = &mut model.view;
    view.camera.target = DVec3::ZERO;
    view.camera.radius = 75.;
    view.camera.zoom = 1.5;
    view.camera.azimuth = -std::f64::consts::FRAC_PI_4;
    view.camera.elevation = (1. / 3_f64.sqrt()).asin();
    view.aa = AntiAliasing::Msaa4;
    view.lines.mode = LineMode::Features;
    view.ao = false;
    view.shadows = false;
    view.edges = 0.;
    Ok(model)
}

fn main() -> Result<()> {
    let folder = std::env::args().nth(1).unwrap_or_else(|| {
        String::from("target/reference/current")
    });
    let root = Path::new(&folder);
    fs::create_dir_all(root)?;
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    println!("{} {:?}", gpu.info.name, gpu.info.backend);
    let mut csv = fs::File::create(root.join("prism.csv"))?;
    writeln!(csv, "scene,frame,pass,gpu_ms")?;
    for name in ["ring", "edges", "coupling", "contours", "materials", "selective", "ghost"] {
        let mut model = match name {
            "ring" | "edges" => ring(root)?,
            "selective" => demo::build("coupling")?,
            _ => demo::build(name)?,
        };
        model.view.aa = AntiAliasing::Msaa4;
        if name == "edges" {
            model.view.edges = 0.55;
        }
        if name == "selective" {
            model.view.aa = AntiAliasing::Selective4;
        }
        let size = if matches!(name, "ring" | "edges") {
            [800, 600]
        } else {
            [1920, 1080]
        };
        let mut port = Viewport::default();
        let mut times = Vec::new();
        for i in 0..41 {
            let profile = gpu.profile(&renderer, &model.scene, &model.view, size, &mut port)?;
            if i >= 10 {
                let mut total = 0.;
                for (pass, time) in profile {
                    writeln!(csv, "{name},{},{pass},{time:.7}", i - 10)?;
                    total += time;
                }
                times.push(total);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("{name}: {:.4} ms GPU median, {:.4} ms p95", times[15], times[29]);
        gpu.read(&port)?.save(root.join(format!("{name}.png")))?;
        if name == "ring" {
            let mut wall = Vec::new();
            for _ in 0..11 {
                let start = Instant::now();
                for _ in 0..12 {
                    renderer.render(&model.scene, &model.view, size, &mut port)?;
                }
                gpu.device.poll(wgpu::Maintain::Wait);
                wall.push(start.elapsed().as_secs_f64() * 1000. / 12.);
            }
            wall.drain(..2);
            wall.sort_by(f64::total_cmp);
            fs::write(root.join("wall-ms.txt"), format!("{:.6}\n", wall[4]))?;
        }
    }
    Ok(())
}
