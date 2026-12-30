//! Render the same polished gear assembly for all ray-query passes.
use anyhow::Result;
use athena_prism::{
    Material,
    capture::{Headless, read_texture},
    raytracing::{Pass, Renderer, Settings},
    samples::demo::{self, Model},
};
use std::{path::Path, time::Instant};

fn assembly() -> Result<Model> {
    let mut model = demo::build("shadow")?;
    for draw in model.scene.draws() {
        let node = model.scene.node_mut(draw.id);
        let mut metal = Material::metal(node.material.color);
        metal.metallic = 0.94;
        metal.roughness = 0.16;
        match node.name.as_str() {
            "Spur gear" => {
                if draw.transform.w_axis.x < 0.0 {
                    metal.color = [164, 194, 214];
                } else {
                    metal.color = [240, 174, 88];
                }
            }
            "Base" => {
                metal.color = [65, 82, 104];
                metal.roughness = 0.24;
                metal.metallic = 0.68;
            }
            _ => {}
        }
        node.material = metal;
    }
    model.view.camera.perspective = true;
    model.view.camera.azimuth = -1.14;
    model.view.camera.elevation = 0.62;
    model.view.camera.zoom = 1.21;
    model.view.camera.target.z -= 0.48;
    model.view.background = [19, 26, 38];
    model.view.key = [-0.53, -0.8, 0.88];
    Ok(model)
}

fn main() -> Result<()> {
    let dir = std::env::args_os().nth(1).unwrap_or_else(|| {
        "target/rt-studio".into()
    });
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut renderer = Renderer::new(&gpu.device, &gpu.queue)?;
    let mut model = assembly()?;
    let size = [1280, 720];
    model.prepare_frame(size, false);
    println!("{} {:?} {size:?}", gpu.info.name, gpu.info.backend);
    for (file, pass) in [
        ("normals", Pass::Normals),
        ("ao", Pass::Occlusion),
        ("shadow", Pass::Shadow),
        ("reflection", Pass::Reflection),
        ("beauty", Pass::Beauty),
    ] {
        let mut settings = Settings {
            pass,
            samples: 4,
            ..Default::default()
        };
        let mut times = Vec::new();
        for iteration in 0..6 {
            let start = Instant::now();
            let frame = renderer.render(&model.scene, &model.view, size, settings)?;
            gpu.device.poll(wgpu::Maintain::Wait);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if iteration == 0 {
                println!("{pass:?} {:?}", frame.stats);
            } else {
                times.push(ms);
            }
        }
        times.sort_by(f64::total_cmp);
        println!("{pass:?} median submit through completion at 4 spp: {:.3} ms", times[2]);
        settings.samples = 64;
        let frame = renderer.render(&model.scene, &model.view, size, settings)?;
        read_texture(&gpu.device, &gpu.queue, &frame.image)?.save(dir.join(format!("{file}.png")))?;
    }
    Ok(())
}
