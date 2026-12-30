//! Generate phase 4–6 captures and record linear convergence on a fixed camera.
use anyhow::{Result, ensure};
use athena_prism::{
    capture::{Headless, read_texture},
    raytracing::path::{PathTracer, Settings},
    samples::path,
};
use std::{path::Path, time::Instant};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let directory = args.next().unwrap_or_else(|| {
        "target/path-studio".into()
    });
    let directory = Path::new(&directory);
    let count: u32 = match args.next() {
        Some(arg) => arg.to_string_lossy().parse()?,
        None => 256,
    };
    ensure!((16..=65536).contains(&count), "expected 16..=65536 samples");
    std::fs::create_dir_all(directory)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("{} {:?}", gpu.info.name, gpu.info.backend);
    for (name, size, (mut model, lighting)) in [
        ("cornell", [640, 640], path::cornell()),
        ("laboratory", [1080, 540], path::laboratory()?),
        ("bearing", [960, 640], path::product()?),
    ] {
        model.prepare_frame(size, false);
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        let settings = Settings {
            bounces: 8,
            ..Default::default()
        };
        if name == "cornell" {
            let direct = Settings {
                bounces: 1,
                ..settings
            };
            let image = tracer.render(&model.scene, &model.view, size, direct, 64)?;
            read_texture(&gpu.device, &gpu.queue, &image.image)?.save(directory.join("direct.png"))?;
        }
        tracer.reset();
        let mut elapsed = 0.0;
        for goal in [1, 16, count] {
            if tracer.samples() >= goal {
                continue;
            }
            let start = Instant::now();
            let frame = loop {
                let batch = (goal - tracer.samples()).min(8);
                let image = tracer.accumulate(&model.scene, &model.view, size, settings, batch)?;
                if tracer.samples() == goal {
                    break image;
                }
                if tracer.samples().is_multiple_of(32) {
                    gpu.device.poll(wgpu::Maintain::Wait);
                }
            };
            gpu.device.poll(wgpu::Maintain::Wait);
            elapsed += start.elapsed().as_secs_f64();
            let linear = tracer.read_linear()?;
            let mut sum = 0.0;
            for pixel in &linear {
                sum += f64::from(pixel[1]);
            }
            println!("{name} {goal} spp {elapsed:.3} s, mean green {:.6}", sum / linear.len() as f64);
            let file = directory.join(format!("{name}-{goal}.png"));
            read_texture(&gpu.device, &gpu.queue, &frame.image)?.save(file)?;
        }
    }
    Ok(())
}
