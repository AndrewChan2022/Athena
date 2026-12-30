//! Aurum. Each exposure advances Impulse and renders the resulting geometry in Prism.
mod simulation;
mod studio;
use anyhow::{Result, ensure};
use athena_prism::{Renderer, Viewport, capture::Headless};
use simulation::{Shot, Simulation};
use std::{path::PathBuf, time::Instant};

const FRAMES: usize = 96;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        (2..=5).contains(&args.len()),
        "aurum <all|bounce|spill|break> <all|0..95> [width] [shutter samples] [output]"
    );
    let name = &args[0];
    ensure!(name == "all" || Shot::ALL.iter().any(|s| s.name() == name), "unknown shot");
    let range = athena::pipeline::frame_range(&args[1], FRAMES as u32)?;
    let range = range.start as usize..range.end as usize;
    let width = args.get(2).map(String::as_str).unwrap_or("1280").parse::<u32>()?;
    let samples = args.get(3).map(String::as_str).unwrap_or("2").parse::<usize>()?;
    ensure!(
        (160..=3840).contains(&width) && width.is_multiple_of(16) && (1..=8).contains(&samples),
        "invalid resolution or shutter samples"
    );
    let dir = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("target/aurum"));
    std::fs::create_dir_all(&dir)?;
    let gpu = pollster::block_on(Headless::open())?;
    eprintln!(
        "Prism on {} at {} x {}, {} shutter samples",
        gpu.info.name,
        width,
        width * 9 / 16,
        samples
    );
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    // Integrate the display-referred samples in linear light.
    let decode: [u32; 256] = std::array::from_fn(|k| {
        let x = k as f64 / 255.0;
        let l = if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        };
        (65535.0 * l).round() as u32
    });
    let encode: Vec<u8> = (0..=65535)
        .map(|k| {
            let l = k as f64 / 65535.0;
            let x = if l <= 0.0031308 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            };
            (255.0 * x).round() as u8
        })
        .collect();
    let mut sum = vec![0u32; (width * width * 9 / 16 * 4) as usize];
    for shot in Shot::ALL {
        if name != "all" && name != shot.name() {
            continue;
        }
        let mut simulation = Simulation::new(shot);
        let mut stage = studio::stage(shot);
        let start = Instant::now();
        for i in range.clone() {
            sum.fill(0);
            let mut image = None;
            for j in 0..samples {
                let phase = (i as f64 + (j as f64 + 0.5) * 0.5 / samples as f64) / FRAMES as f64;
                let tick = (phase * shot.last() as f64).round() as usize;
                let snapshot = simulation.sample(tick)?;
                stage.publish(&snapshot)?;
                let view = studio::view(shot, phase, &snapshot);
                renderer.render(stage.scene(), &view, [width, width * 9 / 16], &mut port)?;
                let pixels = gpu.read(&port)?;
                if samples > 1 {
                    for (acc, &pixel) in sum.iter_mut().zip(pixels.as_raw()) {
                        *acc += decode[pixel as usize];
                    }
                }
                image = Some(pixels);
            }
            let mut image = image.unwrap();
            if samples > 1 {
                for (pixel, &acc) in image.as_mut().iter_mut().zip(&sum) {
                    *pixel = encode[(acc as usize + samples / 2) / samples];
                }
            }
            image.save(dir.join(format!("{}-{i:03}.png", shot.name())))?;
            if i % 24 == 23 || range.len() == 1 {
                eprintln!("{} {i} {:?}", shot.name(), start.elapsed());
            }
        }
    }
    Ok(())
}
