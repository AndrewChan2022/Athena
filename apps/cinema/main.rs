//! Cinema shot selection and offline production commands built on Athena.
use athena::{camera, scene};

#[path = "projects/morning/legacy/mod.rs"]
mod legacy;
#[path = "projects/morning/shots.rs"]
mod shots;

#[cfg(feature = "rt")]
#[path = "projects/morning/mod.rs"]
mod offline;

use anyhow::{Result, ensure};
use athena_prism::capture::read_texture;
use impulse_fields::{Field, Fields, STEPS};
use legacy::Cinema;
use shots::Shot;
use std::path::PathBuf;

const FPS: u32 = 24;
const FRAMES: u32 = 4 * FPS;
const NAMES: [&str; 7] = ["impact", "hammer", "pencils", "splash", "bubbles", "candle", "dawn"];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(name) = args.first() else {
        anyhow::bail!(
            "cinema <all|impact|hammer|pencils|splash|bubbles|candle|dawn> <all|frame 0-95> [width] [rays] [directory]\nWith --features rt use cinema bake, cinema path or cinema study for offline path tracing"
        );
    };
    if matches!(name.as_str(), "bake" | "path" | "study" | "develop") {
        #[cfg(feature = "rt")]
        return offline::run(&args);
        #[cfg(not(feature = "rt"))]
        anyhow::bail!("rebuild cinema with --features rt");
    }
    ensure!(name == "all" || NAMES.contains(&name.as_str()), "unknown scene");
    let single = match args.get(1).map(String::as_str) {
        Some("all") | None => None,
        Some(s) => Some(s.parse::<u32>()?),
    };
    let width = args.get(2).map(String::as_str).unwrap_or("1280").parse::<u32>()?;
    let rays = args.get(3).map(String::as_str).unwrap_or("12").parse::<u32>()?;
    let directory = PathBuf::from(args.get(4).map(String::as_str).unwrap_or("target/cinema"));
    ensure!(
        (160..=2560).contains(&width) && width.is_multiple_of(16),
        "width must be 160..2560 in steps of 16"
    );
    ensure!(
        (1..=64).contains(&rays) && single.unwrap_or(0) < FRAMES && args.len() <= 5,
        "invalid samples or frame"
    );
    std::fs::create_dir_all(&directory)?;
    let cinema = Cinema::open([width, width * 9 / 16])?;
    let device = &cinema.gpu.device;
    let queue = &cinema.gpu.queue;
    for (index, scene_name) in NAMES.iter().enumerate() {
        if name != "all" && name != scene_name {
            continue;
        }
        let id = (index + 1) as u32;
        let mut scene = Shot::new(id);
        let mut fields = Fields::new(device);
        let start = std::time::Instant::now();
        for i in 0..FRAMES {
            if let Some(f) = single
                && i != f
            {
                continue;
            }
            let shutter = if rays.is_multiple_of(8) && (id == 1 || id == 2) {
                8
            } else if rays.is_multiple_of(4) {
                4
            } else if rays.is_multiple_of(2) {
                2
            } else {
                1
            };
            for sub in 0..shutter {
                let t = (i as f32 + sub as f32 * 0.5 / shutter as f32) / FPS as f32;
                let field_time = if id == 4 {
                    shots::splash_time(t)
                } else {
                    t
                };
                let step = (field_time * STEPS as f32).round() as u32;
                let mut drops = Vec::new();
                if id == 4 {
                    fields.advance(device, queue, Field::Splash, step);
                    drops = cinema.spray(&fields);
                } else if id == 6 {
                    fields.advance(device, queue, Field::Fire, step + 80);
                }
                let (mut objects, cam) = scene.sample(t, &drops);
                cinema.expose(&mut objects, cam, &fields, [sub, shutter, rays / shutter]);
            }
            let path = directory.join(format!("{scene_name}-{i:03}.png"));
            read_texture(device, queue, &cinema.image)?.save(path)?;
            if single.is_some() || (i + 1) % 24 == 0 {
                eprintln!("{scene_name} {i} {:?}", start.elapsed());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod checks;
