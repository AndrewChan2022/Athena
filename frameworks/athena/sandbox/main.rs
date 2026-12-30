//! Render a repeatable slow-motion drop or inspect a single simulation tick.
use athena::fixtures::drop_scene;
mod stage;

use anyhow::{Result, ensure};
use drop_scene::DropScene;
use athena_impulse::HZ;
use athena_prism::{Renderer, Viewport, capture::Headless};
use stage::Stage;
use std::path::PathBuf;

const FPS: u32 = 60;
const SLOWDOWN: u32 = 4;
const FRAME_COUNT: u32 = 300;

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1).peekable();
    let rt = args.next_if(|s| {
        s == "--rt"
    }).is_some();
    let folder = match args.next() {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from("target/impact"),
    };
    let frame = match args.next() {
        Some(value) => Some(value.to_string_lossy().parse::<u32>()?),
        None => None,
    };
    ensure!(args.next().is_none(), "usage: impulse-effects [--rt] [output-directory] [frame]");
    let frames = match frame {
        Some(index) => {
            ensure!(index < FRAME_COUNT, "frame must be in 0..{FRAME_COUNT}");
            index..index + 1
        }
        None => 0..FRAME_COUNT,
    };
    std::fs::create_dir_all(&folder)?;
    if rt {
        #[cfg(feature = "rt")]
        return ray_capture(&folder, frames);
        #[cfg(not(feature = "rt"))]
        anyhow::bail!("rebuild with --features rt");
    }
    let gpu = pollster::block_on(Headless::open())?;
    eprintln!("Prism on {} at {FPS} fps, {SLOWDOWN}x slow motion", gpu.info.name);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    let mut simulation = DropScene::new();
    let mut stage = Stage::new(&simulation);
    for i in frames {
        let tick = u64::from(i) * u64::from(HZ) / u64::from(FPS * SLOWDOWN);
        simulation.advance_to(tick);
        stage.update(&simulation);
        renderer.render(&stage.scene, &stage.view, [1280, 720], &mut port)?;
        gpu.read(&port)?.save(folder.join(format!("impact-{i:04}.png")))?;
        if i % FPS == 0 || frame.is_some() {
            eprintln!("frame {i} tick {tick} particles {}", simulation.dust.live().len());
        }
    }
    Ok(())
}

#[cfg(feature = "rt")]
fn ray_capture(folder: &std::path::Path, frames: std::ops::Range<u32>) -> Result<()> {
    use athena_prism::{capture::read_texture, raytracing};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut renderer = raytracing::Renderer::new(&gpu.device, &gpu.queue)?;
    let mut simulation = DropScene::new();
    let mut stage = Stage::new(&simulation);
    stage.use_ray_occlusion();
    let settings = raytracing::Settings {
        samples: 64,
        ..Default::default()
    };
    for i in frames {
        let tick = u64::from(i) * u64::from(HZ) / u64::from(FPS * SLOWDOWN);
        simulation.advance_to(tick);
        stage.update(&simulation);
        let frame = renderer.render(&stage.scene, &stage.view, [1280, 720], settings)?;
        read_texture(&gpu.device, &gpu.queue, &frame.image)?
            .save(folder.join(format!("impact-rt-{i:04}.png")))?;
        eprintln!("Prism RT tick {tick} · {:?}", frame.stats);
    }
    Ok(())
}
