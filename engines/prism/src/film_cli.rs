//! Offline-only output controls. The default capture still uses the GPU display buffer.
use crate::{PathCapture, demo};
use anyhow::{Result, ensure};
use athena_prism::{
    capture::Headless,
    raytracing::path::{ColorSpace, Motion, PathTracer, Sampling, Temporal},
};
use std::path::{Path, PathBuf};

pub struct Delivery {
    pub adaptive: Option<f32>,
    pub filter: String,
    pub oidn: Option<PathBuf>,
    pub space: Option<String>,
}

impl Delivery {
    pub fn enabled(&self, file: &str) -> bool {
        self.adaptive.is_some()
            || self.filter != "none"
            || self.oidn.is_some()
            || self.space.is_some()
            || file.to_ascii_lowercase().ends_with(".exr")
    }
}

pub fn run(
    gpu: &Headless,
    mut model: demo::Model,
    path: PathCapture,
    size: [u32; 2],
    samples: u32,
    frames: usize,
    output: &str,
) -> Result<()> {
    let options = path.delivery;
    let exr = output.to_ascii_lowercase().ends_with(".exr") || (frames > 1 && options.space.is_some());
    ensure!(exr || options.space.is_none(), "--color-space requires an EXR output");
    ensure!(frames > 1 || exr || output.to_ascii_lowercase().ends_with(".png"), "use PNG or EXR");
    ensure!(
        matches!(options.filter.as_str(), "none" | "spatial" | "svgf" | "oidn"),
        "choose none, spatial, svgf or oidn"
    );
    ensure!(
        (options.filter == "oidn") == options.oidn.is_some(),
        "use --denoise oidn with --oidn PATH_TO_oidnDenoise"
    );
    let space = match options.space.as_deref().unwrap_or("srgb") {
        "srgb" => ColorSpace::LinearSrgb,
        "acescg" => ColorSpace::AcesCg,
        _ => anyhow::bail!("choose srgb or acescg"),
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, path.lighting)?;
    tracer.set_automatic_caustics(path.automatic);
    tracer.set_light_paths(path.light_paths)?;
    tracer.set_lens(path.lens)?;
    let mode = match options.adaptive {
        Some(relative) => Sampling::Adaptive {
            minimum: 32,
            relative,
            absolute: 0.0005,
        },
        None => Sampling::Fixed,
    };
    tracer.set_sampling(Some(mode))?;
    let mut temporal = Temporal::default();
    let mut motion = Motion::default();
    if frames > 1 {
        std::fs::create_dir_all(output)?;
    }
    for i in 0..frames {
        if frames > 1 && model.animated() {
            model.seek(i as f64 / frames as f64);
        }
        model.prepare_frame(size, false);
        let mut settings = path.settings;
        settings.seed = settings.seed.wrapping_add((i as u32).wrapping_mul(65537));
        tracer.render(&model.scene, &model.view, size, settings, samples)?;
        let mut film = tracer.read_film()?;
        if exr && options.filter != "svgf" {
            motion.update(&mut film);
        }
        let rgb = match options.filter.as_str() {
            "spatial" => film.spatial(),
            "svgf" => temporal.filter(&mut film),
            "oidn" => film.oidn(options.oidn.as_deref().expect("validated executable"))?,
            _ => film.beauty(),
        };
        let mut file = PathBuf::from(output);
        if frames > 1 {
            let extension = match exr {
                true => "exr",
                false => "png",
            };
            file = Path::new(output).join(format!("frame-{i:05}.{extension}"));
        }
        if exr {
            film.write_exr(&file, &rgb, space)?;
        } else {
            film.write_png(&file, &rgb, model.view.exposure)?;
        }
        let mut rays = 0u64;
        for pixel in film.pixels() {
            rays += u64::from(pixel.samples);
        }
        println!(
            "{} · {:.2} mean spp · {samples} maximum",
            file.display(),
            rays as f64 / film.pixels().len() as f64
        );
    }
    Ok(())
}
