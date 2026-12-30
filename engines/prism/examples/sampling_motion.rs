//! Compare spatial and reprojected error against the same moving reference.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    capture::Headless,
    raytracing::path::{PatchTemporal, PathTracer, SampleSequence, Sampling, Settings},
    samples::path,
};
use std::path::PathBuf;

const FRAMES: u32 = 16;

#[derive(Default)]
struct Errors {
    previous: Vec<Vec3>,
    squared: f64,
    changes: f64,
    channels: usize,
}

impl Errors {
    fn measure(&mut self, image: &[Vec3], target: &[Vec3]) {
        let mut residual = Vec::with_capacity(target.len());
        for (i, (value, truth)) in image.iter().zip(target).enumerate() {
            let error = value - truth;
            self.squared += error.as_dvec3().length_squared();
            if let Some(prior) = self.previous.get(i) {
                self.changes += (error - prior).as_dvec3().length_squared();
            }
            residual.push(error);
        }
        self.channels += 3 * residual.len();
        self.previous = residual;
    }

    fn rmse(&self) -> f64 {
        (self.squared / self.channels as f64).sqrt()
    }

    fn flicker(&self) -> f64 {
        (self.changes / (self.channels - 3 * self.previous.len()) as f64).sqrt()
    }
}

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let folder = match std::env::args_os().nth(1) {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from("target/phase23/motion"),
    };
    std::fs::create_dir_all(&folder)?;
    println!("scene,spatial_rmse,temporal_rmse,spatial_delta,temporal_delta,accepted_pct,invalid,mean_spp,adaptive_rmse,fixed_rmse,adaptive_filtered,fixed_filtered");
    for scene in ["cornell", "product", "glass"] {
        let (mut model, lighting) = match scene {
            "cornell" => path::cornell(),
            "product" => path::product()?,
            _ => path::glass()?,
        };
        let size = [288, 216];
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        let mut temporal = PatchTemporal::default();
        let mut spatial_error = Errors::default();
        let mut temporal_error = Errors::default();
        let mut adaptive_error = Errors::default();
        let mut fixed_error = Errors::default();
        let mut adaptive_filtered = Errors::default();
        let mut fixed_filtered = Errors::default();
        let mut paths = 0_u64;
        let mut accepted = 0_u64;
        let mut invalid = 0_u64;
        let azimuth = model.view.camera.azimuth;
        let block = model.scene.draws().last().unwrap().id;
        let initial = model.scene.node(block).local;
        for frame in 0..FRAMES {
            let t = f64::from(frame) / f64::from(FRAMES - 1);
            if scene == "cornell" {
                let x = 0.24 * (std::f64::consts::TAU * t).sin();
                model.scene.node_mut(block).local = DMat4::from_translation(DVec3::X * x) * initial;
            } else {
                model.view.camera.azimuth = azimuth + 0.18 * t;
            }
            model.prepare_frame(size, false);
            let mut settings = Settings {
                bounces: 12,
                seed: 0x375e89,
                mis: true,
            };
            tracer.set_sequence(SampleSequence::Independent)?;
            tracer.set_sampling(Some(Sampling::Fixed))?;
            tracer.render(&model.scene, &model.view, size, settings, 1024)?;
            let reference = tracer.read_film()?;
            let target = reference.beauty();
            tracer.set_sequence(SampleSequence::Halton)?;
            settings.seed = 17 + frame * 65537;
            tracer.render(&model.scene, &model.view, size, settings, 16)?;
            let mut film = tracer.read_film()?;
            let spatial = film.spatial_patch();
            let result = temporal.filter(&mut film);
            if frame == 0 {
                ensure!(spatial == result);
            }
            for p in film.pixels() {
                if p.accepted {
                    ensure!(frame > 0 && p.motion_valid, "invalid reprojection");
                    accepted += 1;
                }
                if frame > 0 && !p.motion_valid {
                    invalid += 1;
                }
            }
            spatial_error.measure(&spatial, &target);
            temporal_error.measure(&result, &target);
            let exposure = model.view.exposure;
            for (label, data) in [("reference", &target), ("spatial", &spatial), ("temporal", &result)] {
                let name = format!("{scene}-{label}-{frame:02}.png");
                film.write_png(&folder.join(name), data, exposure)?;
            }
            tracer.render(&model.scene, &model.view, size, settings, 128)?;
            let fixed = tracer.read_film()?;
            fixed_error.measure(&fixed.beauty(), &target);
            fixed_filtered.measure(&fixed.spatial_patch(), &target);
            tracer.set_sampling(Some(Sampling::Adaptive {
                minimum: 32,
                relative: 0.06,
                absolute: 0.0005,
            }))?;
            tracer.render(&model.scene, &model.view, size, settings, 128)?;
            let adaptive = tracer.read_film()?;
            for p in adaptive.pixels() {
                ensure!((32..=128).contains(&p.samples) && p.samples.is_multiple_of(8));
                paths += u64::from(p.samples);
            }
            adaptive_error.measure(&adaptive.beauty(), &target);
            adaptive_filtered.measure(&adaptive.spatial_patch(), &target);
        }
        let count = f64::from(size[0] * size[1]);
        let rate = 100. * accepted as f64 / (count * f64::from(FRAMES - 1));
        let mean = paths as f64 / (count * f64::from(FRAMES));
        println!(
            "{scene},{:.6},{:.6},{:.6},{:.6},{rate:.2},{invalid},{mean:.2},{:.6},{:.6},{:.6},{:.6}",
            spatial_error.rmse(),
            temporal_error.rmse(),
            spatial_error.flicker(),
            temporal_error.flicker(),
            adaptive_error.rmse(),
            fixed_error.rmse(),
            adaptive_filtered.rmse(),
            fixed_filtered.rmse()
        );
    }
    Ok(())
}
