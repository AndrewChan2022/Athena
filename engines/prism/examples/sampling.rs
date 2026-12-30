//! Compare equal path counts against a disjoint, high-sample reference.
use anyhow::{Result, ensure};
use glam::Vec3;
use athena_prism::{
    capture::Headless,
    raytracing::path::{PathTracer, SampleSequence, Sampling, Settings},
    samples::path,
};
use std::{path::PathBuf, time::Instant};

#[derive(Default)]
struct Error {
    squared: f64,
    log_squared: f64,
    energy: f64,
    reference: f64,
    channels: usize,
}

impl Error {
    fn measure(&mut self, image: &[Vec3], reference: &[Vec3]) -> Result<()> {
        ensure!(image.len() == reference.len());
        for (sample, target) in image.iter().zip(reference) {
            ensure!(sample.is_finite() && target.is_finite());
            self.squared += (sample.as_dvec3() - target.as_dvec3()).length_squared();
            for (a, b) in sample.to_array().into_iter().zip(target.to_array()) {
                let delta = f64::from(a).ln_1p() - f64::from(b).ln_1p();
                self.log_squared += delta * delta;
            }
            self.energy += sample.as_dvec3().element_sum();
            self.reference += target.as_dvec3().element_sum();
            self.channels += 3;
        }
        Ok(())
    }

    fn report(&self, scene: &str, sequence: SampleSequence, filter: &str) {
        let n = self.channels as f64;
        let linear = (self.squared / n).sqrt();
        let log = (self.log_squared / n).sqrt();
        let drift = 100. * (self.energy / self.reference - 1.);
        println!("{scene},{sequence:?},{filter},{linear:.6},{log:.6},{drift:.4}");
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let dir = match args.next() {
        Some(folder) => PathBuf::from(folder),
        None => PathBuf::from("target/phase23/study"),
    };
    let samples = match args.next() {
        Some(value) => value.to_string_lossy().parse::<u32>()?,
        None => 16,
    };
    ensure!(
        (1..=1024).contains(&samples) && args.next().is_none(),
        "expected [directory] [1..1024 spp]"
    );
    eprintln!("Study at {samples} spp against 2048 spp, four independent seeds");
    std::fs::create_dir_all(&dir)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("scene,sequence,filter,linear_rmse,log_rmse,rgb_drift_percent");
    for scene in ["cornell", "product", "glass"] {
        let (mut model, lighting) = match scene {
            "cornell" => path::cornell(),
            "product" => path::product()?,
            _ => path::glass()?,
        };
        let size = if scene == "cornell" {
            [320, 320]
        } else {
            [480, 320]
        };
        model.prepare_frame(size, false);
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let mut settings = Settings {
            bounces: 12,
            seed: 0xa482c9,
            mis: true,
        };
        let exposure = model.view.exposure;
        tracer.render(&model.scene, &model.view, size, settings, 2048)?;
        let reference = tracer.read_film()?;
        let target = reference.beauty();
        reference.write_png(&dir.join(format!("{scene}-reference.png")), &target, exposure)?;
        for sequence in [SampleSequence::Independent, SampleSequence::Halton] {
            tracer.set_sequence(sequence)?;
            let mut raw = Error::default();
            let mut spatial = Error::default();
            let mut patch = Error::default();
            let mut elapsed = 0.;
            let mut filtering = 0.;
            for seed in [17, 1999, 40027, 77593] {
                settings.seed = seed;
                let start = Instant::now();
                tracer.render(&model.scene, &model.view, size, settings, samples)?;
                let film = tracer.read_film()?;
                elapsed += start.elapsed().as_secs_f64();
                let beauty = film.beauty();
                let baseline = film.spatial();
                let start = Instant::now();
                let result = film.spatial_patch();
                filtering += start.elapsed().as_secs_f64();
                raw.measure(&beauty, &target)?;
                spatial.measure(&baseline, &target)?;
                patch.measure(&result, &target)?;
                if seed == 17 {
                    for (label, image) in [("raw", beauty), ("spatial", baseline), ("patch", result)] {
                        let name = format!("{scene}-{sequence:?}-{label}.png");
                        film.write_png(&dir.join(name), &image, exposure)?;
                    }
                }
            }
            raw.report(scene, sequence, "raw");
            spatial.report(scene, sequence, "spatial");
            patch.report(scene, sequence, "patch");
            eprintln!("{scene} {sequence:?} 4 renders + readback {elapsed:.3}s, patch {filtering:.3}s");
        }
    }
    Ok(())
}
