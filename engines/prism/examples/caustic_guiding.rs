//! Compare raw caustic sampling against a separate high-sample reference.
use anyhow::{Result, ensure};
use athena_prism::{
    capture::Headless,
    raytracing::path::{PathTracer, SampleSequence, Sampling, Settings},
    samples::path,
};
use std::path::PathBuf;

#[path = "support/caustic.rs"]
mod study;
use study::{Error, timed};

fn main() -> Result<()> {
    let matched = match std::env::args().nth(1).as_deref() {
        Some("--timed") => true,
        None => false,
        Some(_) => anyhow::bail!("expected optional --timed"),
    };
    let out = PathBuf::from("target/phase25/guiding");
    std::fs::create_dir_all(&out)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("scene,sequence,automatic,targets,gpu_ms,region,linear_rmse,variance,drift_pct,mean_spp");
    for scene in ["lens", "glass"] {
        let (mut model, lighting) = if scene == "lens" {
            let (model, lighting, _) = path::caustic();
            (model, lighting)
        } else {
            path::glass()?
        };
        let size = [480, 320];
        model.prepare_frame(size, false);
        let floor = model.scene.draws()[0].id.0 + 1;
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let mut settings = Settings {
            bounces: 12,
            seed: 0xa482c9,
            mis: true,
        };
        tracer.render(&model.scene, &model.view, size, settings, 4096)?;
        let reference = tracer.read_film()?;
        for sequence in [SampleSequence::Independent, SampleSequence::Halton] {
            tracer.set_sequence(sequence)?;
            let mut errors =
                [[Error::default(), Error::default()], [Error::default(), Error::default()]];
            let mut samples = [0; 2];
            let mut duration = [0.; 2];
            let mut targets = [0; 2];
            let seeds = [17, 1999, 40027, 77593];
            for (trial, seed) in seeds.into_iter().enumerate() {
                settings.seed = seed;
                for j in 0..2 {
                    let i = j ^ (trial & 1);
                    tracer.set_automatic_caustics(i == 1);
                    if matched {
                        duration[i] += timed(&mut tracer, &model, size, settings, 8)?;
                    } else {
                        tracer.begin_profile()?;
                        tracer.render(&model.scene, &model.view, size, settings, 256)?;
                        duration[i] += tracer.finish_profile()?[1];
                    }
                    samples[i] += tracer.samples();
                    targets[i] = tracer.caustic_target_count();
                    let film = tracer.read_film()?;
                    errors[i][0].measure(&film, &reference, floor, false);
                    if scene == "glass" {
                        errors[i][1].measure(&film, &reference, floor, true);
                    }
                    if !matched && trial == 0 && sequence == SampleSequence::Halton {
                        let name = format!("{scene}-{i}");
                        let exposure = model.view.exposure;
                        film.write_png(&out.join(format!("{name}-raw.png")), &film.beauty(), exposure)?;
                        film.write_png(
                            &out.join(format!("{name}-patch.png")),
                            &film.spatial_patch(),
                            exposure,
                        )?;
                    }
                }
            }
            for (i, regions) in errors.iter().enumerate() {
                let ms = duration[i] / seeds.len() as f64;
                let spp = f64::from(samples[i]) / seeds.len() as f64;
                for (region, result) in ["floor", "crop"].into_iter().zip(regions) {
                    if scene == "lens" && region == "crop" {
                        continue;
                    }
                    ensure!(result.pixels > 0 && result.reference > 0.);
                    let n = result.pixels as f64;
                    let rmse = (result.squared / (3. * n)).sqrt();
                    let variance = result.variance / n;
                    let drift = 100. * (result.energy / result.reference - 1.);
                    println!(
                        "{scene},{sequence:?},{i},{},{ms:.3},{region},{rmse:.6},{variance:.8},{drift:.4},{spp:.2}",
                        targets[i]
                    );
                }
            }
        }
    }
    Ok(())
}
