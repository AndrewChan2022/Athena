//! Raw error and transport cost with a disjoint 4096 spp reference.
#[path = "support/caustic.rs"]
mod study;

use anyhow::{Result, ensure};
use athena_prism::{
    capture::Headless,
    raytracing::path::{LightMethod, LightPaths, PathTracer, SampleSequence, Sampling, Settings},
    samples::path,
};
use std::path::PathBuf;
use study::{Error, timed};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let budget = args.first().map(String::as_str).unwrap_or("8192").parse()?;
    let radius = args.get(1).map(String::as_str).unwrap_or("0.02").parse()?;
    let sweep = args.get(2).is_some_and(|value| {
        value == "--sweep"
    });
    let out = PathBuf::from(format!("target/phase25/finish/{budget}-{radius}"));
    std::fs::create_dir_all(&out)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("scene,method,budget,gpu_ms,spp,region,rmse,variance,drift_pct");
    for scene in ["lens", "glass", "cornell"] {
        if sweep && scene != "glass" {
            continue;
        }
        let (mut model, lighting) = match scene {
            "lens" => {
                let (model, lighting, _) = path::caustic();
                (model, lighting)
            }
            "glass" => path::glass()?,
            _ => path::cornell(),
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
        tracer.set_sequence(SampleSequence::Halton)?;
        for method in [
            LightMethod::Off,
            LightMethod::Photon,
            LightMethod::Sppm,
            LightMethod::Bidirectional,
            LightMethod::Combined,
        ] {
            if sweep && !matches!(method, LightMethod::Photon | LightMethod::Sppm) {
                continue;
            }
            if (scene == "cornell" && !matches!(method, LightMethod::Off | LightMethod::Bidirectional))
                || (scene == "lens"
                    && matches!(method, LightMethod::Bidirectional | LightMethod::Combined))
            {
                continue;
            }
            tracer.set_light_paths(LightPaths {
                method,
                paths: budget,
                radius,
            })?;
            tracer.render(&model.scene, &model.view, size, settings, 3)?;
            tracer.read_linear()?;
            let batch = if method == LightMethod::Off {
                8
            } else {
                1
            };
            for matched in [false, true] {
                let mut duration = 0.;
                let mut samples = 0;
                let mut errors = [Error::default(), Error::default()];
                let seeds = [17, 1999, 40027, 77593];
                for seed in seeds {
                    settings.seed = seed;
                    if matched {
                        duration += timed(&mut tracer, &model, size, settings, batch)?;
                    } else {
                        tracer.begin_profile()?;
                        tracer.render(&model.scene, &model.view, size, settings, 64)?;
                        duration += tracer.finish_profile()?[1];
                    }
                    samples += tracer.samples();
                    let image = tracer.read_film()?;
                    errors[0].measure(&image, &reference, floor, false);
                    if scene == "glass" {
                        errors[1].measure(&image, &reference, floor, true);
                    }
                    if seed == 17 {
                        let name = format!("{scene}-{method:?}-{matched}");
                        let ev = model.view.exposure;
                        image.write_png(&out.join(format!("{name}.png")), &image.beauty(), ev)?;
                        if !matched {
                            image.write_png(
                                &out.join(format!("{name}-patch.png")),
                                &image.spatial_patch(),
                                ev,
                            )?;
                        }
                        if method != LightMethod::Off {
                            eprintln!("{name} {:?}", tracer.read_light_stats()?);
                        }
                    }
                }
                for (region, errors) in ["floor", "crop"].into_iter().zip(errors) {
                    if scene != "glass" && region == "crop" {
                        continue;
                    }
                    ensure!(errors.pixels > 0 && errors.reference > 0.);
                    let n = errors.pixels as f64;
                    let rmse = (errors.squared / (3. * n)).sqrt();
                    let variance = errors.variance / n;
                    let drift = 100. * (errors.energy / errors.reference - 1.);
                    let ms = duration / seeds.len() as f64;
                    let spp = f64::from(samples) / seeds.len() as f64;
                    let label = if matched {
                        "120ms"
                    } else {
                        "64spp"
                    };
                    println!(
                        "{scene},{method:?},{label},{ms:.3},{spp:.2},{region},{rmse:.6},{variance:.8},{drift:.4}"
                    );
                }
            }
        }
    }
    Ok(())
}
