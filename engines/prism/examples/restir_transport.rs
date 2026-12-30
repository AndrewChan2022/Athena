//! Compare spatial shifts with whole-path replay and ordinary MIS at equal GPU time.
use anyhow::{Result, ensure};
use athena_prism::{
    capture::Headless,
    raytracing::path::{PathTracer, Resampling, Settings},
    samples::{demo::Model, path},
};

const SIZE: [u32; 2] = [192, 144];
const BUDGET_MS: f64 = 80.;
const SEEDS: [u32; 4] = [17, 1999, 40027, 77593];

fn timed(tracer: &mut PathTracer, model: &Model, settings: Settings, batch: u32) -> Result<f64> {
    tracer.reset();
    let mut elapsed = 0.;
    while elapsed < BUDGET_MS {
        let mut count = batch;
        if tracer.samples() > 0 {
            let remaining = (BUDGET_MS - elapsed) * f64::from(tracer.samples()) / elapsed;
            if remaining < 0.5 {
                break;
            }
            count = count.min(remaining.round() as u32);
        }
        let (_, ms) = tracer.profile_batch(&model.scene, &model.view, SIZE, settings, count)?;
        ensure!(ms.is_finite() && ms > 0.);
        elapsed += ms;
    }
    Ok(elapsed)
}

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!(
        "scene,mode,ms,spp,rmse,seed_stddev,drift_percent,attempted,connected,half_vector,after_delta"
    );
    for scene in ["cornell", "bearing", "glass"] {
        let (mut model, lighting) = match scene {
            "cornell" => path::cornell(),
            "bearing" => path::product()?,
            _ => path::glass()?,
        };
        model.prepare_frame(SIZE, false);
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        let mut settings = Settings {
            bounces: 12,
            seed: 0xa482c9,
            mis: true,
        };
        tracer.render(&model.scene, &model.view, SIZE, settings, 4096)?;
        let reference = tracer.read_linear()?;
        for mode in [
            Resampling::Off,
            Resampling::Direct,
            Resampling::Indirect,
            Resampling::Reconnect,
            Resampling::Path,
            Resampling::Hybrid,
        ] {
            tracer.set_resampling(mode)?;
            let batch = if mode == Resampling::Off {
                8
            } else {
                1
            };
            tracer.render(&model.scene, &model.view, SIZE, settings, batch)?;
            tracer.read_linear()?;
            let mut ms = 0.;
            let mut spp = 0;
            let mut error = 0.;
            let mut energy = 0.;
            let mut total = 0.;
            let mut sum = vec![0.; 3 * reference.len()];
            let mut squares = 0.;
            for seed in SEEDS {
                settings.seed = seed;
                ms += timed(&mut tracer, &model, settings, batch)?;
                spp += tracer.samples();
                let image = tracer.read_linear()?;
                for ((&a, &b), s) in image.iter().flatten().zip(reference.iter().flatten()).zip(&mut sum)
                {
                    let value = f64::from(a);
                    let expected = f64::from(b);
                    error += (value - expected).powi(2);
                    energy += value;
                    total += expected;
                    *s += value;
                    squares += value * value;
                }
            }
            let n = SEEDS.len() as f64;
            let channels = sum.len() as f64;
            let rmse = (error / (n * channels)).sqrt();
            let variance =
                (squares - sum.iter().map(|v| v * v).sum::<f64>() / n) / ((n - 1.) * channels);
            let drift = 100. * (energy / total - 1.);
            let stats = if matches!(mode, Resampling::Reconnect | Resampling::Hybrid) {
                tracer.read_shift_stats()?
            } else {
                Default::default()
            };
            println!(
                "{scene},{mode:?},{:.2},{:.2},{rmse:.6},{:.6},{drift:.4},{},{},{},{}",
                ms / n,
                f64::from(spp) / n,
                variance.max(0.).sqrt(),
                stats.attempted,
                stats.reconnected,
                stats.half_vector,
                stats.after_delta
            );
        }
    }
    Ok(())
}
