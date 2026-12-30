//! Matched GPU-time comparison of direct-light resampling and ordinary MIS.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Material,
    capture::Headless,
    geometry::solids,
    raytracing::path::{
        Bsdf, Film, Lighting, PathTracer, Rectangle, Resampling, SampleSequence, Sampling, Settings,
    },
    samples::{demo::Model, path},
};
use std::path::PathBuf;

const SIZE: [u32; 2] = [384, 288];
const BUDGET_MS: f64 = 80.;

fn many_lights() -> (Model, Lighting) {
    let (mut model, mut lighting) = path::cornell();
    lighting.lights.clear();
    for row in 0..6 {
        for column in 0..6 {
            let x = (f64::from(column) - 2.5) * 0.31;
            let y = (f64::from(row) - 2.5) * 0.31;
            let radiance = match (column, row) {
                (1, 3) => Vec3::new(165., 112., 60.),
                (4, 1) => Vec3::new(64., 124., 190.),
                _ => Vec3::splat(0.75),
            };
            lighting.lights.push(Rectangle {
                center: DVec3::new(x, y, 1.98),
                u: Vec3::X * 0.13,
                v: -Vec3::Y * 0.13,
                radiance,
            });
        }
    }
    let mesh = model.scene.add_mesh(solids::sphere(0.065));
    for (x, radiance) in [(-0.64, [12., 4., 1.]), (0.62, [1., 5., 12.])] {
        let id = model.scene.add(
            "Luminous sphere",
            Some(mesh),
            None,
            DMat4::from_translation(DVec3::new(x, 0.57, 1.58)),
            Material::paint([255; 3]),
        );
        lighting.materials.insert(
            id,
            Bsdf::Emitter {
                radiance,
            },
        );
    }
    (model, lighting)
}

fn timed(
    tracer: &mut PathTracer,
    model: &Model,
    settings: Settings,
    mode: Resampling,
    sequence: SampleSequence,
) -> Result<(Film, f64)> {
    tracer.set_resampling(Resampling::Off)?;
    tracer.set_sequence(sequence)?;
    tracer.set_resampling(mode)?;
    let batch = if mode == Resampling::Off {
        8
    } else {
        1
    };
    // Warm the exact pipeline and acceleration cache before starting.
    tracer.profile_batch(&model.scene, &model.view, SIZE, settings, batch)?;
    tracer.reset();
    let mut elapsed = 0.;
    while elapsed < BUDGET_MS {
        let mut count = batch;
        if tracer.samples() > 0 {
            let remaining = (BUDGET_MS - elapsed) * f64::from(tracer.samples()) / elapsed;
            if remaining < 0.5 {
                break;
            }
            count = batch.min(remaining.round() as u32);
        }
        let (_, ms) = tracer.profile_batch(&model.scene, &model.view, SIZE, settings, count)?;
        ensure!(ms.is_finite() && ms > 0., "invalid timestamp interval");
        elapsed += ms;
    }
    Ok((tracer.read_film()?, elapsed))
}

#[derive(Default)]
struct Summary {
    ms: f64,
    samples: u32,
    count: usize,
    direct: f64,
    beauty: f64,
    signal: f64,
    reference: f64,
}

impl Summary {
    fn add(&mut self, film: &Film, reference: &Film, ms: f64) {
        self.ms += ms;
        self.samples += film.pixels()[0].samples;
        for (p, q) in film.pixels().iter().zip(reference.pixels()) {
            // The reservoir targets surface lighting. Keep visible sources
            // and silhouettes of emitters out of both error measurements.
            if q.object == 0 || q.emission.max_element() > 0. {
                continue;
            }
            self.direct += (p.direct - q.direct).as_dvec3().length_squared();
            self.beauty += (p.beauty - q.beauty).as_dvec3().length_squared();
            self.signal += p.direct.as_dvec3().element_sum();
            self.reference += q.direct.as_dvec3().element_sum();
            self.count += 3;
        }
    }

    fn report(&self, scene: &str, mode: &str, trials: f64) {
        let time = self.ms / trials;
        let spp = f64::from(self.samples) / trials;
        let direct = (self.direct / self.count as f64).sqrt();
        let beauty = (self.beauty / self.count as f64).sqrt();
        let drift = 100. * (self.signal / self.reference - 1.);
        println!("{scene},{mode},{time:.3},{spp:.2},{direct:.6},{beauty:.6},{drift:.3}");
    }
}

fn proof(gpu: &Headless, folder: &std::path::Path) -> Result<()> {
    let (mut model, lighting) = many_lights();
    let size = [960, 720];
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_resampling(Resampling::Direct)?;
    let settings = Settings {
        bounces: 8,
        seed: 17,
        mis: true,
    };
    tracer.render(&model.scene, &model.view, size, settings, 512)?;
    let film = tracer.read_film()?;
    film.write_png(&folder.join("mixed-raw.png"), &film.beauty(), model.view.exposure)?;
    film.write_png(&folder.join("mixed-patch.png"), &film.spatial_patch(), model.view.exposure)?;
    eprintln!("{:?}", tracer.read_direct_reuse()?);
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let folder = match args.next() {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from("target/phase24/di/study"),
    };
    std::fs::create_dir_all(&folder)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    if let Some(option) = args.next() {
        ensure!(option == "--proof" && args.next().is_none(), "expected [directory] [--proof]");
        return proof(&gpu, &folder);
    }
    println!("scene,method,transport_ms,spp,direct_rmse,beauty_rmse,direct_rgb_drift_percent");
    for scene in ["cornell", "mixed", "bearing"] {
        let (mut model, lighting) = match scene {
            "cornell" => path::cornell(),
            "mixed" => many_lights(),
            _ => path::product()?,
        };
        model.prepare_frame(SIZE, false);
        let exposure = model.view.exposure;
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let mut settings = Settings {
            bounces: 4,
            seed: 0x358eba,
            mis: true,
        };
        tracer.render(&model.scene, &model.view, SIZE, settings, 2048)?;
        let reference = tracer.read_film()?;
        let name = folder.join(format!("{scene}-reference.png"));
        reference.write_png(&name, &reference.beauty(), exposure)?;
        let mut ordinary = Summary::default();
        let mut reuse = Summary::default();
        let mut halton = Summary::default();
        let seeds = [17, 1999, 40027, 77593];
        for (trial, seed) in seeds.into_iter().enumerate() {
            settings.seed = seed;
            let mut modes = [
                ("Off", Resampling::Off, SampleSequence::Independent, &mut ordinary),
                ("Direct", Resampling::Direct, SampleSequence::Independent, &mut reuse),
                ("Halton", Resampling::Off, SampleSequence::Halton, &mut halton),
            ];
            modes.rotate_left(trial % 3);
            for (label, mode, sequence, summary) in modes {
                let (film, elapsed) = timed(&mut tracer, &model, settings, mode, sequence)?;
                summary.add(&film, &reference, elapsed);
                let spp = tracer.samples();
                eprintln!("{scene} {trial} {label} {spp} spp {elapsed:.3} ms");
                if mode == Resampling::Direct {
                    eprintln!("{scene} {trial} {:?}", tracer.read_direct_reuse()?);
                }
                if trial == 0 {
                    let name = folder.join(format!("{scene}-{label}.png"));
                    film.write_png(&name, &film.beauty(), exposure)?;
                }
            }
        }
        ordinary.report(scene, "MIS", seeds.len() as f64);
        reuse.report(scene, "DI", seeds.len() as f64);
        halton.report(scene, "Halton", seeds.len() as f64);
    }
    Ok(())
}
