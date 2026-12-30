//! Moving glass under unequal panel lights. Compare raw linear error and
//! changes in that error against a separate camera reference at every time.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Material,
    capture::Headless,
    geometry::solids,
    raytracing::path::{
        Bsdf, Environment, Film, LightMethod, LightPaths, Lighting, PathTracer, Rectangle,
        SampleSequence, Sampling, Settings,
    },
    samples::{demo::Model, path},
};
use std::{io::Write, path::PathBuf};

const SIZE: [u32; 2] = [320, 192];
const MODES: [(&str, LightMethod, bool, u32); 6] = [
    ("mis", LightMethod::Off, false, 0),
    ("power", LightMethod::Off, true, 0),
    ("photon", LightMethod::Photon, false, 8192),
    ("focused", LightMethod::Focused, false, 8192),
    ("photon2k", LightMethod::Photon, false, 2048),
    ("focused2k", LightMethod::Focused, false, 2048),
];

fn stage() -> Result<(Model, Lighting)> {
    let (mut model, mut lighting, _) = path::caustic();
    model.view.camera.target = DVec3::new(0., 0., 0.54);
    model.view.camera.radius = 1.42;
    model.view.camera.zoom = 1.33;
    model.view.camera.elevation = 0.53;
    model.view.camera.azimuth = -1.54;
    let mesh = model.scene.add_mesh(solids::sphere(0.34));
    let second = model.scene.add(
        "Amber",
        Some(mesh),
        None,
        DMat4::IDENTITY,
        Material::paint([255; 3]),
    );
    lighting.materials.insert(second, Bsdf::Medium {
        ior: 1.53,
        absorption: [0.05, 0.83, 2.7],
    });
    lighting.environment = Environment::new([2, 1], vec![[0.12, 0.16, 0.23], [0.2, 0.17, 0.13]])?;
    lighting.lights[0].center = DVec3::new(-0.3, 0.9, 4.);
    lighting.lights[0].radiance = Vec3::new(82., 77., 68.);
    for i in 0..7 {
        let a = std::f64::consts::TAU * f64::from(i) / 7.;
        lighting.lights.push(Rectangle {
            center: DVec3::new(2.5 * a.cos(), 2.5 * a.sin(), 2.7),
            u: Vec3::X * 0.58,
            v: -Vec3::Y * 0.48,
            radiance: Vec3::new(0.9, 1.6, 2.5),
        });
    }
    Ok((model, lighting))
}

fn pose(model: &mut Model, t: f64) {
    let draws = model.scene.draws();
    let left = draws[1].id;
    let right = draws[2].id;
    let x = 0.32 * t.sin();
    let z = 0.12 * t.cos();
    model.scene.node_mut(left).local = DMat4::from_translation(DVec3::new(-0.74 + x, 0., 0.98 + z));
    model.scene.node_mut(right).local = DMat4::from_translation(DVec3::new(0.69 - x, 0.1, 0.74 - z));
}

#[derive(Default)]
struct Errors {
    squared: f64,
    delta: f64,
    energy: f64,
    reference: f64,
    pixels: usize,
    pairs: usize,
    whole: f64,
}

fn measure(
    current: &Film,
    reference: &Film,
    previous: &mut Vec<Option<DVec3>>,
    floor: u32,
) -> Result<Errors> {
    let mut errors = Errors::default();
    previous.resize(reference.pixels().len(), None);
    for ((a, b), last) in current.pixels().iter().zip(reference.pixels()).zip(previous) {
        let residual = a.beauty.as_dvec3() - b.beauty.as_dvec3();
        ensure!(residual.is_finite(), "nonfinite radiance");
        errors.whole += residual.length_squared();
        if b.object != floor {
            *last = None;
            continue;
        }
        errors.pixels += 1;
        errors.squared += residual.length_squared();
        errors.energy += a.beauty.as_dvec3().element_sum();
        errors.reference += b.beauty.as_dvec3().element_sum();
        if let Some(old) = last.replace(residual) {
            errors.delta += (residual - old).length_squared();
            errors.pairs += 1;
        }
    }
    ensure!(errors.pixels > 0 && errors.reference > 0.);
    Ok(errors)
}

fn timed(
    tracer: &mut PathTracer,
    model: &Model,
    settings: Settings,
    method: LightMethod,
) -> Result<f64> {
    const BUDGET: f64 = 24.;
    let batch = if method == LightMethod::Off {
        8
    } else {
        1
    };
    tracer.reset();
    let mut elapsed = 0.;
    while elapsed < BUDGET {
        let mut count = batch;
        if tracer.samples() > 0 {
            let remaining = (BUDGET - elapsed) * f64::from(tracer.samples()) / elapsed;
            count = batch.min(remaining.round() as u32);
            if count == 0 {
                break;
            }
        }
        let (_, ms) = tracer.profile_batch(&model.scene, &model.view, SIZE, settings, count)?;
        ensure!(ms.is_finite() && ms > 0.);
        elapsed += ms;
    }
    Ok(elapsed)
}

fn main() -> Result<()> {
    let out = PathBuf::from(std::env::args_os().nth(1).unwrap_or_else(|| {
        "target/phase35".into()
    }));
    std::fs::create_dir_all(&out)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lighting) = stage()?;
    let floor = model.scene.draws()[0].id.0 + 1;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_sequence(SampleSequence::Halton)?;
    let mut csv = std::fs::File::create(out.join("measurements.csv"))?;
    writeln!(csv, "frame,mode,seed,gpu_ms,spp,floor_pixels,error_squared,pairs,delta_squared,energy,reference,whole_squared,last_deposits")?;
    let mut history = std::collections::BTreeMap::new();
    for frame in 0..24 {
        pose(&mut model, std::f64::consts::TAU * frame as f64 / 24.);
        tracer.set_panel_power_sampling(false)?;
        tracer.set_light_paths(LightPaths::default())?;
        let mut settings = Settings {
            bounces: 10,
            seed: 0xcafe0435,
            mis: true,
        };
        tracer.render(&model.scene, &model.view, SIZE, settings, 4096)?;
        let reference = tracer.read_film()?;
        let ev = model.view.exposure;
        reference.write_png(&out.join(format!("reference-{frame:02}.png")), &reference.beauty(), ev)?;
        for index in 0..MODES.len() {
            let (label, method, power, paths) = MODES[(index + frame) % MODES.len()];
            tracer.set_panel_power_sampling(power)?;
            tracer.set_light_paths(LightPaths {
                method,
                paths,
                radius: 0.027,
            })?;
            tracer.render(&model.scene, &model.view, SIZE, settings, 2)?;
            for seed in [17, 1999, 40027] {
                settings.seed = seed;
                let ms = timed(&mut tracer, &model, settings, method)?;
                let image = tracer.read_film()?;
                let previous = history.entry((label, seed)).or_default();
                let e = measure(&image, &reference, previous, floor)?;
                let deposits = if method == LightMethod::Off {
                    0
                } else {
                    tracer.read_light_stats()?.specular_paths
                };
                writeln!(csv, "{frame},{label},{seed},{ms:.5},{},{},{},{},{},{},{},{},{deposits}",
                    tracer.samples(), e.pixels, e.squared, e.pairs, e.delta, e.energy, e.reference, e.whole)?;
                if seed == 17 {
                    image.write_png(&out.join(format!("{label}-{frame:02}.png")), &image.beauty(), ev)?;
                }
            }
        }
        println!("frame {frame} complete");
    }
    Ok(())
}
