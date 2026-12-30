//! Repeatable GPU-only path scheduler comparison.
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Material,
    capture::{Headless, read_texture},
    geometry::solids,
    raytracing::path::{Backend, PathTracer, Rectangle, Settings},
    samples::path,
};

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    println!("{}", gpu.info.name);
    let size = [640, 360];
    let settings = Settings::default();
    for (case, side) in [("cornell", 0), ("animated", 32), ("dense", 128), ("glass", 0)] {
        let (mut model, lights) = if case == "glass" {
            path::glass()?
        } else {
            path::cornell()
        };
        let mut moving = Vec::new();
        if side > 0 {
            let spacing = 1.92 / f64::from(side);
            let mesh = model.scene.add_mesh(solids::sphere((spacing * 0.016 / 0.06) as f32));
            for i in 0..side * side {
                let p = DVec3::new(
                    (f64::from(i % side) + 0.5) * spacing - 0.96,
                    -0.75,
                    (f64::from(i / side) + 0.5) * spacing + 0.02,
                );
                let id = model.scene.add(
                    "Ball",
                    Some(mesh),
                    None,
                    DMat4::from_translation(p),
                    Material::paint([208, 151, 78]),
                );
                moving.push((id, p));
            }
        }
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
        let mut reference = Vec::new();
        for backend in [Backend::Megakernel, Backend::Wavefront, Backend::Specialized] {
            tracer.set_backend(backend)?;
            for &(id, p) in &moving {
                model.scene.node_mut(id).local = DMat4::from_translation(p);
            }
            tracer.render(&model.scene, &model.view, size, settings, 4)?;
            let mut times = Vec::new();
            for step in 0..9 {
                for &(id, p) in &moving {
                    let y = (p.z * 10. + f64::from(step) * 0.4).sin() * 0.04;
                    model.scene.node_mut(id).local = DMat4::from_translation(p + DVec3::Y * y);
                }
                let (output, ms) = tracer.profile_batch(&model.scene, &model.view, size, settings, 4)?;
                assert_eq!(output.stats.blas_builds, 0);
                assert_eq!(output.stats.tlas_builds, usize::from(side != 0));
                times.push(ms);
            }
            times.sort_by(f64::total_cmp);
            let pixels = tracer.read_linear()?;
            if reference.is_empty() {
                reference = pixels.clone();
            }
            let mut error = 0.;
            for (a, b) in reference.iter().flatten().zip(pixels.iter().flatten()) {
                error += f64::from((a - b).abs());
            }
            error /= (pixels.len() * 3) as f64;
            assert_eq!(tracer.active_backend(), backend);
            assert!(error < 0.0001, "linear RGB MAE {error}");
            println!(
                "{case} {backend:?} moving={} median={:.3} ms queue={} bytes MAE={error:.8}",
                moving.len(),
                times[4],
                tracer.queue_bytes()
            );
        }
    }
    if let Some(directory) = std::env::args_os().nth(1) {
        let directory = std::path::Path::new(&directory);
        std::fs::create_dir_all(directory)?;
        let (mut model, mut lighting, sphere) = path::caustic();
        model.view.camera.zoom = 1.06;
        model.view.camera.target.z = 0.61;
        for side in [-1., 1.] {
            lighting.lights.push(Rectangle {
                center: DVec3::new(side * 3.5, 0.45, 1.55),
                u: Vec3::Z * 3.,
                v: Vec3::Y * (side as f32 * 0.38),
                radiance: Vec3::new(3.5, 6.5, 10.),
            });
        }
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        for (name, guide, samples) in
            [("cosine", None, 64), ("guided", Some(sphere), 64), ("caustic", Some(sphere), 8192)]
        {
            tracer.set_caustic_guide(guide)?;
            let image = tracer.render(&model.scene, &model.view, [640, 480], settings, samples)?;
            read_texture(&gpu.device, &gpu.queue, &image.image)?
                .save(directory.join(format!("{name}.png")))?;
        }
    }
    Ok(())
}
