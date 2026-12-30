//! Native GPU validation. Only the final verification reads particle state.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_impulse::{
    GRAVITY,
    fluid::{Pressure, Sph, Tank},
};
use athena_prism::{
    Camera, Material, Renderer, Scene, View, Viewport, capture::Headless, geometry::solids,
    scene::Bounds,
};
use athena::bead;
use athena::resident::{Prototype, ResidentParticles};
use impulse_fields::{
    compute::download,
    particles::{Particle, ParticlePool},
    sph::{Liquid, Wcsph},
};
use std::time::Instant;

const DT: f64 = 0.001;
const STEPS: usize = 120;
const SIZE: [u32; 2] = [960, 640];

fn studio() -> (Scene, View, Prototype) {
    let mut scene = Scene::default();
    let ground = scene.add_mesh(solids::extrude(&solids::circle(0.8, 128), &[], 0.05, true));
    scene.add(
        "Basin",
        Some(ground),
        None,
        DMat4::from_translation(DVec3::new(0.6, 0.4, -0.025)),
        Material::paint([18, 48, 59]),
    );
    let bounds = Bounds {
        min: DVec3::ZERO,
        max: DVec3::new(1.2, 0.8, 1.0),
    };
    let prototype = Prototype {
        mesh: scene.add_mesh(bead()),
        material: Material {
            roughness: 0.26,
            metallic: 0.56,
            ..Material::paint([241, 150, 51])
        },
        bounds,
    };
    let mut camera = Camera::fit(bounds);
    camera.target = DVec3::new(0.6, 0.4, 0.415);
    camera.zoom = 1.31;
    camera.elevation = 0.46;
    let mut view = View::new(camera);
    view.background = [209, 224, 226];
    view.shadows = true;
    (scene, view, prototype)
}

fn initial_state() -> (Sph, Vec<Particle>) {
    let mut fluid = Sph::new(
        Tank::new(DVec3::ZERO, DVec3::new(1.2, 0.8, 1.0)),
        0.05,
        1000.0,
        Pressure::WeaklyCompressible {
            sound_speed: 8.0,
        },
    );
    fluid.viscosity = 0.001;
    fluid.particles = Tank::new(DVec3::new(0.05, 0.15, 0.0), DVec3::new(0.45, 0.65, 0.8)).block(0.05);
    let mut batch = Vec::new();
    for p in &mut fluid.particles {
        p.velocity.x = 1.8 * p.position.z;
        batch.push(Particle {
            position: p.position.as_vec3().to_array(),
            velocity: p.velocity.as_vec3().to_array(),
            radius: 0.024,
            lifetime: 1.0,
        });
    }
    (fluid, batch)
}

fn run(export: bool) -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let d = &gpu.device;
    let q = &gpu.queue;
    let renderer = Renderer::new(d, q);
    let mut port = Viewport::default();
    let (scene, view, prototype) = studio();
    let (mut cpu, batch) = initial_state();
    let pool = ParticlePool::new(d, 1536);
    let fluid = Wcsph::new(
        d,
        &pool,
        Liquid {
            origin: [0.0; 3],
            cells: [24, 16, 20],
            spacing: 0.05,
            sound_speed: 8.0,
            viscosity: 0.001,
        },
    );
    let stream = ResidentParticles::new(d, &pool)?;
    let mut encoder = d.create_command_encoder(&Default::default());
    pool.emit(d, &mut encoder, &batch);
    q.submit([encoder.finish()]);
    let mut timings = Vec::new();
    let mut sorted_simulation = Vec::new();
    let mut packing = Vec::new();
    let mut rendering = Vec::new();
    std::fs::create_dir_all("target/resident")?;
    for frame in 0..=STEPS {
        let start = Instant::now();
        let mut encoder = d.create_command_encoder(&Default::default());
        if frame > 0 {
            fluid.step(d, &mut encoder, &pool, DT as f32, [0.0, 0.0, -9.81]);
        }
        // Separate synchronized measurements are taken after the end-to-end sample.
        let profile = frame > STEPS - 20;
        if profile {
            q.submit([encoder.finish()]);
            d.poll(wgpu::Maintain::Wait);
            encoder = d.create_command_encoder(&Default::default());
        }
        let simulated = Instant::now();
        let instances = stream.encode(d, &mut encoder, &pool, &scene, &view, prototype)?;
        q.submit([encoder.finish()]);
        if profile {
            d.poll(wgpu::Maintain::Wait);
        }
        let packed = Instant::now();
        renderer.render_instances(&scene, &view, SIZE, &mut port, &instances)?;
        d.poll(wgpu::Maintain::Wait);
        if profile {
            sorted_simulation.push((simulated - start).as_secs_f64() * 1000.0);
            packing.push((packed - simulated).as_secs_f64() * 1000.0);
            rendering.push(packed.elapsed().as_secs_f64() * 1000.0);
        } else if frame >= 10 {
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        if frame > 0 {
            ensure!(
                port.upload.instance_bytes == 0
                    && port.upload.geometry_bytes == 0
                    && !port.upload.shadow_reused
            );
        }
    }
    for times in [&mut timings, &mut sorted_simulation, &mut packing, &mut rendering] {
        times.sort_by(f64::total_cmp);
    }
    println!(
        "synchronized medians in ms, WCSPH with sorting {:.3}, pack {:.3}, Prism {:.3}",
        sorted_simulation[10], packing[10], rendering[10]
    );
    let output = gpu.read(&port)?;
    output.save("target/resident/liquid.png")?;
    renderer.render(&scene, &view, SIZE, &mut port)?;
    let empty = gpu.read(&port)?;
    let changed = output.pixels().zip(empty.pixels()).filter(|(a, b)| a != b).count();
    ensure!(changed > 10000, "particle stream did not render");
    for _ in 0..STEPS {
        cpu.step(DT, GRAVITY);
    }
    let mut dx = 0.0_f64;
    let mut dv = 0.0_f64;
    let particles = download::<Particle>(d, q, pool.state(), batch.len());
    for (p, reference) in particles.iter().zip(cpu.particles) {
        let position = Vec3::from_array(p.position).as_dvec3();
        let velocity = Vec3::from_array(p.velocity).as_dvec3();
        ensure!(position.is_finite() && velocity.is_finite());
        dx = dx.max(position.distance(reference.position));
        dv = dv.max(velocity.distance(reference.velocity));
    }
    println!(
        "{} {} particles {STEPS} steps median {:.3} ms changed pixels {changed} max dx {dx:e} m dv {dv:e} m/s",
        gpu.info.name,
        batch.len(),
        timings[timings.len() / 2]
    );
    ensure!(dx < 0.0001 && dv < 0.01, "CPU/GPU mismatch");
    if export {
        // Playback export reads the final image only. Particle data stays on the device.
        for frame in 0..120 {
            let mut encoder = d.create_command_encoder(&Default::default());
            for _ in 0..5 {
                fluid.step(d, &mut encoder, &pool, DT as f32, [0.0, 0.0, -9.81]);
            }
            let instances = stream.encode(d, &mut encoder, &pool, &scene, &view, prototype)?;
            q.submit([encoder.finish()]);
            renderer.render_instances(&scene, &view, SIZE, &mut port, &instances)?;
            gpu.read(&port)?.save(format!("target/resident/frame-{frame:03}.png"))?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    run(std::env::args().any(|arg| arg == "--export"))
}

#[test]
#[ignore = "requires native wgpu"]
fn resident_loop() -> Result<()> {
    run(false)
}
