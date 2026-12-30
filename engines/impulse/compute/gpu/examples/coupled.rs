//! Two translating spheres entering a 1 m³ DFSPH block without external forces.
//! Use --cpu for the double-precision first-step reference.
use athena_impulse::{
    DVec3, RigidBody, Settings, World,
    fluid::{Marker, Pressure, Sph, Tank},
};
use impulse_fields::{
    compute::{download, headless},
    particles::{Particle, ParticlePool},
    sph::{Dfsph, Liquid, Sphere},
};
use std::time::Instant;
use wgpu::{Device, Queue};

const DT: f32 = 0.00075;
const RHO: f32 = 1000.0;
const ITERATIONS: u32 = 128;
const TOLERANCE: f32 = 0.001;

fn vec3(v: [f32; 3]) -> DVec3 {
    DVec3::from_array(v.map(f64::from))
}

fn bodies(n: u32) -> [Sphere; 2] {
    let half = 0.5 / n as f32;
    [
        Sphere {
            center: [0.25 + half, 0.5 + half, 1.125],
            velocity: [0.0, 0.0, -0.875],
            radius: 0.125,
            inverse_mass: 0.125,
        },
        Sphere {
            center: [0.75 + half, 0.5 + half, 1.125],
            velocity: [0.0, 0.0, -0.5],
            radius: 0.125,
            inverse_mass: 0.0625,
        },
    ]
}

fn reference(n: u32, batch: &[Particle], gpu: &[Particle], solids: &[Sphere]) {
    let tank = Tank::new(DVec3::splat(-0.5), DVec3::splat(1.5));
    let mut cpu = Sph::new(
        tank,
        1.0 / f64::from(n),
        f64::from(RHO),
        Pressure::Dfsph {
            iterations: ITERATIONS as usize,
            tolerance: f64::from(TOLERANCE),
        },
    );
    let mut world = World::new(Settings {
        dt: f64::from(DT),
        floor: None,
        ..Settings::default()
    });
    world.gravity = DVec3::ZERO;
    let ids = bodies(n).map(|s| {
        let mut ball =
            RigidBody::new(vec3(s.center), f64::from(s.radius), 1.0 / f64::from(s.inverse_mass));
        ball.velocity = vec3(s.velocity);
        world.add(ball)
    });
    for p in batch {
        cpu.particles.push(Marker::new(vec3(p.position), vec3(p.velocity)));
    }
    let start = Instant::now();
    let report = cpu.step_with_balls(&mut world, &ids);
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    assert!(report.density_converged && report.divergence_converged, "{report:?}");
    let mut velocity = 0.0_f64;
    let mut position = 0.0_f64;
    for (m, p) in cpu.particles.iter().zip(gpu) {
        velocity = velocity.max(m.velocity.distance(vec3(p.velocity)));
        position = position.max(m.position.distance(vec3(p.position)));
    }
    let mut dv = 0.0_f64;
    for (i, s) in ids.iter().zip(solids) {
        dv = dv.max(world.bodies()[*i].velocity.distance(vec3(s.velocity)));
    }
    println!(
        "CPU first {ms:.3} ms, fluid dx={position:e} dv={velocity:e}, body dv={dv:e}, reaction={:?}",
        report.sphere_impulse
    );
    assert!(position < 1e-5 && velocity < 1e-3 && dv < 1e-4);
}

fn run(d: &Device, q: &Queue, n: u32, compare: bool) {
    let dx = 1.0 / n as f32;
    let liquid = Liquid {
        origin: [-0.5; 3],
        cells: [2 * n; 3],
        spacing: dx,
        sound_speed: 0.0,
        viscosity: 1e-6,
    };
    let mut batch = Vec::new();
    for i in 0..n.pow(3) {
        let position = [i % n, (i / n) % n, i / (n * n)].map(|v| (v as f32 + 0.5) * dx);
        batch.push(Particle {
            position,
            velocity: [0.0; 3],
            radius: 0.5 * dx,
            lifetime: 1.0,
        });
    }
    let pool = ParticlePool::new(d, n.pow(3));
    let mut e = d.create_command_encoder(&Default::default());
    pool.emit(d, &mut e, &batch);
    q.submit([e.finish()]);
    let initial = bodies(n);
    let solver = Dfsph::new(d, &pool, liquid, ITERATIONS, TOLERANCE).with_spheres(d, RHO, &initial);
    d.poll(wgpu::Maintain::Wait);
    let mut first = None;
    let mut times = Vec::new();
    let mut drift = 0.0_f64;
    let mut reaction = 0.0_f64;
    let mut corrections = 0;
    for i in 0..9 {
        let start = Instant::now();
        let mut e = d.create_command_encoder(&Default::default());
        solver.step(d, &mut e, &pool, DT, [0.0; 3]);
        q.submit([e.finish()]);
        d.poll(wgpu::Maintain::Wait);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let r = solver.report(d, q);
        assert!(r.accepted(), "step {i}: {r:?}");
        corrections += r.density.iterations + r.divergence.iterations;
        let solids = solver.spheres(d, q);
        let particles = download::<Particle>(d, q, pool.state(), batch.len());
        let mut momentum = DVec3::ZERO;
        for p in &particles {
            assert!(vec3(p.position).is_finite() && vec3(p.velocity).is_finite());
            momentum += vec3(p.velocity);
        }
        momentum *= f64::from(RHO * dx.powi(3));
        let mut impulse = DVec3::ZERO;
        for (a, b) in solids.iter().zip(initial) {
            impulse += (vec3(a.velocity) - vec3(b.velocity)) / f64::from(b.inverse_mass);
            assert!(a.velocity[2] > b.velocity[2]);
        }
        reaction = impulse.z;
        drift = drift.max((momentum + impulse).length());
        if i == 0 {
            println!("{} GPU first {ms:.3} ms, impulse={reaction:e}, {r:?}", batch.len());
            first = Some((particles, solids));
        } else if i >= 2 {
            times.push(ms);
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{} median {:.3} ms, total corrections {corrections}, final impulse={reaction:e}, peak momentum drift={drift:e}",
        batch.len(),
        times[3]
    );
    assert!(drift < 1e-4 && reaction > 1e-3 && corrections > 0);
    if compare {
        let (points, solids) = first.unwrap();
        reference(n, &batch, &points, &solids);
    }
}

fn main() {
    let (d, q, info) = pollster::block_on(headless()).unwrap();
    println!("{} {:?}", info.name, info.backend);
    let compare = std::env::args().any(|arg| arg == "--cpu");
    for n in [32, 48] {
        run(&d, &q, n, compare);
    }
}
