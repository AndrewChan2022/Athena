//! End-to-end GPU step timings, excluding initialization, validation and rendering.
//! Pass --cpu for a double-precision first-step comparison at each size.
//! --mg selects 48 multigrid PCG iterations instead of 128 Jacobi PCG iterations.
use athena_impulse::{
    DVec3,
    fluid::{Flip, Pressure, Sph, Tank, Transfer},
    mpm,
};
use impulse_fields::{
    compute::{download, headless},
    grid::{Domain, Grid, Method, Rubber},
    particles::{Particle, ParticlePool},
    sph::{Dfsph, Liquid},
};
use std::time::Instant;
use wgpu::{Device, Queue};

const DT: f32 = 0.0005;
const GRAVITY: [f32; 3] = [0.0, 0.0, -9.81];

fn block(d: &Device, q: &Queue, n: u32) -> ParticlePool {
    let mut data = Vec::new();
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let p = [x, y, z].map(|i| (i as f32 + 0.5) / n as f32);
                data.push(Particle {
                    position: p,
                    velocity: [0.5 - p[0], 0.5 - p[1], 0.5 - p[2]],
                    radius: 0.5 / n as f32,
                    lifetime: 1.0,
                });
            }
        }
    }
    let pool = ParticlePool::new(d, data.len() as u32);
    let mut e = d.create_command_encoder(&Default::default());
    pool.emit(d, &mut e, &data);
    q.submit([e.finish()]);
    d.poll(wgpu::Maintain::Wait);
    pool
}

fn check_against_cpu(n: u32, method: Option<Method>, gpu: &[Particle]) {
    let dx = 1.0 / f64::from(n);
    let tank = Tank::new(DVec3::splat(-0.25), DVec3::splat(1.25));
    let mut markers = Tank::new(DVec3::ZERO, DVec3::ONE).block(dx);
    for p in &mut markers {
        p.velocity = DVec3::splat(0.5) - p.position;
    }
    let dt = f64::from(DT);
    let start;
    let elapsed;
    match method {
        None => {
            let mut solver = Sph::new(
                tank,
                dx,
                1000.0,
                Pressure::Dfsph {
                    iterations: 192,
                    tolerance: 0.001,
                },
            );
            solver.viscosity = 0.001;
            solver.particles = markers;
            start = Instant::now();
            let r = solver.step(dt, athena_impulse::GRAVITY);
            elapsed = start.elapsed();
            assert!(r.density_converged && r.divergence_converged);
            markers = solver.particles;
        }
        Some(Method::MlsMpm(rubber)) => {
            let material = mpm::Material {
                young: f64::from(rubber.young),
                poisson: f64::from(rubber.poisson),
                density: f64::from(rubber.density),
                law: mpm::Law::Rubber,
            };
            let mut solver = mpm::Solver::new(2.0 * dx).unwrap();
            let mut points = Vec::with_capacity(markers.len());
            for p in &markers {
                points.push(mpm::Point::new(p.position, p.velocity, dx.powi(3), material).unwrap());
            }
            start = Instant::now();
            solver.step(&mut points, dt, athena_impulse::GRAVITY, None).unwrap();
            elapsed = start.elapsed();
            for (p, m) in points.iter().zip(&mut markers) {
                m.position = p.position;
                m.velocity = p.velocity;
            }
        }
        Some(transfer) => {
            let scheme = match transfer {
                Method::Pic => Transfer::Pic,
                Method::Flip(a) => Transfer::Flip(f64::from(a)),
                Method::Apic => Transfer::Apic,
                Method::MlsMpm(_) | Method::Plastic(_, _) => unreachable!(),
            };
            let mut solver = Flip::new(tank, 2.0 * dx, 1000.0, scheme);
            solver.tolerance.relative = 1e-5;
            solver.tolerance.absolute = 1e-7;
            solver.tolerance.max_iterations = 128;
            solver.particles = markers;
            start = Instant::now();
            solver.step(dt).unwrap();
            elapsed = start.elapsed();
            markers = solver.particles;
        }
    }
    assert_eq!(markers.len(), gpu.len());
    let mut position = 0.0_f64;
    let mut velocity = 0.0_f64;
    for (m, p) in markers.iter().zip(gpu) {
        let x = DVec3::from_array(p.position.map(f64::from));
        let v = DVec3::from_array(p.velocity.map(f64::from));
        assert!(x.is_finite() && v.is_finite() && m.position.is_finite() && m.velocity.is_finite());
        position = position.max(m.position.distance(x));
        velocity = velocity.max(m.velocity.distance(v));
    }
    println!(
        "CPU first step {:.3} ms, peak dx={position:e} dv={velocity:e}",
        elapsed.as_secs_f64() * 1000.0
    );
    assert!(position < 1e-5 && velocity < 1e-3);
}

fn measure(
    d: &Device,
    q: &Queue,
    mut step: impl FnMut(&mut wgpu::CommandEncoder),
    mut validate: impl FnMut(usize),
) -> f64 {
    let mut times = Vec::new();
    let mut first = 0.0;
    for i in 0..9 {
        let start = Instant::now();
        let mut e = d.create_command_encoder(&Default::default());
        step(&mut e);
        q.submit([e.finish()]);
        d.poll(wgpu::Maintain::Wait);
        if i == 0 {
            first = start.elapsed().as_secs_f64() * 1000.0;
        }
        if i >= 2 {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        validate(i);
    }
    times.sort_by(f64::total_cmp);
    println!("GPU first step {first:.3} ms");
    times[3]
}

fn main() {
    let multigrid = std::env::args().any(|arg| arg == "--mg");
    let compare = std::env::args().any(|arg| arg == "--cpu");
    let (d, q, info) = pollster::block_on(headless()).unwrap();
    println!("{} {:?}", info.name, info.backend);
    for n in [32u32, 48] {
        let dx = 1.0 / n as f32;
        let origin = [-0.25; 3];
        let liquid = Liquid {
            origin,
            cells: [n * 3 / 2; 3],
            spacing: dx,
            sound_speed: 0.0,
            viscosity: 0.001,
        };
        let pool = block(&d, &q, n);
        let dfsph = Dfsph::new(&d, &pool, liquid, 192, 0.001);
        let mut snapshot = Vec::new();
        let mut iterations = 0;
        let time = measure(
            &d,
            &q,
            |e| {
                dfsph.step(&d, e, &pool, DT, GRAVITY);
            },
            |i| {
                let r = dfsph.report(&d, &q);
                assert!(r.accepted(), "DFSPH step {i}: {r:?}");
                if i == 0 && compare {
                    snapshot = download::<Particle>(&d, &q, pool.state(), n.pow(3) as usize);
                }
                iterations += r.density.iterations + r.divergence.iterations;
            },
        );
        println!("{} DFSPH {time:.3} ms, total corrections {iterations}", n.pow(3));
        if compare {
            check_against_cpu(n, None, &snapshot);
        }
        for p in download::<Particle>(&d, &q, pool.state(), n.pow(3) as usize) {
            assert!(p.position.iter().chain(&p.velocity).all(|x| x.is_finite()));
        }
        let domain = Domain {
            origin,
            cells: [n * 3 / 4; 3],
            spacing: 2.0 * dx,
        };
        let material = Rubber {
            young: 24000.0,
            poisson: 0.2,
            density: 1000.0,
            rest_volume: dx.powi(3),
            floor: None,
        };
        for method in [Method::Flip(0.95), Method::Apic, Method::MlsMpm(material)] {
            let mut g = Grid::new(&d, block(&d, &q, n), domain, method);
            g.pressure.multigrid = multigrid;
            g.pressure.iterations = if multigrid {
                48
            } else {
                128
            };
            let mut peak = 0.0_f32;
            let mut iterations = 0;
            let time = measure(
                &d,
                &q,
                |e| {
                    g.step(&d, e, DT, GRAVITY);
                },
                |i| {
                    let r = g.report(&d, &q);
                    assert!(r.accepted(), "{method:?} step {i}: {r:?}");
                    if i == 0 && compare {
                        snapshot = download::<Particle>(&d, &q, g.pool().state(), n.pow(3) as usize);
                    }
                    peak = peak.max(r.divergence_after);
                    if let Some(p) = r.pressure {
                        iterations += p.iterations;
                    }
                },
            );
            let particles = download::<Particle>(&d, &q, g.pool().state(), n.pow(3) as usize);
            for p in particles {
                assert!(p.position.iter().chain(&p.velocity).all(|x| x.is_finite()));
            }
            println!(
                "{} {method:?} {time:.3} ms, total PCG iterations {iterations} peak divergence {peak:e}",
                n.pow(3)
            );
            if compare {
                check_against_cpu(n, Some(method), &snapshot);
            }
        }
    }
}
