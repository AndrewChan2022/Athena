//! Pull apart a lattice, melt and boil its central quarter, then cool it.
//! The GPU advances all particles and bonds without intermediate state uploads.
use athena_impulse::{
    DVec3,
    coupling::phase::{Material, Point, System},
    fracture::cohesive::Cohesion,
    thermal::phase::{Curve, Vapor},
};
use impulse_fields::{
    compute::{headless, upload},
    phase::Solver,
};
use std::time::Instant;
use wgpu::{Device, Queue};

const DX: f64 = 0.03125;
const DT: f32 = 0.000125;

fn make_block(n: usize) -> System {
    let m = Material {
        curve: Curve {
            melting_point: 273.15,
            solid_capacity: 2100.0,
            liquid_capacity: 4180.0,
            latent_heat: 334000.0,
        },
        cohesion: Cohesion {
            stiffness: 4000.0,
            contact_stiffness: 1000.0,
            onset: 0.008,
            failure: 0.03,
        },
        spacing: DX,
        density: 1000.0,
        horizon: DX * 1.1,
        conductance: 0.5,
        fracture_heat_fraction: 0.5,
        sound_speed: 8.0,
        viscosity: 0.001,
    };
    // Moderate expansion and a reduced vaporization threshold for a short
    // numerical test of the equation of state at fixed spatial resolution.
    let vapor = Vapor {
        boiling_point: 323.15,
        latent_heat: 120000.0,
        gas_capacity: 2000.0,
        liquid_density: 950.0,
        gas_density: 700.0,
    };
    let mut points = Vec::with_capacity(n.pow(3));
    for i in 0..n.pow(3) {
        let q = DVec3::new((i % n) as f64, ((i / n) % n) as f64, (i / (n * n)) as f64);
        let position = DX * (q + 0.5 - n as f64 * 0.5);
        points.push(Point {
            position,
            velocity: 0.65 * position.x.signum() * DVec3::X,
            enthalpy: -10500.0,
        });
    }
    System::with_vapor(m, points, vapor).unwrap()
}

fn bench(d: &Device, q: &Queue, n: usize, reference: bool) {
    let mut cpu = make_block(n);
    let m = cpu.material();
    let vapor = cpu.vapor();
    let solver = Solver::new(d, &cpu, [-1.0; 3], [2.0; 3], 12).unwrap();
    let sources = [0.0, 360000.0, -360000.0].map(|pulse| {
        let mut values = Vec::new();
        for i in 0..n.pow(3) {
            let inside = (3 * n / 8..5 * n / 8).contains(&(i % n));
            let heat = if inside {
                pulse * m.mass()
            } else {
                0.0
            };
            values.push(heat as f32);
        }
        let buffer = upload(d, &values);
        (buffer, values)
    });
    let mut broken = 0;
    let mut formed = 0;
    let mut times = Vec::new();
    let mut peak_gas = 0.0_f64;
    let mut peak_drift = 0.0_f64;
    let mut peak_dx = 0.0_f64;
    let mut peak_dv = 0.0_f64;
    let mut peak_dh = 0.0_f64;
    let mut residual = 0.0;
    let mut heat_input = 0.0;
    let mut cpu_ms = 0.0;
    d.poll(wgpu::Maintain::Wait);
    for tick in 0..24 {
        let pulse = match tick {
            12 | 14 => 1,
            18 | 21 => 2,
            _ => 0,
        };
        let (buffer, values) = &sources[pulse];
        let start = Instant::now();
        let mut e = d.create_command_encoder(&Default::default());
        solver.step(d, &mut e, DT, [0.0; 3], buffer);
        q.submit([e.finish()]);
        d.poll(wgpu::Maintain::Wait);
        let ms = 1000.0 * start.elapsed().as_secs_f64();
        times.push(ms);
        let r = solver.report(d, q);
        assert!(r.accepted(), "{n} tick {tick}: {r:?}");
        broken += r.broken;
        formed += r.formed;
        let balance = solver.balance(d, q).unwrap();
        residual += balance.residual;
        heat_input += balance.external_heat.abs();
        let result = solver.points(d, q);
        let mut momentum = DVec3::ZERO;
        let mut gas = 0.0;
        let mut liquid = 0.0;
        if reference {
            let heat: Vec<_> = values.iter().map(|&v| f64::from(v)).collect();
            let clock = Instant::now();
            let c = cpu.step(f64::from(DT), DVec3::ZERO, &[], &heat).unwrap();
            cpu_ms += clock.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(c.broken, r.broken as usize);
            assert_eq!(c.formed, r.formed as usize);
        }
        for (i, p) in result.iter().enumerate() {
            let v = DVec3::from_array(p.velocity.map(f64::from));
            let x = DVec3::from_array(p.position.map(f64::from));
            assert!(x.is_finite() && v.is_finite());
            let h = f64::from(p.enthalpy);
            let (_, phase) = m.curve.mixture(h, m.density, vapor).unwrap();
            gas += phase.gas * m.mass();
            liquid += phase.liquid * m.mass();
            momentum += v * m.mass();
            if reference {
                let a = cpu.particles()[i];
                peak_dx = peak_dx.max(a.position.distance(x));
                peak_dv = peak_dv.max(a.velocity.distance(v));
                peak_dh = peak_dh.max((a.enthalpy - h).abs());
            }
        }
        peak_drift = peak_drift.max(momentum.length());
        peak_gas = peak_gas.max(gas);
        if pulse != 0 {
            println!("{} tick {tick}, liquid {liquid:.3} kg, gas {gas:.3} kg, {ms:.3} ms", n.pow(3));
        }
        if tick == 23 {
            assert!(liquid + gas < 1e-6);
        }
    }
    let total = times.iter().sum::<f64>();
    times.sort_by(f64::total_cmp);
    println!(
        "{} points, median {:.3} ms, total {total:.3} ms, broken {broken} formed {formed}, gas {peak_gas:.6} kg, drift {peak_drift:e}",
        n.pow(3),
        (times[11] + times[12]) * 0.5
    );
    println!("Net energy residual {residual:.6e} J for {heat_input:.3e} J absolute heat throughput");
    assert!(residual.abs() < 1e-5 * heat_input);
    assert!(broken > 0 && formed > 0 && peak_gas > 0.0 && peak_drift < 1e-3);
    if reference {
        println!("CPU total {cpu_ms:.3} ms, parity dx={peak_dx:e} dv={peak_dv:e} dh={peak_dh:e}");
        assert!(peak_dx < 1e-5 && peak_dv < 1e-3 && peak_dh < 1.0);
    }
}

fn main() {
    let (d, q, info) = pollster::block_on(headless()).unwrap();
    println!("{} {:?}", info.name, info.backend);
    bench(&d, &q, 8, true);
    let full = std::env::args().any(|arg| arg == "--cpu");
    for n in [32, 48] {
        bench(&d, &q, n, full);
    }
}
