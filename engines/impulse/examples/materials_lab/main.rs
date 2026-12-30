//! Run all five experiments without a renderer or display.
#[path = "../../benchmarks/impact.rs"]
mod impact;
mod record;

use athena_impulse::{
    DVec3, GRAVITY,
    mpm::{Floor, Law, Material, Point, Solver},
};
use record::Recording;
use std::time::Instant;

fn drop_case(name: &str, law: Law) -> Recording {
    let material = Material {
        density: 1000.0,
        young: 42000.0,
        poisson: 0.24,
        law,
    };
    let spacing = 0.025;
    let mut pts = Vec::new();
    for i in 0..10 {
        for j in 0..10 {
            for k in 0..10 {
                let xyz = DVec3::new(i as f64 - 4.5, j as f64 - 4.5, k as f64);
                let x = spacing * xyz + DVec3::Z * 0.285;
                pts.push(Point::new(x, -DVec3::Z, spacing.powi(3), material).unwrap());
            }
        }
    }
    let mut solver = Solver::new(0.05).unwrap();
    let floor = Some(Floor {
        height: 0.0,
        friction: 0.36,
    });
    let mut recording = Recording::new(name, spacing * 0.56);
    let mass: f64 = pts.iter().map(Point::mass).sum();
    let mut mass_error = 0.0_f64;
    let mut yielded = vec![false; pts.len()];
    let mut steps = 0;
    let mut t = 0.0;
    let mut max_nodes = 0;
    let mut peak_speed = 0.0_f64;
    let mut low = f64::INFINITY;
    let mut high = 0.0_f64;
    let start = Instant::now();
    for frame in 0..=60 {
        let time = frame as f64 * 0.01;
        while time - t > 1e-12 {
            let dt = solver.suggested_dt(&pts).min(0.001).min(time - t);
            assert!(dt > 1e-10 && steps < 10000);
            let report = solver.step(&mut pts, dt, GRAVITY, floor).unwrap();
            steps += 1;
            t += dt;
            mass_error = mass_error.max((report.grid_mass / mass - 1.0).abs());
            max_nodes = max_nodes.max(report.active_nodes);
            peak_speed = peak_speed.max(report.max_speed);
            for (flag, p) in yielded.iter_mut().zip(&pts) {
                let state = p.state();
                *flag |= state.yielded;
                let j = state.plastic_j * state.elastic.determinant();
                low = low.min(j);
                high = high.max(j);
            }
        }
        let height = pts.iter().map(|p| p.position.z).fold(0.0, f64::max);
        let left = pts.iter().map(|p| p.position.x).fold(f64::INFINITY, f64::min);
        let right = pts.iter().map(|p| p.position.x).fold(f64::NEG_INFINITY, f64::max);
        let width = right - left;
        let total = yielded.iter().filter(|flag| **flag).count();
        recording.frame(time, pts.iter().map(|p| p.position), [height, width, total as f64]);
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{name} count={} steps={steps} ms={ms:.2} peak_nodes={max_nodes} mass_error={mass_error:.3e} J=[{low:.4},{high:.4}] speed={peak_speed:.3} [top,width,yielded]={:?}",
        pts.len(),
        recording.stats.last().unwrap()
    );
    assert!(mass_error < 1e-10 && low > 0.0 && high.is_finite());
    recording
}

fn brittle(speed: f64, refinement: usize) -> Recording {
    let mut model = impact::tile(speed);
    let dt = impact::DT / refinement as f64;
    let steps = impact::STEPS * refinement;
    let mut recording = Recording::new("Impact", model.particles()[1].radius);
    recording.striker = model.particles()[impact::STRIKER].radius;
    let start = Instant::now();
    let mut report = athena_impulse::fracture::cohesive::Report::default();
    let mut first_contact = None;
    let mut first_break = None;
    let mut peak = 0;
    for tick in 0..=steps {
        if tick % (10 * refinement) == 0 {
            recording
                .damage
                .push(model.damage().into_iter().map(|x| (x * 100.0).round() as u8).collect());
            let components = model.components().len() - 1;
            let values = [report.broken as f64, components as f64, report.dissipated];
            recording.frame(tick as f64 * dt, model.particles().iter().map(|p| p.position), values);
        }
        if tick < steps {
            report = model.step(dt, DVec3::ZERO, &[]).unwrap();
            if report.contacts > 0 {
                first_contact.get_or_insert(tick);
            }
            if report.broken > 0 {
                first_break.get_or_insert(tick);
            }
            peak = peak.max(report.contacts);
        }
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let p0 = model.particles()[0].mass * speed;
    let momentum: DVec3 = model.particles().iter().map(|p| p.mass * p.velocity).sum();
    let drift = momentum.distance(p0 * DVec3::Y);
    assert!(drift < 1e-9);
    let mut sizes: Vec<_> = model.components().iter().skip(1).map(Vec::len).collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    println!(
        "impact speed={speed} steps={} ms={ms:.2} nodes={} bonds={} drift={drift:.2e} peak_contacts={peak} contact={first_contact:?} break={first_break:?} [broken,components,work]={:?} largest={:?}",
        steps,
        model.particles().len(),
        model.bonds().len(),
        recording.stats.last().unwrap(),
        &sizes[..sizes.len().min(8)]
    );
    recording
}

fn main() -> std::io::Result<()> {
    if std::env::args().any(|arg| arg == "--impact-sweep") {
        for speed in [1.0, 1.5, 5.0, 9.0, 13.0, 17.0] {
            brittle(speed, 1);
        }
        brittle(13.0, 2);
        return Ok(());
    }
    let records = [
        drop_case(
            "Snow",
            Law::Snow {
                compression: 0.025,
                tension: 0.008,
                hardening: 5.0,
            },
        ),
        drop_case(
            "Sand",
            Law::Sand {
                friction_angle: 32.0_f64.to_radians(),
            },
        ),
        drop_case(
            "Clay",
            Law::Clay {
                yield_stress: 1800.0,
            },
        ),
        drop_case("Rubber", Law::Rubber),
        brittle(13.0, 1),
    ];
    record::save(&records)
}
