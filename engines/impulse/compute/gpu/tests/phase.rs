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

fn seed(n: usize, enthalpy: f64) -> System {
    let m = Material {
        curve: Curve {
            melting_point: 300.0,
            solid_capacity: 2.0,
            liquid_capacity: 4.0,
            latent_heat: 100.0,
        },
        cohesion: Cohesion {
            stiffness: 1000.0,
            contact_stiffness: 500.0,
            onset: 0.01,
            failure: 0.03,
        },
        spacing: 1.0,
        density: 1.0,
        horizon: 1.2,
        conductance: 0.2,
        fracture_heat_fraction: 0.8,
        sound_speed: 5.0,
        viscosity: 0.01,
    };
    let vapor = Vapor {
        boiling_point: 350.0,
        latent_heat: 500.0,
        gas_capacity: 3.0,
        liquid_density: 0.8,
        gas_density: 0.25,
    };
    let mut points = Vec::new();
    for i in 0..n {
        let x = i as f64 - 0.5 * (n - 1) as f64;
        points.push(Point {
            position: x * DVec3::X,
            velocity: 2.0 * x.signum() * DVec3::X,
            enthalpy,
        });
    }
    System::with_vapor(m, points, vapor).unwrap()
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn damage_boiling_and_refreeze_match_cpu() {
    let (d, q, _) = pollster::block_on(headless()).unwrap();
    let mut cpu = seed(2, -10.0);
    let s = Solver::new(&d, &cpu, [-3.0; 3], [6.0; 3], 4).unwrap();
    let mut peak = 0.0_f64;
    let mut broken = 0;
    let mut formed = 0;
    for tick in 0..25 {
        let heat = match tick {
            10 => 60.0,
            11 => 100.0,
            12 => 400.0,
            13 => 300.0,
            14 => -400.0,
            15 => -350.0,
            16 => -120.0,
            _ => 0.0,
        };
        let r = cpu.step(0.001, DVec3::ZERO, &[], &[heat; 2]).unwrap();
        let h = upload(&d, &[heat as f32; 2]);
        let mut e = d.create_command_encoder(&Default::default());
        s.step(&d, &mut e, 0.001, [0.0; 3], &h);
        q.submit([e.finish()]);
        let report = s.report(&d, &q);
        assert!(report.accepted(), "tick {tick} {report:?}");
        let ledger = s.balance(&d, &q).unwrap();
        assert!((ledger.fracture_work - r.fracture_work).abs() < 1e-5);
        assert!((ledger.residual - r.balance.residual).abs() < 0.001, "{ledger:?} {:?}", r.balance);
        assert_eq!(r.broken, report.broken as usize);
        assert_eq!(r.formed, report.formed as usize);
        broken += r.broken;
        formed += r.formed;
        for (p, c) in s.points(&d, &q).iter().zip(cpu.particles()) {
            assert!(c.position.distance(DVec3::from_array(p.position.map(f64::from))) < 1e-5);
            assert!(c.velocity.distance(DVec3::from_array(p.velocity.map(f64::from))) < 1e-4);
            peak = peak.max((f64::from(p.enthalpy) - c.enthalpy).abs());
        }
    }
    eprintln!("peak enthalpy difference {peak:e}");
    assert!(peak < 0.001 && broken >= 1 && formed >= 1);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn insufficient_slots_reject_refreezing_without_mutation() {
    let (d, q, _) = pollster::block_on(headless()).unwrap();
    let s = Solver::new(&d, &seed(3, 140.0), [-3.0; 3], [6.0; 3], 1).unwrap();
    let before = s.points(&d, &q);
    let links = s.links(&d, &q);
    let mut e = d.create_command_encoder(&Default::default());
    s.step(&d, &mut e, 0.001, [0.0; 3], &upload(&d, &[-150.0_f32; 3]));
    q.submit([e.finish()]);
    assert_ne!(s.report(&d, &q).failure & 8, 0);
    assert!(s.balance(&d, &q).is_none());
    assert_eq!(s.points(&d, &q), before);
    assert_eq!(s.links(&d, &q), links);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn mpm_damage_tracks_cpu_and_rejects_large_dt() {
    use athena_impulse::{fracture::damage::Law, mpm};
    use impulse_fields::{
        grid::{Domain, Grid, Method, Rubber},
        particles::{Particle, ParticlePool},
    };
    let (d, q, _) = pollster::block_on(headless()).unwrap();
    let law = Law {
        onset: 0.005,
        failure: 0.045,
        residual: 0.01,
    };
    let material = mpm::Material {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        law: mpm::Law::Rubber,
    };
    let rubber = Rubber {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        rest_volume: 0.03125_f32.powi(3),
        floor: None,
    };
    let mut cpu = mpm::Solver::new(0.0625).unwrap();
    let mut markers = Vec::new();
    let mut batch = Vec::new();
    for i in 0..512 {
        let x = (DVec3::new((i % 8) as f64, ((i / 8) % 8) as f64, (i / 64) as f64) - 3.5) * 0.03125;
        let v = DVec3::new(3.0 * x.x, -x.y, 0.5 * x.x);
        markers.push(
            mpm::Point::new(x, v, 0.03125_f64.powi(3), material).unwrap().with_damage(law).unwrap(),
        );
        batch.push(Particle {
            position: x.as_vec3().to_array(),
            velocity: v.as_vec3().to_array(),
            radius: 0.015625,
            lifetime: 1.0,
        });
    }
    let pool = ParticlePool::new(&d, 512);
    let mut e = d.create_command_encoder(&Default::default());
    pool.emit(&d, &mut e, &batch);
    q.submit([e.finish()]);
    let domain = Domain {
        origin: [-0.5; 3],
        cells: [16; 3],
        spacing: 0.0625,
    };
    let g = Grid::new(&d, pool, domain, Method::MlsMpm(rubber)).with_damage(law);
    for _ in 0..10 {
        let mut e = d.create_command_encoder(&Default::default());
        g.step(&d, &mut e, 0.001, [0.0; 3]);
        q.submit([e.finish()]);
        assert!(g.report(&d, &q).accepted());
        cpu.step(&mut markers, 0.001, DVec3::ZERO, None).unwrap();
    }
    let before = g.damage(&d, &q, 512);
    let mut peak = 0.0_f64;
    let mut work = 0.0_f64;
    for (a, b) in before.iter().zip(&markers) {
        peak = peak.max((a.damage - b.damage().damage).abs());
        work = work.max((a.released - b.damage().released).abs());
    }
    eprintln!("MPM damage error {peak:e}, released work error {work:e}");
    assert!(before.iter().any(|a| a.damage > 0.5) && peak < 0.0005 && work < 1e-6);
    let mut e = d.create_command_encoder(&Default::default());
    g.step(&d, &mut e, 0.1, [0.0; 3]);
    q.submit([e.finish()]);
    assert!(!g.report(&d, &q).accepted());
    assert_eq!(before, g.damage(&d, &q, 512));
}
