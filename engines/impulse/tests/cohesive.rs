#[path = "../benchmarks/impact.rs"]
mod impact;
use athena_impulse::{
    DVec3,
    fracture::cohesive::{Cohesion, Error, Lattice, Particle},
};
use impact::{DT, STEPS, STRIKER, tile};

fn pair(speed: f64) -> Lattice {
    let ps = [-1.0, 1.0].map(|s| Particle {
        position: s * 0.5 * DVec3::X,
        velocity: s * speed * DVec3::X,
        mass: 1.0,
        radius: 0.2,
    });
    let law = Cohesion {
        stiffness: 1000.0,
        onset: 0.01,
        failure: 0.03,
        contact_stiffness: 1000.0,
    };
    Lattice::new(ps.to_vec(), 1.1, law).unwrap()
}

#[test]
fn free_separation_balances_kinetic_energy_and_fracture_work() {
    let mut model = pair(1.0);
    let mut work = 0.0;
    for _ in 0..2000 {
        let report = model.step(0.00001, DVec3::ZERO, &[]).unwrap();
        assert!(report.dissipated >= work);
        work = report.dissipated;
    }
    let kinetic: f64 =
        model.particles().iter().map(|p| 0.5 * p.mass * p.velocity.length_squared()).sum();
    assert!((kinetic + work - 1.0).abs() < 1e-6);
    assert_eq!(model.components().len(), 2);
    assert!((work - 0.15).abs() < 1e-12);
}

#[test]
fn subcritical_loading_and_compression_leave_network_intact() {
    let mut model = pair(-0.12);
    for _ in 0..500 {
        model.step(0.001, DVec3::ZERO, &[]).unwrap();
    }
    assert_eq!(model.bonds()[0].damage, 0.0);
    assert_eq!(model.components().len(), 1);
    let mut compress = pair(-2.0);
    for _ in 0..20 {
        compress.step(0.001, DVec3::ZERO, &[]).unwrap();
    }
    assert_eq!(compress.bonds()[0].damage, 0.0);
}

#[test]
fn rejected_loads_do_not_mutate_state() {
    let mut model = pair(0.0);
    let start = model.particles()[0].position;
    assert!(matches!(model.step(1.0, DVec3::ZERO, &[]), Err(Error::TimeStep)));
    assert!(matches!(model.step(0.001, DVec3::ZERO, &[DVec3::X]), Err(Error::InvalidInput)));
    assert_eq!(model.particles()[0].position, start);
}

fn momenta(model: &Lattice) -> (DVec3, DVec3) {
    let mut p = DVec3::ZERO;
    let mut l = DVec3::ZERO;
    for b in model.particles() {
        p += b.mass * b.velocity;
        l += b.mass * b.position.cross(b.velocity);
    }
    (p, l)
}

#[test]
fn impact_preserves_momenta_and_splits_only_after_contact() {
    let mut model = tile(13.0);
    let (p, l) = momenta(&model);
    assert_eq!(model.components().len(), 2);
    assert_eq!(model.components()[0], [STRIKER]);
    let mut contact = false;
    let mut broken = 0;
    for _ in 0..STEPS {
        let report = model.step(DT, DVec3::ZERO, &[]).unwrap();
        contact |= report.contacts > 0;
        assert!(report.broken >= broken);
        broken = report.broken;
        if !contact {
            assert_eq!(broken, 0);
        }
    }
    let (q, k) = momenta(&model);
    eprintln!("broken={broken}/{} components={}", model.bonds().len(), model.components().len());
    assert!(contact && broken > 0 && model.components().len() > 2);
    let chunks = model.components().iter().filter(|g| g.len() > 30).count();
    assert!(chunks >= 2);
    assert!(model.damage().iter().all(|d| (0.0..=1.0).contains(d)));
    assert!(q.distance(p) < 1e-10 && k.distance(l) < 1e-10);
}
