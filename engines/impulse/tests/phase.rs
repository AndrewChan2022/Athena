use athena_impulse::{
    DVec3,
    coupling::phase::{Error, Material, Point, System},
    fluid::{Pressure, Sph, Tank},
    fracture::cohesive::{Cohesion, Lattice, Particle},
    thermal::phase::{Curve, State},
};

fn material() -> Material {
    Material {
        curve: Curve {
            melting_point: 300.0,
            solid_capacity: 2.0,
            liquid_capacity: 4.0,
            latent_heat: 100.0,
        },
        cohesion: Cohesion {
            stiffness: 1000.0,
            onset: 0.01,
            failure: 0.03,
            contact_stiffness: 500.0,
        },
        spacing: 1.0,
        density: 1.0,
        horizon: 1.2,
        conductance: 0.0,
        fracture_heat_fraction: 0.0,
        sound_speed: 5.0,
        viscosity: 0.0,
    }
}

fn pair(speed: f64, enthalpy: f64) -> Vec<Point> {
    [-1.0, 1.0]
        .into_iter()
        .map(|sign| Point {
            position: sign * 0.5 * DVec3::X,
            velocity: sign * speed * DVec3::X,
            enthalpy,
        })
        .collect()
}

#[test]
fn latent_heat_is_reversible_and_clamps_temperature() {
    let curve = material().curve;
    for (h, t, f) in [
        (-20.0, 290.0, 0.0),
        (0.0, 300.0, 0.0),
        (25.0, 300.0, 0.25),
        (100.0, 300.0, 1.0),
        (140.0, 310.0, 1.0),
    ] {
        let state = State {
            temperature: t,
            liquid_fraction: f,
        };
        assert_eq!(curve.enthalpy(state).unwrap(), h);
        assert_eq!(curve.state(h).unwrap(), state);
    }
    assert!(curve.state(-600.0).is_err());
    assert!(
        curve
            .enthalpy(State {
                temperature: 299.0,
                liquid_fraction: 0.5
            })
            .is_err()
    );
    let mut s = System::new(material(), pair(0.0, -20.0)).unwrap();
    for q in [20.0, 25.0, 75.0, 40.0, -40.0, -75.0, -25.0, -20.0] {
        let r = s.step(0.001, DVec3::ZERO, &[], &[q, q]).unwrap();
        assert_eq!(r.external_heat, 2.0 * q);
        assert_eq!(r.liquid_mass, 2.0 * s.states()[0].liquid_fraction);
    }
    assert_eq!(s.particles(), pair(0.0, -20.0));
    assert_eq!(s.bonds().len(), 1);
}

#[test]
fn conduction_balances_enthalpy_through_melting() {
    let mut m = material();
    m.conductance = 100.0;
    let mut points = pair(0.0, -20.0);
    points[1].enthalpy = 160.0;
    let mut s = System::new(m, points).unwrap();
    for _ in 0..150 {
        let r = s.step(0.005, DVec3::ZERO, &[], &[]).unwrap();
        assert!((r.thermal_energy - 140.0).abs() < 1e-10);
        assert!(s.states()[0].temperature <= s.states()[1].temperature + 1e-12);
    }
    assert!(s.states()[0].liquid_fraction > 0.39);
    assert!((s.states()[1].temperature - 300.0).abs() < 1e-6);
}

#[test]
fn dry_solid_matches_cohesive_lattice() {
    let m = material();
    let points = pair(1.0, -20.0);
    let original = points
        .iter()
        .map(|p| Particle {
            position: p.position,
            velocity: p.velocity,
            mass: m.mass(),
            radius: 0.5 * m.spacing,
        })
        .collect();
    let mut reference = Lattice::new(original, m.horizon, m.cohesion).unwrap();
    let mut s = System::new(m, points).unwrap();
    let mut work = 0.0;
    for _ in 0..200 {
        let r = s.step(0.0001, DVec3::ZERO, &[], &[]).unwrap();
        work += r.fracture_work;
        let expected = reference.step(0.0001, DVec3::ZERO, &[]).unwrap();
        assert!((work - expected.dissipated).abs() < 1e-12);
        assert_eq!(s.bonds(), reference.bonds());
        for (a, b) in s.particles().iter().zip(reference.particles()) {
            assert!(a.velocity.distance(b.velocity) < 1e-12 && a.position.distance(b.position) < 1e-12);
        }
    }
    assert_eq!(s.fragments().len(), 2);
    assert!((work - 0.15).abs() < 1e-12);
}

#[test]
fn partial_melt_softens_links_and_heats_only_on_new_damage() {
    let mut m = material();
    m.fracture_heat_fraction = 0.8;
    let mut s = System::new(m, pair(2.0, 50.0)).unwrap();
    s.step(0.005, DVec3::ZERO, &[], &[]).unwrap();
    let r = s.step(0.0001, DVec3::ZERO, &[], &[]).unwrap();
    // At 2% opening the dry link carries 5 N. Half solid on both
    // ends scales force and newly dissipated work by one quarter.
    assert!((s.particles()[0].velocity.x + 2.0 - 0.000125).abs() < 1e-12);
    assert!((r.fracture_work - 0.075 * 0.25).abs() < 1e-12);
    assert!((r.fracture_heat - 0.015).abs() < 1e-12);
    let length = s.particles()[0].position.distance(s.particles()[1].position);
    let new_solid = 1.0 - s.states()[0].liquid_fraction;
    let expected = 0.5
        * 1000.0
        * (1.0 - s.bonds()[0].damage)
        * (length - 1.0).powi(2)
        * (new_solid * new_solid - 0.25);
    assert!(expected < 0.0 && (r.balance.phase_work - expected).abs() < 1e-12);
    assert!((r.thermal_energy + r.balance.phase_work - 100.015).abs() < 1e-10);
    assert!(s.states()[0].liquid_fraction > 0.5);
    let mut total = r.fracture_work;
    let mut phase_work = r.balance.phase_work;
    for _ in 0..30 {
        let next = s.step(0.0001, DVec3::ZERO, &[], &[]).unwrap();
        total += next.fracture_work;
        phase_work += next.balance.phase_work;
        assert!((next.thermal_energy + phase_work - 100.0 - total * 0.8).abs() < 1e-9);
    }
    assert_eq!(s.fragments().len(), 2);
    let last = s.step(0.0001, DVec3::ZERO, &[], &[-10.0, -10.0]).unwrap();
    assert_eq!(last.fracture_heat, 0.0);
    assert_eq!(last.formed, 0);
    assert_eq!(s.fragments().len(), 2);
}

#[test]
fn broken_links_stay_open_until_full_melt_and_refreeze() {
    let mut s = System::new(material(), pair(2.0, -10.0)).unwrap();
    for _ in 0..12 {
        s.step(0.001, DVec3::ZERO, &[], &[]).unwrap();
    }
    assert_eq!(s.bonds()[0].damage, 1.0);
    for q in [80.0, -80.0] {
        let r = s.step(0.001, DVec3::ZERO, &[], &[q, 0.0]).unwrap();
        assert_eq!(r.formed, 0);
        assert_eq!(s.fragments().len(), 2);
    }
    let melt = s.step(0.001, DVec3::ZERO, &[], &[110.0, 0.0]).unwrap();
    assert_eq!(melt.dissolved, 1);
    assert!(s.bonds().is_empty());
    assert_eq!(s.fragments(), vec![vec![1]]);
    let rest = s.particles()[0].position.distance(s.particles()[1].position);
    let v = s.particles()[0].velocity;
    let freeze = s.step(0.001, DVec3::ZERO, &[], &[-110.0, 0.0]).unwrap();
    assert_eq!(freeze.formed, 1);
    assert_eq!(s.bonds()[0].rest, rest);
    assert_eq!(s.bonds()[0].damage, 0.0);
    assert_eq!(s.particles()[0].velocity, v);
    assert_eq!(s.fragments().len(), 1);
}

#[test]
fn fully_molten_block_matches_wcsph_away_from_walls() {
    let mut m = material();
    m.spacing = 0.1;
    m.density = 1000.0;
    m.horizon = 0.12;
    let tank = Tank::new(DVec3::splat(-0.5), DVec3::splat(1.5));
    let mut reference = Sph::new(
        tank,
        m.spacing,
        m.density,
        Pressure::WeaklyCompressible {
            sound_speed: m.sound_speed,
        },
    );
    reference.viscosity = 0.0;
    reference.particles = Tank::new(DVec3::ZERO, DVec3::splat(0.6)).block(0.1);
    let mut points = Vec::new();
    for p in &mut reference.particles {
        p.position *= 0.95;
        points.push(Point {
            position: p.position,
            velocity: p.velocity,
            enthalpy: 120.0,
        });
    }
    let mut s = System::new(m, points).unwrap();
    assert!(s.fragments().is_empty());
    for _ in 0..6 {
        s.step(0.0005, DVec3::ZERO, &[], &[]).unwrap();
        reference.step(0.0005, DVec3::ZERO);
    }
    let mut peak = 0.0_f64;
    for (p, q) in s.particles().iter().zip(reference.particles) {
        assert!(p.position.distance(q.position) < 1e-12);
        assert!(p.velocity.distance(q.velocity) < 1e-11);
        peak = peak.max(p.velocity.length());
    }
    assert!(peak > 0.01);
}

#[test]
fn mixed_internal_forces_conserve_linear_and_angular_momentum() {
    fn momenta(s: &System) -> (DVec3, DVec3) {
        let mut linear = DVec3::ZERO;
        let mut angular = DVec3::ZERO;
        for p in s.particles() {
            linear += p.velocity;
            angular += p.position.cross(p.velocity);
        }
        (linear, angular)
    }
    let mut m = material();
    m.viscosity = 0.2;
    let mut points = pair(0.1, 30.0);
    points.push(Point {
        position: DVec3::Y * 0.65,
        velocity: DVec3::new(0.1, -0.2, 0.4),
        enthalpy: 120.0,
    });
    let mut s = System::new(m, points).unwrap();
    let (p, l) = momenta(&s);
    for _ in 0..40 {
        s.step(0.001, DVec3::ZERO, &[], &[]).unwrap();
    }
    let (p1, l1) = momenta(&s);
    assert!(p.distance(p1) < 1e-12 && l.distance(l1) < 1e-12);
}

#[test]
fn rejected_thermal_or_mechanical_trial_restores_every_field() {
    let mut s = System::new(material(), pair(1.0, -20.0)).unwrap();
    let original = s.particles().to_vec();
    let states = s.states().to_vec();
    let bonds = s.bonds().to_vec();
    assert!(matches!(s.step(1.0, DVec3::ZERO, &[], &[120.0, 120.0]), Err(Error::TimeStep { .. })));
    assert_eq!(s.step(0.001, DVec3::ZERO, &[], &[-1000.0, 0.0]).unwrap_err(), Error::InvalidTemperature);
    assert_eq!(s.step(0.001, DVec3::ZERO, &[], &[f64::NAN, 0.0]).unwrap_err(), Error::InvalidInput);
    assert_eq!(s.particles(), original);
    assert_eq!(s.states(), states);
    assert_eq!(s.bonds(), bonds);
    assert_eq!(s.step(0.001, DVec3::ZERO, &[], &[]).unwrap().liquid_mass, 0.0);
}

fn vapor() -> athena_impulse::thermal::phase::Vapor {
    athena_impulse::thermal::phase::Vapor {
        boiling_point: 350.0,
        latent_heat: 500.0,
        gas_capacity: 3.0,
        liquid_density: 0.8,
        gas_density: 0.25,
    }
}

#[test]
fn boiling_condensation_and_volume_are_reversible() {
    let mut s = System::with_vapor(material(), vec![pair(0.0, 0.0)[0]], vapor()).unwrap();
    for (q, t, gas, vol) in [
        (100.0, 300.0, 0.0, 1.25),
        (450.0, 350.0, 0.5, 2.625),
        (280.0, 360.0, 1.0, 4.0),
        (-280.0, 350.0, 0.5, 2.625),
        (-450.0, 300.0, 0.0, 1.25),
        (-100.0, 300.0, 0.0, 1.0),
    ] {
        let r = s.step(0.001, DVec3::ZERO, &[], &[q]).unwrap();
        assert_eq!(r.gas_mass, gas);
        assert_eq!(s.states()[0].temperature, t);
        assert_eq!(r.volume, vol);
        assert!((s.density(0) * r.volume - 1.0).abs() < 1e-12);
        assert!(r.balance.residual.abs() < 1e-10);
    }
}

#[test]
fn compression_work_and_viscous_heat_balance() {
    let mut m = material();
    m.viscosity = 0.5;
    let mut s = System::with_vapor(m, pair(-0.4, 100.0), vapor()).unwrap();
    let r = s.step(0.00001, DVec3::ZERO, &[], &[800.0, 800.0]).unwrap();
    assert!(r.balance.phase_work > 0.0 && r.balance.viscous_heat > 0.0);
    assert!((r.thermal_energy - 1800.0 + r.balance.phase_work - r.balance.viscous_heat).abs() < 1e-9);
    assert!(r.balance.residual.abs() < 1e-5, "{:?}", r.balance);
    assert!(s.particles()[0].velocity.x < 0.4);
}

#[test]
fn energy_defect_decreases_with_timestep() {
    fn drift(dt: f64, n: usize) -> f64 {
        let mut s = System::new(material(), pair(0.1, -10.0)).unwrap();
        let mut error = 0.0;
        for _ in 0..n {
            let r = s.step(dt, DVec3::Z, &[DVec3::Y, DVec3::Y], &[]).unwrap();
            assert!(r.balance.external_work > 0.0);
            error += r.balance.residual;
        }
        error.abs()
    }
    let coarse = drift(0.001, 10);
    let fine = drift(0.00025, 40);
    eprintln!("energy drift {coarse:e} -> {fine:e}");
    assert!(fine < 0.3 * coarse);
}
