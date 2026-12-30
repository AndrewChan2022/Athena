use glam::IVec3;
use athena_impulse::{
    coupling::heat::{Contact, exchange},
    gas::{Cell, Error, Gas, Medium, Reaction},
    thermal::Body,
};

fn still() -> Medium {
    Medium {
        buoyancy: 0.0,
        smoke_weight: 0.0,
        thermal_diffusivity: 0.0,
        mixing: 0.0,
        ..Medium::default()
    }
}

fn reaction() -> Reaction {
    Reaction {
        ignition: 500.0,
        rate: 10.0,
        oxidizer_ratio: 2.0,
        smoke_yield: 0.1,
        heat_release: 2e6,
    }
}

#[test]
fn finite_rate_ignition_and_oxidizer_exhaustion() {
    let mut cell = Cell::air(400.0, 0.03);
    cell.fuel = 0.05;
    let mut gas = Gas::new(IVec3::ONE, 1.0, still(), cell).unwrap();
    gas.step(0.01, Some(reaction())).unwrap();
    assert_eq!(gas.cell(IVec3::ZERO), Some(cell));
    cell.temperature = 500.0;
    gas.set_cell(IVec3::ZERO, cell).unwrap();
    let start = gas.totals();
    let report = gas.step(0.01, Some(reaction())).unwrap();
    let exact = 0.05 * (1.0 - (-0.1_f64).exp());
    assert!((report.fuel_burned - exact).abs() < 1e-14);
    gas.step(2.0, Some(reaction())).unwrap();
    let end = gas.totals();
    assert_eq!(end.oxidizer, 0.0);
    assert!((end.fuel - 0.035).abs() < 1e-14);
    assert!((end.smoke - 0.0015).abs() < 1e-14);
    assert!((end.fuel + end.products + end.smoke - 0.08).abs() < 1e-14);
    assert!((end.heat - start.heat - 30000.0).abs() < 1e-9);
}

#[test]
fn insulated_heat_mode_converges_under_grid_refinement() {
    let mut previous = 1.0;
    for n in [8, 16, 32] {
        let h = 1.0 / n as f64;
        let alpha = 0.1;
        let medium = Medium {
            thermal_diffusivity: alpha,
            ..still()
        };
        let mut gas = Gas::new(IVec3::new(n, 1, 1), h, medium, Cell::air(300.0, 0.2)).unwrap();
        let mode = |i: i32| ((i as f64 + 0.5) * h * std::f64::consts::PI).cos();
        for i in 0..n {
            gas.set_cell(IVec3::X * i, Cell::air(300.0 + 10.0 * mode(i), 0.2)).unwrap();
        }
        let initial = gas.totals().heat;
        let steps = n * n / 4;
        for _ in 0..steps {
            gas.step(0.25 / steps as f64, None).unwrap();
        }
        let target = (-alpha * std::f64::consts::PI.powi(2) * 0.25).exp();
        let mut err = 0.0_f64;
        for i in 0..n {
            let exact = 300.0 + 10.0 * target * mode(i);
            err = err.max((gas.cell(IVec3::X * i).unwrap().temperature - exact).abs());
        }
        eprintln!("heat n={n} max_error={err:.9} K");
        assert!(err < previous * 0.3);
        assert!((initial - gas.totals().heat).abs() < 1e-9);
        previous = err;
    }
}

#[test]
fn hot_smoke_rises_and_projection_preserves_integrals() {
    let medium = Medium::default();
    let mut gas = Gas::new(IVec3::new(6, 5, 9), 0.05, medium, Cell::air(medium.ambient, 0.25)).unwrap();
    let p = IVec3::new(2, 2, 2);
    let mut hot = Cell::air(700.0, 0.25);
    hot.smoke = 0.1;
    gas.set_cell(p, hot).unwrap();
    let initial = gas.totals();
    for _ in 0..20 {
        let r = gas.step(0.01, None).unwrap();
        assert!(r.projection.divergence_after < 1e-6);
    }
    let end = gas.totals();
    assert!((end.heat / initial.heat - 1.0).abs() < 1e-10);
    assert!((end.smoke / initial.smoke - 1.0).abs() < 1e-10);
    assert!(gas.flow().face(p + IVec3::Z, 2) > 0.0);
    assert!(gas.cell(p + IVec3::Z).unwrap().smoke > gas.cell(p - IVec3::Z).unwrap().smoke);
}

#[test]
fn diffusion_subcycles_and_preserves_positivity() {
    let medium = Medium {
        mixing: 0.03,
        ..still()
    };
    let mut gas = Gas::new(IVec3::splat(3), 0.1, medium, Cell::air(300.0, 0.0)).unwrap();
    gas.set_cell(IVec3::ONE, Cell::air(300.0, 1.0)).unwrap();
    let r = gas.step(0.5, None).unwrap();
    assert!(r.transport_steps > 1);
    assert!((gas.totals().oxidizer - 0.001).abs() < 1e-12);
    assert!((0.0..1.0).contains(&gas.cell(IVec3::ONE).unwrap().oxidizer));
}

#[test]
fn failed_projection_and_invalid_input_preserve_previous_state() {
    let mut gas = Gas::new(IVec3::splat(4), 0.1, Medium::default(), Cell::air(293.15, 0.25)).unwrap();
    let mut hot = Cell::air(550.0, 0.25);
    hot.fuel = 0.01;
    gas.set_cell(IVec3::ONE, hot).unwrap();
    gas.tolerance.max_iterations = 0;
    assert!(matches!(gas.step(0.01, Some(reaction())), Err(Error::Pressure(_))));
    assert_eq!(gas.cell(IVec3::ONE), Some(hot));
    assert_eq!(gas.flow().face(IVec3::ONE, 2), 0.0);
    assert!(gas.set_velocity(IVec3::ONE, 0, f64::NAN).is_err());
    assert!(gas.set_cell(-IVec3::X, hot).is_err());
    gas.set_velocity(IVec3::ONE, 0, 30.0).unwrap();
    assert!(matches!(gas.step(0.01, None), Err(Error::TimeStep)));
}

#[test]
fn exact_thermal_pair_and_distributed_exchange_conserve_energy() {
    let mut a = Body::new(600.0, 2.0).unwrap();
    let mut b = Body::new(300.0, 4.0).unwrap();
    let q = a.exchange(&mut b, 3.0, 0.2).unwrap();
    assert!((q - 400.0 * (1.0 - (-0.45_f64).exp())).abs() < 1e-10);
    assert!((2.0 * a.temperature() + 4.0 * b.temperature() - 2400.0).abs() < 1e-10);
    let mut gas = Gas::new(IVec3::splat(3), 0.05, still(), Cell::air(300.0, 0.0)).unwrap();
    let start = gas.totals().heat;
    let old = a;
    let contacts = [IVec3::ONE, IVec3::Z].map(|cell| Contact {
        cell,
        conductance: 4.0,
    });
    assert!(exchange(&mut a, &mut gas, &[contacts[0], contacts[0]], 0.02).is_err());
    assert_eq!(a, old);
    let heat = exchange(&mut a, &mut gas, &contacts, 0.02).unwrap();
    assert!((gas.totals().heat - start - heat).abs() < 1e-10);
    assert!((a.capacity() * (old.temperature() - a.temperature()) - heat).abs() < 1e-10);
}
