#[path = "../benchmarks/beam.rs"]
mod beam;
use glam::DMat3;
use athena_impulse::{
    DVec3,
    fem::{Boundary, Elastic, Element, Error, Model, State},
    math::Tolerance,
};

fn material() -> Elastic {
    Elastic {
        young: 1.0e6,
        poisson: 0.25,
        density: 1000.0,
    }
}

fn cube() -> Vec<DVec3> {
    vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ]
}

fn mesh(tet: bool) -> Model {
    let cells = if tet {
        [[1, 2], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]]
            .map(|[i, j]| Element::Tet4([0, i, j, 6]))
            .to_vec()
    } else {
        vec![Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])]
    };
    Model::new(cube(), cells, material()).unwrap()
}

#[test]
fn constant_strain_patch_and_rigid_modes() {
    for tet in [false, true] {
        let m = mesh(tet);
        assert!((m.volume() - 1.0).abs() < 1e-12);
        assert!((m.masses().iter().sum::<f64>() - 1000.0).abs() < 1e-9);
        let gradient =
            DMat3::from_cols(DVec3::new(0.002, 0.003, 0.0), DVec3::ZERO, DVec3::new(0.0, 0.0, -0.002));
        let strain = (gradient + gradient.transpose()) * 0.5;
        let u: Vec<_> = m.nodes().iter().map(|&p| gradient * p + DVec3::splat(0.1)).collect();
        for response in m.response(&u).unwrap() {
            assert!(response.strain.abs_diff_eq(strain, 1e-12));
            assert!(response.stress.abs_diff_eq(strain * 800000.0, 1e-6));
        }
        let rigid: Vec<_> = m.nodes().iter().map(|&p| DVec3::X + 0.001 * DVec3::Z.cross(p)).collect();
        assert!(m.internal_forces(&rigid).unwrap().iter().all(|v| v.length() < 1e-8));
    }
}

#[test]
fn compression_matches_poisson_expansion_and_reaction() {
    for tet in [false, true] {
        let m = mesh(tet);
        let mut bc = Vec::new();
        for (i, p) in m.nodes().iter().enumerate() {
            for axis in 0..3 {
                if p[axis] == 0.0 {
                    bc.push(Boundary {
                        node: i,
                        axis,
                        value: 0.0,
                    });
                }
            }
            if p.z > 0.0 {
                bc.push(Boundary {
                    node: i,
                    axis: 2,
                    value: -0.001,
                });
            }
        }
        let result = m.solve_static(&[DVec3::ZERO; 8], &bc, Tolerance::default()).unwrap();
        assert!(result.displacement[6].abs_diff_eq(DVec3::new(0.00025, 0.00025, -0.001), 1e-10));
        let reaction: f64 = result.reactions[4..].iter().map(|f| f.z).sum();
        assert!((reaction + 1000.0).abs() < 1e-5);
        for r in m.response(&result.displacement).unwrap() {
            assert!((r.von_mises - 1000.0).abs() < 1e-5);
        }
    }
}

#[test]
fn backward_euler_preserves_free_translation_and_rejects_failed_step() {
    let m = mesh(false);
    let mut state = State::rest(&m);
    state.velocity.fill(DVec3::X);
    let dt = 0.01;
    let f: Vec<_> = m.masses().iter().map(|mass| DVec3::Z * (*mass * 2.0)).collect();
    m.step_implicit(&mut state, &f, &[], dt, Tolerance::default()).unwrap();
    for v in &state.velocity {
        assert!(v.abs_diff_eq(DVec3::new(1.0, 0.0, 0.02), 1e-9));
    }
    let old = state.displacement.clone();
    let tol = Tolerance {
        max_iterations: 0,
        ..Tolerance::default()
    };
    assert!(matches!(m.step_implicit(&mut state, &f, &[], dt, tol), Err(Error::Unconverged { .. })));
    assert_eq!(old, state.displacement);
}

#[test]
fn implicit_high_frequency_mode_is_dissipative() {
    let m = mesh(true);
    let mut state = State::rest(&m);
    state.displacement[6] = DVec3::Z * 0.005;
    let energy = |s: &State| {
        let forces = m.internal_forces(&s.displacement).unwrap();
        let mut sum = 0.0;
        for (i, f) in forces.iter().enumerate() {
            sum += f.dot(s.displacement[i]) + m.masses()[i] * s.velocity[i].length_squared();
        }
        sum * 0.5
    };
    let start = energy(&state);
    for _ in 0..10 {
        m.step_implicit(&mut state, &[DVec3::ZERO; 8], &[], 0.1, Tolerance::default()).unwrap();
    }
    assert!(energy(&state) < start * 1e-4);
}

#[test]
fn invalid_elements_and_missing_support_are_detected() {
    for cell in [Element::Tet4([0, 3, 1, 4]), Element::Hex8([0, 3, 2, 1, 4, 7, 6, 5])] {
        assert!(matches!(Model::new(cube(), vec![cell], material()), Err(Error::InvalidJacobian(0))));
    }
    let m = mesh(false);
    assert!(matches!(
        m.solve_static(&[DVec3::ZERO; 8], &Boundary::fixed(0), Tolerance::default()),
        Err(Error::Underconstrained)
    ));
}

#[test]
fn cantilever_refinement_approaches_euler_bernoulli() {
    let mut previous = 1.0;
    for n in [1, 2, 4] {
        let beam = beam::Beam::new(n);
        let result = beam.solve();
        let tip = beam.tip(&result.displacement);
        let error = (tip / beam.reference - 1.0).abs();
        let support: f64 = result.reactions.iter().map(|f| f.z).sum();
        eprintln!(
            "n={n} tip={tip:.9} relative_error={error:.6} iterations={}",
            result.report.iterations
        );
        assert!((support - 1.0).abs() < 1e-6);
        assert!(error < previous);
        previous = error;
    }
    assert!(previous < 0.05);
}

#[test]
fn finite_rotation_is_stress_free_and_inversion_is_rejected() {
    let rotation = DMat3::from_rotation_x(1.17) * DMat3::from_rotation_z(-0.7);
    for tet in [false, true] {
        let model = mesh(tet);
        let u: Vec<_> = model.nodes().iter().map(|&x| rotation * x - x + DVec3::splat(0.3)).collect();
        let state = model.finite_state(&u).unwrap();
        assert!(state.energy.abs() < 1e-8);
        assert!(state.internal.iter().all(|f| f.length() < 1e-8));
        let inverted: Vec<_> = model.nodes().iter().map(|p| -2.0 * p.z * DVec3::Z).collect();
        assert!(matches!(model.finite_state(&inverted), Err(Error::Inverted(_))));
    }
}

#[test]
fn nonlinear_internal_forces_match_energy_derivative() {
    for tet in [false, true] {
        let model = mesh(tet);
        let mut u: Vec<_> = model
            .nodes()
            .iter()
            .map(|x| DVec3::new(-0.05 * x.x, 0.04 * x.x * x.z, -0.15 * x.z))
            .collect();
        let state = model.finite_state(&u).unwrap();
        for i in 0..u.len() {
            for a in 0..3 {
                let h = 1e-6;
                u[i][a] += h;
                let plus = model.finite_state(&u).unwrap().energy;
                u[i][a] -= 2.0 * h;
                let minus = model.finite_state(&u).unwrap().energy;
                u[i][a] += h;
                assert!(((plus - minus) / (2.0 * h) - state.internal[i][a]).abs() < 0.001);
            }
        }
    }
}

#[test]
fn force_driven_finite_compression_matches_exact_solution() {
    use athena_impulse::fem::Newton;
    for tet in [false, true] {
        let model = mesh(tet);
        let mut bc = Vec::new();
        let mut loads = vec![DVec3::ZERO; 8];
        let stretch = 0.70_f64;
        // For E = 1 MPa and nu = 1/4 both Lame constants equal 400 kPa.
        let nominal = 400000.0 * (stretch - 1.0 / stretch + stretch.ln() / stretch);
        for (i, load) in loads.iter_mut().enumerate() {
            for axis in 0..3 {
                if i < 4 || axis < 2 {
                    bc.push(Boundary {
                        node: i,
                        axis,
                        value: 0.0,
                    });
                }
            }
            if i >= 4 {
                let area = if !tet {
                    0.25
                } else if i == 4 || i == 6 {
                    1.0 / 3.0
                } else {
                    1.0 / 6.0
                };
                load.z = nominal * area;
            }
        }
        let rest = vec![DVec3::ZERO; 8];
        let result = model.solve_nonlinear(&loads, &bc, &rest, Newton::default()).unwrap();
        for u in &result.displacement[4..] {
            assert!((u.z - (stretch - 1.0)).abs() < 1e-7);
        }
        assert!((result.reactions.iter().sum::<DVec3>().z + nominal).abs() < 0.1);
        assert!(result.residuals.windows(2).all(|pair| pair[1] < pair[0]));
        let mut settings = Newton::default();
        settings.equilibrium.max_iterations = 1;
        assert!(matches!(
            model.solve_nonlinear(&loads, &bc, &rest, settings),
            Err(Error::NonlinearLimit { .. })
        ));
        assert!(matches!(
            model.solve_nonlinear(&loads, &[], &rest, settings),
            Err(Error::Underconstrained)
        ));
    }
}

#[test]
fn newton_backtracks_when_a_full_step_inverts_the_hex() {
    use athena_impulse::fem::Newton;
    let model = mesh(false);
    let mut loads = vec![DVec3::ZERO; 8];
    let mut bc = Vec::new();
    for (i, f) in loads.iter_mut().enumerate() {
        if i < 4 {
            bc.extend(Boundary::fixed(i));
        } else {
            for axis in 0..2 {
                bc.push(Boundary {
                    node: i,
                    axis,
                    value: 0.0,
                });
            }
            f.z = -400000.0;
        }
    }
    let rest = vec![DVec3::ZERO; 8];
    let no_search = Newton {
        backtracks: 0,
        ..Newton::default()
    };
    assert!(matches!(model.solve_nonlinear(&loads, &bc, &rest, no_search), Err(Error::LineSearch)));
    let result = model.solve_nonlinear(&loads, &bc, &rest, Newton::default()).unwrap();
    assert!(result.backtracks > 0 && result.state.min_j > 0.0);
}
