use athena_impulse::linear::*;
use std::f64::consts::PI;

#[test]
fn sparse_duplicates_warm_start_and_jacobi() {
    let a = Csr::from_triplets(
        3,
        vec![(0, 0, 0.5), (2, 2, 1e6), (1, 1, 100.0), (0, 0, 0.5), (1, 0, -2.0), (1, 0, 2.0)],
    )
    .unwrap();
    assert_eq!(a.arrays().0, [0, 1, 2, 3]);
    let mut x = [0.1, 0.2, 0.3];
    let b = [1.0, 200.0, 3e6];
    let mut jacobi = a.jacobi().unwrap();
    let r = pcg(&a, &mut jacobi, &b, &mut x, Tolerance::default()).unwrap();
    assert_eq!(r.iterations, 1);
    assert!(r.converged && r.residual < 1e-8);
    assert_eq!(cg(&a, &b, &mut x, Tolerance::default()).unwrap().iterations, 0);
    for (value, expected) in x.iter().zip([1.0, 2.0, 3.0]) {
        assert!((value - expected).abs() < 1e-10);
    }
}

#[test]
fn solver_reports_limits_indefinite_operators_and_invalid_inputs() {
    let a = Csr::from_triplets(2, vec![(0, 0, -1.0), (1, 1, 2.0)]).unwrap();
    assert!(a.jacobi().is_err());
    assert!(Csr::from_triplets(1, vec![(0, 1, 1.0)]).is_err());
    assert!(Multigrid::new(Poisson3::new(8).unwrap()).is_err());
    let mut x = [0.0; 2];
    assert_eq!(
        cg(&a, &[1.0, 0.0], &mut x, Tolerance::default()).unwrap_err(),
        SolveError::NonPositiveCurvature
    );
    assert_eq!(
        cg(&a, &[f64::NAN, 0.0], &mut x, Tolerance::default()).unwrap_err(),
        SolveError::NonFinite
    );
    assert_eq!(cg(&a, &[0.0], &mut x, Tolerance::default()).unwrap_err(), SolveError::Dimension);
    let a = Poisson3::new(3).unwrap();
    let report = cg(
        &a,
        &[1.0; 27],
        &mut [0.0; 27],
        Tolerance {
            max_iterations: 1,
            ..Tolerance::default()
        },
    )
    .unwrap();
    assert!(!report.converged && report.residual > 0.0);
    assert!(cg(&a, &[0.0; 27], &mut [0.0; 27], Tolerance::default()).unwrap().converged);
}

#[test]
fn manufactured_sine_solution_converges_at_second_order() {
    let mut last = None;
    for n in [7, 15, 31] {
        let a = Poisson3::new(n).unwrap();
        let wave = |i: usize| (PI * (i + 1) as f64 / (n + 1) as f64).sin();
        let mut exact = Vec::new();
        for i in 0..a.dimension() {
            exact.push(wave(i % n) * wave(i / n % n) * wave(i / n / n));
        }
        let b: Vec<_> = exact.iter().map(|v| 3.0 * PI * PI * v).collect();
        let mut x = vec![0.0; a.dimension()];
        let report = pcg(&a, &mut Multigrid::new(a).unwrap(), &b, &mut x, Tolerance::default()).unwrap();
        assert!(report.converged);
        let error = x.iter().zip(exact).map(|(v, e)| (v - e).abs()).fold(0.0, f64::max);
        eprintln!("n={n} max_error={error:.7}");
        if let Some(old) = last {
            assert!((3.9..4.2).contains(&(old / error)));
        }
        last = Some(error);
    }
}

#[test]
fn v_cycle_is_symmetric_and_reduces_residual() {
    let a = Poisson3::new(15).unwrap();
    let n = a.dimension();
    let u: Vec<_> = (0..n).map(|i| (i as f64).sin()).collect();
    let v: Vec<_> = (0..n).map(|i| (i % 19) as f64).collect();
    let mut mg = Multigrid::new(a).unwrap();
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    mg.apply_inverse(&u, &mut x);
    mg.apply_inverse(&v, &mut y);
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    assert!((dot(&u, &y) - dot(&v, &x)).abs() < 1e-10);
    assert!(dot(&u, &x) > 0.0);
    for _ in 0..8 {
        mg.cycle(&v, &mut y);
    }
    a.apply(&y, &mut x);
    let err: f64 = x.iter().zip(&v).map(|(a, b)| (a - b).powi(2)).sum();
    assert!(err < dot(&v, &v) * 1e-8);
}
