use glam::{DMat3, DVec3};
use athena_impulse::mpm::{Error, Floor, Law, Material, Point, Solver};

fn material(law: Law) -> Material {
    Material {
        density: 1000.0,
        young: 24000.0,
        poisson: 0.2,
        law,
    }
}

const SNOW: Law = Law::Snow {
    compression: 0.025,
    tension: 0.008,
    hardening: 6.0,
};
const SAND: Law = Law::Sand {
    friction_angle: 0.55,
};
const CLAY: Law = Law::Clay {
    yield_stress: 600.0,
};

fn close(a: DMat3, b: DMat3) {
    assert!(a.abs_diff_eq(b, 1e-8), "{a:?} vs {b:?}");
}

#[test]
fn rigid_rotation_and_frame_indifference() {
    let r = DMat3::from_rotation_x(1.2) * DMat3::from_rotation_z(0.87);
    let f = DMat3::from_cols(DVec3::X, DVec3::new(0.18, 0.84, 0.0), DVec3::new(0.0, 0.16, 1.03));
    for law in [SNOW, SAND, CLAY, Law::Rubber] {
        let m = material(law);
        close(m.update(r, 1.0).unwrap().stress, DMat3::ZERO);
        let a = m.update(f, 1.0).unwrap();
        let b = m.update(r * f, 1.0).unwrap();
        close(b.stress, r * a.stress * r.transpose());
        close(b.elastic, r * a.elastic);
        assert!((b.elastic.determinant() * b.plastic_j - f.determinant()).abs() < 1e-10);
    }
}

#[test]
fn rubber_simple_shear_matches_neo_hookean_stress() {
    let mut f = DMat3::IDENTITY;
    f.y_axis.x = 0.25;
    let s = material(Law::Rubber).update(f, 1.0).unwrap();
    assert!(!s.yielded);
    assert!((s.stress.x_axis.x - 625.0).abs() < 1e-9);
    assert!((s.stress.x_axis.y - 2500.0).abs() < 1e-9);
}

#[test]
fn snow_compacts_and_hardens() {
    let m = material(SNOW);
    let compressed = m.update(DMat3::IDENTITY * 0.8, 1.0).unwrap();
    assert!(compressed.yielded);
    close(compressed.elastic, DMat3::IDENTITY * 0.975);
    assert!(compressed.plastic_j < 0.6);
    let fresh = m.update(compressed.elastic, 1.0).unwrap();
    assert!(compressed.wave_speed > fresh.wave_speed);
    assert!(compressed.stress.x_axis.x < fresh.stress.x_axis.x);
    let pulled = m.update(DMat3::IDENTITY * 1.2, 1.0).unwrap();
    close(pulled.elastic, DMat3::IDENTITY * 1.008);
}

#[test]
fn yield_surfaces_bound_shear_and_release_sand_in_tension() {
    let f = DMat3::from_diagonal(DVec3::new(2.0, 0.5, 1.0));
    let clay = material(CLAY).update(f, 1.0).unwrap();
    assert!(clay.yielded);
    assert!((clay.plastic_j - 1.0).abs() < 1e-10);
    assert!((3.0_f64.sqrt() * clay.stress.x_axis.x - 600.0).abs() < 1e-8);
    let sand = material(SAND);
    close(sand.update(f * 1.1, 1.0).unwrap().stress, DMat3::ZERO);
    let confined = sand.update(f * 0.96, 1.0).unwrap();
    let t = confined.stress;
    let diag = DVec3::new(t.x_axis.x, t.y_axis.y, t.z_axis.z);
    let trace = diag.element_sum();
    let sin = 0.55_f64.sin();
    let alpha = (2.0_f64 / 3.0).sqrt() * 2.0 * sin / (3.0 - sin);
    assert!(confined.yielded && trace < 0.0);
    assert!(((diag - DVec3::splat(trace / 3.0)).length() + alpha * trace).abs() < 1e-8);
}

fn sample(x: DVec3, v: DVec3) -> Point {
    Point::new(x, v, 0.000125, material(Law::Rubber)).unwrap()
}

#[test]
fn quadratic_basis_reproduces_affine_motion_across_negative_grid_cells() {
    let mut solver = Solver::new(0.1).unwrap();
    let c = DMat3::from_cols(DVec3::Y, -DVec3::X, DVec3::ZERO);
    let mut pts: Vec<_> = [-0.15, -0.11, -0.05, 0.012, 0.05]
        .into_iter()
        .map(|x| {
            let pos = DVec3::new(x, x * 0.8, 0.027);
            let mut p = sample(pos, DVec3::ONE + c * pos);
            p.affine = c;
            p
        })
        .collect();
    let old = pts.clone();
    let report = solver.step(&mut pts, 0.001, DVec3::ZERO, None).unwrap();
    assert!((report.grid_mass - 0.625).abs() < 1e-12);
    for (p, q) in pts.iter().zip(old) {
        assert!(p.velocity.distance(q.velocity) < 1e-12);
        close(p.affine, c);
    }
}

#[test]
fn internal_forces_preserve_linear_and_affine_angular_momentum() {
    let mut pts = vec![sample(DVec3::X * 0.031, DVec3::Y), sample(DVec3::Y * 0.034, DVec3::X * 0.5)];
    let mut solver = Solver::new(0.1).unwrap();
    let conserved = |ps: &[Point]| {
        let mut linear = DVec3::ZERO;
        let mut angular = DVec3::ZERO;
        for p in ps {
            linear += p.mass() * p.velocity;
            angular += p.mass() * p.position.cross(p.velocity);
            for axis in DVec3::AXES {
                angular += p.mass() * 0.0025 * axis.cross(p.affine * axis);
            }
        }
        (linear, angular)
    };
    let (v, l) = conserved(&pts);
    for _ in 0..60 {
        solver.step(&mut pts, 0.0005, DVec3::ZERO, None).unwrap();
    }
    let (w, k) = conserved(&pts);
    assert!(v.distance(w) < 1e-11 && l.distance(k) < 1e-11);
}

#[test]
fn floor_and_rejected_steps() {
    let mut solver = Solver::new(0.1).unwrap();
    let mut pts = [sample(DVec3::Z * 0.04, -DVec3::Z)];
    let floor = Some(Floor {
        height: 0.0,
        friction: 0.4,
    });
    assert!(matches!(solver.step(&mut pts, 0.5, DVec3::ZERO, floor), Err(Error::TimeStep)));
    assert_eq!(pts[0].position.z, 0.04);
    for _ in 0..100 {
        solver.step(&mut pts, 0.001, -9.81 * DVec3::Z, floor).unwrap();
        assert!(pts[0].position.z >= 0.0);
    }
    assert!(material(CLAY).update(-DMat3::IDENTITY, 1.0).is_err());
    assert!(
        material(Law::Clay {
            yield_stress: -1.0
        })
        .validate()
        .is_err()
    );
}
