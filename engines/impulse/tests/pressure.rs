use glam::IVec3;
use athena_impulse::{
    DVec3,
    fluid::{MacGrid, PressureSolver, Surface, Tank},
    math::Tolerance,
};
use std::time::Instant;

fn compare(size: IVec3, depth: i32) {
    let mut base = MacGrid::new(Tank::new(DVec3::ZERO, size.as_dvec3() * 0.1), 0.1);
    let mut cells = Vec::new();
    for z in 0..size.z {
        for y in 0..size.y {
            for x in 0..size.x {
                let p = IVec3::new(x, y, z);
                if z < depth || x < size.x / 3 {
                    base.set_liquid(p, true);
                    cells.push(p);
                }
                base.set_face(p, 2, -0.0981);
            }
        }
    }
    let mut candidate = base.clone();
    base.solver = PressureSolver::Jacobi;
    candidate.solver = PressureSolver::Multigrid;
    let start = Instant::now();
    let a = base.project(0.01, 1000.0, Tolerance::default()).unwrap();
    let baseline = start.elapsed();
    let start = Instant::now();
    let b = candidate.project(0.01, 1000.0, Tolerance::default()).unwrap();
    let elapsed = start.elapsed();
    println!(
        "{size:?} depth={depth} Jacobi {} {baseline:?} MG {} {elapsed:?} residuals {:e} {:e} divergence {:e} {:e}",
        a.iterations, b.iterations, a.residual, b.residual, a.divergence_after, b.divergence_after
    );
    assert!(b.multigrid && !b.reused && b.iterations < a.iterations);
    assert!(b.divergence_after < 1e-6);
    for p in cells {
        assert!((candidate.pressure(p) - base.pressure(p)).abs() < 0.01);
    }
    let next = candidate.project(0.01, 1000.0, Tolerance::default()).unwrap();
    assert!(next.reused);
    candidate.set_liquid(IVec3::ZERO, false);
    let changed = candidate.project(0.01, 1000.0, Tolerance::default()).unwrap();
    assert!(!changed.reused);
}

#[test]
fn galerkin_projection_matches_reference_and_invalidates_on_mask_changes() {
    compare(IVec3::new(18, 12, 30), 30);
    compare(IVec3::new(19, 13, 31), 13);
    compare(IVec3::new(32, 24, 40), 40);
}

#[test]
fn matched_surface_preserves_total_marker_volume_at_two_resolutions() {
    let tank = Tank::new(DVec3::ZERO, DVec3::ONE);
    let markers = Tank::new(DVec3::ZERO, DVec3::splat(0.6)).block(0.1);
    for cell in [0.1, 0.05] {
        let mesh = Surface::reconstruct_volume(&markers, tank, 0.1, cell, 0.216);
        assert!((mesh.volume() / 0.216 - 1.0).abs() < 0.001);
    }
}

#[test]
fn both_preconditioners_resolve_the_apic_wave() {
    use athena_impulse::fluid::{Flip, Transfer};
    for solver in [PressureSolver::Jacobi, PressureSolver::Multigrid] {
        let tank = Tank::new(DVec3::ZERO, DVec3::new(2.0, 0.4, 1.4));
        let mut liquid = Flip::new(tank, 0.1, 1000.0, Transfer::Apic);
        liquid.grid.solver = solver;
        liquid.particles = Tank::new(tank.min, DVec3::new(0.6, 0.4, 0.9)).block(0.05);
        liquid.particles.extend(Tank::new(DVec3::X * 0.6, DVec3::new(2.0, 0.4, 0.2)).block(0.05));
        for p in &mut liquid.particles {
            p.velocity.x = 2.5 * (p.position.z - 0.2).max(0.0);
        }
        let start = Instant::now();
        let mut peak = 0.0_f64;
        let mut iterations = 0;
        for _ in 0..240 {
            let r = liquid.step(1.0 / 240.0).unwrap();
            peak = peak.max(r.projection.divergence_after);
            iterations += r.projection.iterations;
        }
        eprintln!(
            "{solver:?} wave peak divergence {peak:e}, {iterations} iterations, {:?}",
            start.elapsed()
        );
        assert!(peak < 1e-6);
    }
}
