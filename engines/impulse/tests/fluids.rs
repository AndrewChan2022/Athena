use glam::{DMat3, IVec3};
use athena_impulse::{DVec3, RigidBody, Settings, World, fluid::*, linear::Tolerance};
use std::collections::HashMap;

fn cube(size: f64) -> Tank {
    Tank::new(DVec3::ZERO, DVec3::splat(size))
}

#[test]
fn wall_quadrature_completes_a_rest_lattice() {
    let tank = cube(0.6);
    let mut fluid = Sph::new(tank, 0.1, 1000.0, Pressure::default());
    fluid.particles = tank.block(0.1);
    for &ratio in fluid.density_ratios() {
        assert!((ratio - 1.0).abs() < 1e-12);
    }
    let report = fluid.step(0.002, DVec3::ZERO);
    assert!(report.max_speed < 1e-10);
    assert!(report.pairs > 0 && report.pairs < fluid.particles.len() * 40);
}

#[test]
fn dfsph_reduces_compression_and_preserves_momentum() {
    let mut s = Sph::new(
        cube(1.4),
        0.1,
        1000.0,
        Pressure::Dfsph {
            iterations: 60,
            tolerance: 1e-5,
        },
    );
    s.particles = Tank::new(DVec3::splat(0.3), DVec3::splat(1.1)).block(0.1);
    for p in &mut s.particles {
        p.velocity = (DVec3::splat(0.7) - p.position) * 2.0;
    }
    let r = s.step(0.003, DVec3::ZERO);
    eprintln!("{r:?}");
    assert!(r.predicted_compression > 0.01 && r.corrected_compression < 0.0001);
    assert!(r.compression_rate_before > 0.0 && r.compression_rate_after < r.compression_rate_before);
    let momentum: DVec3 = s.particles.iter().map(|p| p.velocity).sum();
    assert!(momentum.length() < 1e-10);
}

#[test]
fn tait_pressure_repels_compressed_fluid() {
    let mut s = Sph::new(
        cube(1.2),
        0.1,
        1000.0,
        Pressure::WeaklyCompressible {
            sound_speed: 10.0,
        },
    );
    s.particles = Tank::new(DVec3::splat(0.3), DVec3::splat(0.9)).block(0.1);
    for p in &mut s.particles {
        p.position = DVec3::splat(0.6).lerp(p.position, 0.97);
    }
    let dt = s.timestep() * 0.25;
    let report = s.step(dt, DVec3::ZERO);
    assert!(report.max_speed > 0.0 && report.max_speed.is_finite());
    let momentum: DVec3 = s.particles.iter().map(|p| p.velocity).sum();
    assert!(momentum.length() < 1e-10);
}

#[test]
fn coupling_returns_equal_opposite_impulses() {
    let mut w = World::new(Settings {
        dt: 0.001,
        floor: None,
        ..Settings::default()
    });
    w.gravity = DVec3::ZERO;
    let center = DVec3::splat(0.5);
    let id = w.add(RigidBody::new(center, 0.1, 2.0));
    let mut s = Sph::new(cube(1.0), 0.05, 1000.0, Pressure::default());
    s.particles.push(Marker::new(center - DVec3::X * 0.125, DVec3::X));
    let initial = s.particle_mass() * DVec3::X;
    s.step_with_balls(&mut w, &[id]);
    w.step();
    let ball = &w.bodies()[id];
    assert!(ball.velocity.x > 0.0);
    let total = 2.0 * ball.velocity + s.particle_mass() * s.particles[0].velocity;
    assert!((total - initial).length() < 1e-12);
    assert!(ball.center.distance(s.particles[0].position) >= 0.125);
}

#[test]
fn hydrostatic_column_and_sealed_tank_project_to_rest() {
    for height in [4, 6] {
        let mut grid = MacGrid::new(cube(0.6), 0.1);
        for z in 0..height {
            for y in 0..6 {
                for x in 0..6 {
                    let p = IVec3::new(x, y, z);
                    grid.set_liquid(p, true);
                    grid.set_face(p + IVec3::Z, 2, -9.81 * 0.01);
                }
            }
        }
        let r = grid.project(0.01, 1000.0, Tolerance::default()).unwrap();
        eprintln!("height={height} {r:?}");
        assert!(r.divergence_before > 0.9 && r.divergence_after < 1e-6);
        let bottom = grid.pressure(IVec3::ZERO);
        let top = grid.pressure(IVec3::Z * (height - 1));
        assert!((bottom - top - 981.0 * f64::from(height - 1)).abs() < 1e-4);
        assert!(grid.face(IVec3::Z * 3, 2).abs() < 1e-7);
    }
}

#[test]
fn projection_failure_does_not_advect_particles() {
    let mut flip = Flip::new(cube(1.0), 0.1, 1000.0, Transfer::Pic);
    flip.particles = cube(0.4).block(0.05);
    let before = flip.particles.clone();
    flip.tolerance.max_iterations = 0;
    assert!(matches!(flip.step(0.01), Err(PressureError::Unconverged { .. })));
    assert_eq!(flip.particles, before);
}

#[test]
fn apic_preserves_interior_affine_rotation() {
    let mut flip = Flip::new(cube(1.0), 0.1, 1000.0, Transfer::Apic);
    flip.gravity = DVec3::ZERO;
    let gradient = DMat3::from_cols(DVec3::Y, -DVec3::X, DVec3::ZERO);
    let mut p = Marker::new(DVec3::new(0.445, 0.535, 0.482), DVec3::X);
    p.affine = gradient;
    flip.particles.push(p);
    let r = flip.step(0.001).unwrap();
    let q = flip.particles[0];
    assert!(r.projection.divergence_after < 1e-10);
    assert!(q.affine.abs_diff_eq(gradient, 1e-10));
    assert!(q.velocity.distance(p.velocity) < 1e-10);
}

#[test]
fn flip_keeps_subcell_velocity_that_pic_averages() {
    for (mode, factor) in
        [(Transfer::Pic, 0.0), (Transfer::Flip(0.95), 0.95), (Transfer::Flip(1.0), 1.0)]
    {
        let mut flip = Flip::new(cube(1.0), 0.1, 1000.0, mode);
        flip.gravity = DVec3::ZERO;
        for v in [DVec3::X, -DVec3::X] {
            flip.particles.push(Marker::new(DVec3::splat(0.55), v));
        }
        flip.step(0.01).unwrap();
        assert!((flip.particles[0].velocity.x - factor).abs() < 1e-12);
    }
}

#[test]
fn reconstructed_surface_is_closed_and_consistently_oriented() {
    let tank = cube(0.6);
    let mesh = Surface::reconstruct(&tank.block(0.1), tank, 0.1, 0.05);
    let mut edges = HashMap::new();
    let mut volume = 0.0;
    for &[a, b, c] in &mesh.triangles {
        let [p, q, r] = [a, b, c].map(|i| mesh.vertices[i as usize]);
        assert!((q - p).cross(r - p).length() > 1e-12);
        volume += p.dot(q.cross(r)) / 6.0;
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let edge = edges.entry((i.min(j), i.max(j))).or_insert((0, 0));
            edge.0 += 1;
            edge.1 += if i > j {
                1
            } else {
                -1
            };
        }
    }
    eprintln!("volume {volume} faces {}", mesh.triangles.len());
    assert!(edges.values().all(|e| *e == (2, 0)));
    assert!((volume - 0.216).abs() < 0.04);
}
