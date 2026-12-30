#[path = "../benchmarks/water_sheet.rs"]
mod water_sheet;
use athena_impulse::{
    DVec3, RigidBody, Settings, Shape, World,
    core::scheduler::{Rejection, Sheet},
    fluid::{Pressure, Sph, Tank},
};

fn projectile(dt: f64, second_wall: bool) -> World {
    let mut world = World::new(Settings {
        floor: None,
        dt,
        max_ccd_steps: 1,
        ..Settings::default()
    });
    world.gravity = DVec3::ZERO;
    let wall = Shape::Box(DVec3::new(0.01, 2.0, 2.0));
    world.add(RigidBody::fixed(wall.clone(), DVec3::ZERO).with_surface(1.0, 0.0));
    let mut ball = RigidBody::new(-DVec3::X, 0.05, 1.0).with_surface(1.0, 0.0);
    ball.velocity = DVec3::X * (2.5 / dt);
    ball.ccd = true;
    world.add(ball);
    let mut witness = RigidBody::new(10.0 * DVec3::Y, 0.05, 1.0);
    witness.velocity = DVec3::X;
    world.add(witness);
    if second_wall {
        world.add(RigidBody::fixed(wall, -1.2 * DVec3::X));
    }
    world
}

#[test]
fn one_hit_with_one_split_completes_the_free_remainder() {
    let mut world = projectile(athena_impulse::DT, false);
    assert_eq!(world.step().len(), 1);
    assert_eq!(world.tick(), 1);
    assert_eq!(world.statistics().accepted_dt, athena_impulse::DT);
    assert!((world.bodies()[2].center.x - athena_impulse::DT).abs() < 1e-14);
}

#[test]
fn second_hit_rejects_the_whole_tick_then_finer_steps_replay() {
    let mut world = projectile(0.001, true);
    let initial = world.bodies().to_vec();
    assert!(world.step().is_empty());
    assert!(world.statistics().ccd_limit_reached);
    assert_eq!(world.bodies(), initial);
    assert_eq!(world.tick(), 0);
    let (mut fluid, mut interface, mut step) = water_sheet::setup(1);
    step.gravity = DVec3::ZERO;
    let mut cloth = water_sheet::sheet();
    let points = cloth.body.points.clone();
    let markers = fluid.particles.clone();
    let failure = world
        .step_coupled(
            &mut fluid,
            &[2],
            Some(Sheet {
                cloth: &mut cloth,
                interface: &mut interface,
                step,
                obstacles: &[],
            }),
            0,
        )
        .unwrap_err();
    assert_eq!(failure.last_rejection, Some(Rejection::CollisionBudget));
    assert_eq!(failure.rigid.accepted_dt, 0.0);
    assert_eq!(world.bodies(), initial);
    assert_eq!(cloth.body.points, points);
    assert_eq!(fluid.particles, markers);
    let result = world
        .step_coupled(
            &mut fluid,
            &[2],
            Some(Sheet {
                cloth: &mut cloth,
                interface: &mut interface,
                step,
                obstacles: &[],
            }),
            3,
        )
        .unwrap();
    assert_eq!(result.rigid.substeps, 2);
    assert_eq!(result.projections.len(), 2);
    assert_eq!(result.rigid.accepted_dt, step.dt);
    assert_eq!(world.tick(), 1);
    assert_eq!(world.impacts().len(), 2);
    assert!((world.bodies()[2].center.x - step.dt).abs() < 1e-14);
}

#[test]
fn unresolved_density_is_reported_without_committing_particles() {
    let mut world = World::default();
    let tank = Tank::new(DVec3::ZERO, DVec3::ONE);
    let mut fluid = Sph::new(
        tank,
        0.1,
        1000.0,
        Pressure::Dfsph {
            iterations: 1,
            tolerance: 1e-12,
        },
    );
    fluid.particles = tank.block(0.1);
    for marker in &mut fluid.particles {
        marker.position *= 0.95;
    }
    let markers = fluid.particles.clone();
    let err = world.step_coupled(&mut fluid, &[], None, 0).unwrap_err();
    assert_eq!(err.last_rejection, Some(Rejection::FluidProjection));
    assert!(!err.projections[0].density_converged);
    assert_eq!(fluid.particles, markers);
    assert_eq!(world.tick(), 0);
}

#[test]
fn sphere_water_and_cloth_share_a_reproducible_clock() {
    let run = || {
        let (mut fluid, mut interface, step) = water_sheet::setup(1);
        let mut world = World::new(Settings {
            dt: step.dt,
            ..Settings::default()
        });
        let mut cloth = water_sheet::sheet();
        let mut ball = RigidBody::new(DVec3::new(0.6, 0.6, 0.89), 0.065, 0.35);
        ball.velocity.z = -2.5;
        let id = world.add(ball);
        let mut contacts = 0;
        let mut impulse = 0.0;
        for tick in 1..=145 {
            let sheet = Sheet {
                cloth: &mut cloth,
                interface: &mut interface,
                step,
                obstacles: &[],
            };
            let report = world.step_coupled(&mut fluid, &[id], Some(sheet), 4).unwrap();
            assert_eq!(world.tick(), tick);
            assert_eq!(world.seconds(), tick as f64 * step.dt);
            assert_eq!(report.rigid.accepted_dt, step.dt);
            let exchange = report.exchange;
            assert!(
                (exchange.fluid_impulse + exchange.solid_impulse + exchange.support_impulse).length()
                    < 1e-10
            );
            contacts += exchange.contacts;
            impulse += exchange.fluid_impulse.z;
        }
        let final_velocity = world.bodies()[id].velocity.z;
        let free_fall = -2.5 + step.gravity.z * 145.0 * step.dt;
        eprintln!(
            "sphere vz={final_velocity} free fall={free_fall} contacts={contacts} impulse={impulse}"
        );
        assert!(final_velocity > free_fall + 0.01 && contacts > 0 && impulse > 0.0);
        (world.bodies()[id].clone(), fluid.particles, cloth.body.points)
    };
    assert_eq!(run(), run());
}
