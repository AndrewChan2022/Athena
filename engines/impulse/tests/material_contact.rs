use athena_impulse::{
    DQuat, DVec3, RigidBody, Settings, Shape, World,
    coupling::materials::{Contact, Error, Fabric, Granular, Solver},
    mpm, xpbd,
};

fn world() -> World {
    let mut world = World::new(Settings {
        dt: 0.0005,
        floor: None,
        ..Settings::default()
    });
    world.gravity = DVec3::ZERO;
    world
}

fn sheet() -> xpbd::Cloth {
    let mut body = xpbd::SoftBody::default();
    for p in [DVec3::ZERO, DVec3::X, DVec3::Y] {
        body.add_point(p, 1.0);
    }
    xpbd::Cloth {
        body,
        triangles: vec![[0, 1, 2]],
    }
}

fn fabric(cloth: &mut xpbd::Cloth) -> Fabric<'_> {
    Fabric {
        cloth,
        integration: xpbd::Step {
            dt: 0.0005,
            gravity: DVec3::ZERO,
            retention: 1.0,
            ..xpbd::Step::default()
        },
    }
}

fn particle(position: DVec3) -> mpm::Point {
    let material = mpm::Material {
        young: 24000.0,
        poisson: 0.25,
        density: 1000.0,
        law: mpm::Law::Sand {
            friction_angle: 0.5,
        },
    };
    mpm::Point::new(position, -DVec3::Z, 0.000125, material).unwrap()
}

#[test]
fn face_interior_transfers_friction_and_torque_without_momentum_loss() {
    let mut w = world();
    let mut ball = RigidBody::new(DVec3::new(0.25, 0.25, 0.1), 0.1, 1.0);
    let before = DVec3::X - DVec3::Z;
    ball.velocity = before;
    let id = w.add(ball);
    let mut cloth = sheet();
    let mut solver = Solver::default();
    let law = Contact {
        friction: 0.15,
        thickness: 0.0,
        restitution: 0.0,
    };
    let r = solver.step(&mut w, None, Some(fabric(&mut cloth)), law, 1).unwrap();
    assert_eq!(r.rigid_fabric, 1);
    let b = &w.bodies()[id];
    assert!(b.spin.y > 0.0);
    assert!((r.rigid_impulse.x.abs() - 0.15 * r.rigid_impulse.z).abs() < 1e-10);
    let momentum = b.velocity + cloth.body.velocity.iter().sum::<DVec3>();
    assert!(momentum.distance(before) < 1e-10);
    assert!(cloth.body.velocity[0].abs_diff_eq(cloth.body.velocity[1] * 2.0, 1e-10));
    let mut angular = b.center.cross(b.velocity) + 0.004 * b.spin;
    for (&p, &v) in cloth.body.points.iter().zip(&cloth.body.velocity) {
        angular += p.cross(v);
    }
    assert!(angular.distance(DVec3::new(0.25, 0.25, 0.1).cross(before)) < 1e-10);
}

#[test]
fn rotated_rigid_tool_receives_mpm_grid_reaction() {
    let mut w = world();
    let mut tool = RigidBody::dynamic(Shape::Box(DVec3::new(0.25, 0.17, 0.05)), -0.05 * DVec3::Z, 2.0);
    tool.rotation = DQuat::from_rotation_z(0.5);
    w.add(tool);
    let mut points = [particle(DVec3::new(0.1, 0.0, 0.02))];
    let before = points[0].mass() * points[0].velocity;
    let mut grid = mpm::Solver::new(0.05).unwrap();
    let grains = Granular {
        solver: &mut grid,
        points: &mut points,
        floor: None,
    };
    let r = Solver::default().step(&mut w, Some(grains), None, Contact::default(), 1).unwrap();
    assert!(r.rigid_grid > 0 && r.granular_impulse.z > 0.0);
    assert!(w.bodies()[0].spin.y > 0.0);
    let after = 2.0 * w.bodies()[0].velocity + points[0].mass() * points[0].velocity;
    assert!(before.distance(after) < 1e-11);
}

#[test]
fn material_reaction_reaches_pinned_triangle_supports() {
    let mut w = world();
    let mut cloth = sheet();
    for i in 0..3 {
        cloth.body.pin(i, cloth.body.points[i]);
    }
    let mut points = [particle(DVec3::new(0.2, 0.2, 0.015))];
    let mut grid = mpm::Solver::new(0.05).unwrap();
    let grains = Granular {
        solver: &mut grid,
        points: &mut points,
        floor: None,
    };
    let r = Solver::default()
        .step(&mut w, Some(grains), Some(fabric(&mut cloth)), Contact::default(), 1)
        .unwrap();
    assert!(r.material_fabric > 0 && r.support_impulse.z < 0.0);
    assert!((r.granular_impulse + r.support_impulse).length() < 1e-12);
    assert_eq!(r.fabric_impulse, DVec3::ZERO);
}

#[test]
fn rejected_grid_step_restores_earlier_fabric_impulses() {
    let mut w = world();
    let mut ball = RigidBody::new(DVec3::new(0.25, 0.25, 0.1), 0.1, 1.0);
    ball.velocity = -DVec3::Z;
    w.add(ball);
    let before = w.bodies().to_vec();
    let mut cloth = sheet();
    let mut points = [particle(DVec3::ZERO)];
    let mut grid = mpm::Solver::new(0.00001).unwrap();
    let grains = Granular {
        solver: &mut grid,
        points: &mut points,
        floor: None,
    };
    let r =
        Solver::default().step(&mut w, Some(grains), Some(fabric(&mut cloth)), Contact::default(), 1);
    assert_eq!(r.unwrap_err(), Error::Mpm(mpm::Error::TimeStep));
    assert_eq!(w.bodies(), before);
    assert_eq!(cloth.body.velocity, vec![DVec3::ZERO; 3]);
    assert_eq!(w.tick(), 0);
}
