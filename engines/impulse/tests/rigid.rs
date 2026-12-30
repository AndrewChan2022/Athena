use athena_impulse::{DQuat, DVec3, HZ, Joint, Motion, Part, RigidBody, Settings, Shape, World};

fn free() -> World {
    let mut world = World::new(Settings {
        floor: None,
        ..Settings::default()
    });
    world.gravity = DVec3::ZERO;
    world
}

fn cube(center: DVec3) -> RigidBody {
    RigidBody::dynamic(Shape::Box(DVec3::splat(0.5)), center, 1.0).with_surface(0.0, 0.7)
}

#[test]
fn box_stack_warm_starts_sleeps_and_wakes_as_one_island() {
    let mut w = World::default();
    for i in 0..4 {
        w.add(cube(DVec3::Z * (0.5 + i as f64)));
    }
    w.add(cube(DVec3::new(5.0, 0.0, 0.5)));
    w.step();
    w.step();
    assert!(w.statistics().warm_starts >= 4, "{:?}", w.statistics());
    for _ in 0..HZ * 4 {
        w.step();
    }
    assert_eq!(w.statistics().islands, 2, "{:?}", w.statistics());
    assert_eq!(w.statistics().sleeping, 5, "{:?} top={:?}", w.statistics(), w.bodies()[3]);
    for (i, body) in w.bodies()[..4].iter().enumerate() {
        assert!(body.center.distance(DVec3::Z * (i as f64 + 0.5)) < 0.01);
    }
    w.apply_impulse(3, w.bodies()[3].center, DVec3::X);
    w.step();
    assert_eq!(w.statistics().sleeping, 1);
    assert!(w.bodies()[4].sleeping());
}

#[test]
fn rotated_boxes_have_multiple_contact_points() {
    let mut w = free();
    w.add(RigidBody::fixed(Shape::Box(DVec3::splat(0.5)), DVec3::ZERO));
    let mut b = cube(DVec3::Z * 0.99);
    b.rotation = DQuat::from_rotation_z(0.33);
    b.velocity = -DVec3::Z;
    w.add(b);
    assert_eq!(w.step().len(), 1);
    assert!(w.statistics().contacts >= 3);
    assert!(w.bodies()[1].velocity.z.abs() < 1e-3);
}

#[test]
fn convex_hulls_separate_under_impact() {
    let shape = Shape::Hull(vec![
        DVec3::new(-1.0, -1.0, -0.5),
        DVec3::new(1.0, -1.0, -0.5),
        DVec3::new(0.0, 2.0, -0.5),
        DVec3::new(0.0, 0.0, 1.5),
    ]);
    let mut w = free();
    w.add(RigidBody::fixed(shape.clone(), DVec3::ZERO));
    let mut b = RigidBody::dynamic(shape, DVec3::Z * 1.95, 1.0);
    b.velocity = -DVec3::Z;
    w.add(b);
    assert_eq!(w.step().len(), 1);
    assert!(w.bodies()[1].center.z >= 1.999);
    assert!(w.bodies()[1].velocity.z > 0.0);
}

#[test]
fn capsule_lands_on_triangle_mesh() {
    let mut w = World::new(Settings {
        floor: None,
        ..Settings::default()
    });
    let ground = Shape::Mesh {
        vertices: vec![
            DVec3::new(-4.0, -4.0, 0.0),
            DVec3::new(4.0, -4.0, 0.0),
            DVec3::new(0.0, 4.0, 0.0),
        ],
        triangles: vec![[0, 1, 2]],
    };
    w.add(RigidBody::fixed(ground, DVec3::ZERO));
    let b = RigidBody::dynamic(
        Shape::Capsule {
            half_height: 0.3,
            radius: 0.2,
        },
        DVec3::Z,
        1.0,
    );
    w.add(b.with_surface(0.0, 0.3));
    for _ in 0..HZ {
        w.step();
    }
    assert!((w.bodies()[1].center.z - 0.5).abs() < 1e-4);
}

#[test]
fn offset_compound_uses_child_transforms_and_mass_center() {
    let mut w = free();
    let parts = [0.0, 2.0].map(|x| Part {
        offset: DVec3::X * x,
        rotation: DQuat::IDENTITY,
        shape: Shape::Ball(0.3),
    });
    let mut b = RigidBody::dynamic(Shape::Compound(parts.to_vec()), DVec3::X, 2.0);
    b.velocity = -DVec3::Z;
    w.add(b);
    w.add(RigidBody::fixed(Shape::Ball(0.3), -DVec3::Z * 0.6));
    assert!(w.bodies()[0].origin().length() < 1e-9);
    assert_eq!(w.step().len(), 1);
    assert!(w.bodies()[0].spin.y > 0.0);
}

#[test]
fn ccd_stops_a_fast_projectile_at_a_thin_wall() {
    let mut w = free();
    w.add(RigidBody::fixed(Shape::Box(DVec3::new(0.01, 2.0, 2.0)), DVec3::ZERO));
    let mut ball = RigidBody::new(-DVec3::X, 0.05, 1.0);
    ball.velocity = DVec3::X * 600.0;
    ball.ccd = true;
    w.add(ball);
    assert_eq!(w.step().len(), 1);
    assert_eq!(w.statistics().ccd_splits, 1);
    assert!(!w.statistics().ccd_limit_reached);
    assert!(w.bodies()[1].center.x < -0.06);
    assert!(w.bodies()[1].velocity.x < 0.0);
}

#[test]
fn pendulum_holds_distance_and_ball_joint_keeps_anchor() {
    for ball_joint in [false, true] {
        let mut w = World::new(Settings {
            floor: None,
            ..Settings::default()
        });
        let pivot = w.add(RigidBody::fixed(Shape::Ball(0.05), DVec3::ZERO));
        let bob = w.add(RigidBody::new(DVec3::X, 0.2, 1.0));
        let joint = if ball_joint {
            Joint::ball(pivot, bob, DVec3::ZERO, -DVec3::X)
        } else {
            Joint::distance(pivot, bob, DVec3::ZERO, DVec3::ZERO, 1.0)
        };
        w.add_joint(joint);
        for _ in 0..HZ * 4 {
            w.step();
            let b = &w.bodies()[bob];
            assert!((b.center.length() - 1.0).abs() < 0.005);
            if ball_joint {
                assert!(b.center.distance(b.rotation * DVec3::X) < 0.005);
            }
        }
        assert_eq!(w.bodies()[0].motion(), Motion::Static);
        assert!(w.bodies()[bob].center.z < -0.01);
    }
}

#[test]
fn kinematic_pusher_transfers_momentum_without_slowing() {
    let mut w = free();
    let id = w.add(RigidBody::kinematic(Shape::Box(DVec3::splat(0.5)), DVec3::ZERO));
    w.add(RigidBody::new(DVec3::X, 0.5, 1.0));
    w.set_kinematic_velocity(id, DVec3::X, DVec3::ZERO);
    w.step();
    assert!(w.bodies()[1].velocity.x >= 1.0);
    assert_eq!(w.bodies()[0].velocity, DVec3::X);
}

#[test]
fn a_gap_inside_the_tree_margin_does_not_cause_an_early_bounce() {
    let mut w = free();
    w.add(RigidBody::fixed(Shape::Ball(0.5), DVec3::ZERO));
    let mut b = RigidBody::new(DVec3::X * 1.0046, 0.5, 1.0);
    b.velocity = -DVec3::X;
    w.add(b);
    assert!(w.step().is_empty());
    assert_eq!(w.statistics().contacts, 0);
    assert_eq!(w.step().len(), 1);
}

#[test]
fn torque_free_box_preserves_world_angular_momentum() {
    let mut w = free();
    let mut b = RigidBody::dynamic(Shape::Box(DVec3::new(1.0, 2.0, 3.0)), DVec3::ZERO, 3.0);
    b.spin = DVec3::new(1.0, 2.0, 3.0);
    let inertia = DVec3::new(13.0, 10.0, 5.0);
    let initial = inertia * b.spin;
    w.add(b);
    for _ in 0..HZ * 2 {
        w.step();
    }
    let body = &w.bodies()[0];
    let local = body.rotation.inverse() * body.spin;
    let momentum = body.rotation * (inertia * local);
    assert!(momentum.distance(initial) < 1e-8);
}

#[test]
fn revolute_joint_keeps_a_flywheel_on_axis() {
    let mut w = free();
    let shaft = w.add(RigidBody::fixed(Shape::Ball(0.1), -DVec3::Z));
    let mut wheel = cube(DVec3::ZERO);
    wheel.spin = DVec3::new(0.25, -0.2, 3.0);
    let rotor = w.add(wheel);
    w.add_joint(Joint::hinge(shaft, rotor, DVec3::Z, DVec3::ZERO, DVec3::Z, DVec3::Z));
    for _ in 0..HZ {
        w.step();
    }
    let b = &w.bodies()[rotor];
    assert!((b.rotation * DVec3::Z).distance(DVec3::Z) < 1e-6);
    assert!((b.spin.z - 3.0).abs() < 1e-6);
    assert!(b.center.length() < 1e-8);
}

#[test]
fn two_fast_bodies_exchange_velocities_and_finish_the_tick() {
    let mut w = free();
    for dir in [1.0, -1.0] {
        let mut ball = RigidBody::new(-DVec3::X * dir, 0.1, 1.0).with_surface(1.0, 0.0);
        ball.velocity.x = dir * 480.0;
        ball.ccd = dir > 0.0;
        w.add(ball);
    }
    assert_eq!(w.step().len(), 1);
    assert_eq!(w.statistics().ccd_splits, 1);
    assert!(!w.statistics().ccd_limit_reached);
    assert!((w.bodies()[0].center.x + 1.2).abs() < 1e-8);
    assert!((w.bodies()[1].center.x - 1.2).abs() < 1e-8);
    assert!((w.bodies()[0].velocity.x + 480.0).abs() < 1e-8);
}
