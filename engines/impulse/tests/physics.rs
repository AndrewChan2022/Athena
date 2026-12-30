use athena_impulse::{DT, DVec3, GRAVITY, HZ, Particles, Sphere, World};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

fn ball(x: f64, vx: f64, mass: f64) -> Sphere {
    let mut body = Sphere::new(DVec3::new(x, 0.0, 3.0), 0.5, mass).with_surface(1.0, 0.0);
    body.velocity.x = vx;
    body
}

#[test]
fn free_fall_matches_semi_implicit_euler() {
    let mut world = World::default();
    world.add(ball(0.0, 0.0, 1.0));
    let n = HZ / 2;
    for _ in 0..n {
        assert!(world.step().is_empty());
    }
    let a = &world.bodies()[0];
    close(a.velocity.z, GRAVITY.z * 0.5);
    close(a.center.z, 3.0 + GRAVITY.z * DT * DT * f64::from(n * (n + 1)) / 2.0);
}

#[test]
fn elastic_collision_preserves_momentum_and_energy() {
    let mut world = World::default();
    world.gravity = DVec3::ZERO;
    world.add(ball(-0.5, 3.0, 2.0));
    world.add(ball(0.5, -1.0, 1.0));
    let events = world.step();
    assert_eq!(events.len(), 1);
    close(events[0].speed, 4.0);
    let a = &world.bodies()[0];
    let b = &world.bodies()[1];
    close(2.0 * a.velocity.x + b.velocity.x, 5.0);
    close(2.0 * a.velocity.length_squared() + b.velocity.length_squared(), 19.0);
    close(a.center.distance(b.center), 1.0);
    assert!(world.step().is_empty());
}

#[test]
fn floor_restitution_and_friction_generate_spin() {
    let mut world = World::default();
    world.gravity = DVec3::ZERO;
    let mut body = Sphere::new(DVec3::Z, 1.0, 1.0).with_surface(0.5, 0.8);
    body.velocity = DVec3::new(1.0, 0.0, -2.0);
    world.add(body);
    assert_eq!(world.step()[0].other, None);
    let a = &world.bodies()[0];
    close(a.velocity.z, 1.0);
    close(a.velocity.x, a.spin.y);
    assert!(a.spin.y > 0.0);
    world.step();
    close(world.bodies()[0].rotation.length(), 1.0);
}

#[test]
fn settles_without_continual_bursts() {
    let mut world = World::default();
    world.add(Sphere::new(DVec3::Z, 0.2, 1.0));
    for _ in 0..HZ * 5 {
        world.step();
    }
    assert!(world.step().is_empty());
    close(world.bodies()[0].center.z, 0.2);
    close(world.bodies()[0].velocity.z, 0.0);
}

#[test]
fn coincident_centers_separate_without_nan() {
    let mut world = World::default();
    world.add(ball(0.0, 0.0, 1.0));
    world.add(ball(0.0, 0.0, 1.0));
    world.step();
    close(world.bodies()[0].center.distance(world.bodies()[1].center), 1.0);
}

#[test]
fn particle_budget_replay_floor_and_expiration() {
    let mut world = World::default();
    world.add(ball(-0.5, 1.0, 1.0));
    world.add(ball(0.5, -1.0, 1.0));
    let event = world.step()[0];
    let mut a = Particles::new(12, 42);
    let mut b = Particles::new(12, 42);
    a.burst(&event, 100);
    b.burst(&event, 12);
    assert_eq!(a.live().len(), 12);
    for _ in 0..HZ {
        a.step(GRAVITY);
        b.step(GRAVITY);
        assert_eq!(a.live(), b.live());
        for p in a.live() {
            assert!(p.center.z >= p.radius);
        }
    }
    assert!(a.live().is_empty());
    a.burst(&event, 2);
    assert_eq!(a.live().len(), 2);
    assert_eq!(a.live()[0].id, 12);
    assert_eq!(a.live()[1].id, 13);
}
