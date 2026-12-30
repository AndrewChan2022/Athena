use athena_impulse::{DVec3, HZ, Particles, Sphere, World};

fn main() {
    let mut world = World::default();
    world.add(Sphere::new(DVec3::Z * 2.0, 0.25, 1.0));
    let mut particles = Particles::new(128, 17);
    println!("tick,height_m,speed_z_m_s,impact_count,particles");
    for _ in 0..3 * HZ {
        particles.step(world.gravity);
        let events = world.step();
        for hit in events {
            particles.burst(hit, 32);
        }
        let count = events.len();
        if count > 0 || world.tick().is_multiple_of(24) {
            let ball = &world.bodies()[0];
            println!(
                "{},{:.5},{:.5},{},{}",
                world.tick(),
                ball.center.z,
                ball.velocity.z,
                count,
                particles.live().len()
            );
        }
    }
}
