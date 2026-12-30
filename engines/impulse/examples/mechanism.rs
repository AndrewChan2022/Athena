//! No renderer or GPU required. A hinged arm strikes a stack of blocks.
use athena_impulse::{DVec3, HZ, Joint, RigidBody, Shape, World};

fn main() {
    let mut world = World::default();
    let pivot = DVec3::new(0.0, 0.0, 2.2);
    let support = world.add(RigidBody::fixed(Shape::Ball(0.04), pivot));
    let hammer =
        RigidBody::dynamic(Shape::Box(DVec3::new(0.24, 0.35, 0.25)), pivot - DVec3::X * 1.6, 3.0);
    let bob = world.add(hammer);
    world.add_joint(Joint::hinge(support, bob, DVec3::ZERO, DVec3::X * 1.6, DVec3::Y, DVec3::Y));
    for i in 0..4 {
        let center = DVec3::new(0.48, 0.0, 0.22 + 0.44 * i as f64);
        let block = RigidBody::dynamic(Shape::Box(DVec3::splat(0.22)), center, 1.0);
        world.add(block.with_surface(0.05, 0.6));
    }

    println!("tick,x,z,candidates,contacts,impacts,sleeping");
    for _ in 0..HZ * 5 {
        let hits = world.step().len();
        let tick = world.tick();
        if hits > 0 || tick.is_multiple_of(24) {
            let center = world.bodies()[bob].center;
            let stats = world.statistics();
            println!(
                "{tick},{:.4},{:.4},{},{},{hits},{}",
                center.x, center.z, stats.candidates, stats.contacts, stats.sleeping
            );
        }
    }
}
