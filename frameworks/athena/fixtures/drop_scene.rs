use athena_impulse::{DVec3, Particles, Sphere, World};
use std::f64::consts::TAU;

pub const CAPACITY: usize = 384;

pub struct DropScene {
    pub world: World,
    pub dust: Particles,
}

impl DropScene {
    pub fn new() -> Self {
        let mut world = World::default();
        let mut striker = Sphere::new(DVec3::new(0.0, 0.0, 2.45), 0.46, 3.0).with_surface(0.64, 0.23);
        striker.spin = DVec3::new(0.7, -0.6, 0.3);
        world.add(striker);
        for index in 0..6 {
            let a = TAU * index as f64 / 6.0;
            let center = DVec3::new(0.49 * a.cos(), 0.49 * a.sin(), 0.23);
            world.add(Sphere::new(center, 0.23, 0.55).with_surface(0.72, 0.35));
        }
        Self {
            world,
            dust: Particles::new(CAPACITY, 17),
        }
    }

    pub fn advance_to(&mut self, tick: u64) {
        assert!(tick >= self.world.tick());
        while self.world.tick() < tick {
            self.dust.step(self.world.gravity);
            for impact in self.world.step() {
                if impact.speed > 1.0 {
                    self.dust.burst(impact, (impact.speed * 16.0) as usize);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playback_cadence_does_not_change_outcome() {
        let mut a = DropScene::new();
        let mut b = DropScene::new();
        for tick in (0..=180).step_by(3) {
            a.advance_to(tick);
        }
        b.advance_to(180);
        assert_eq!(a.world.bodies(), b.world.bodies());
        assert_eq!(a.dust.live(), b.dust.live());
        assert!(!a.dust.live().is_empty());
        for body in &a.world.bodies()[1..] {
            assert!(body.center.truncate().length() > 0.6);
        }
    }
}
