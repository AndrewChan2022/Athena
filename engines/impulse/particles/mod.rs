pub mod film;
use crate::{DT, DVec3, Impact};

#[derive(Clone, Debug, PartialEq)]
pub struct Particle {
    /// Monotonic birth identity, independent of compaction in the live array.
    pub id: u64,
    pub center: DVec3,
    pub velocity: DVec3,
    pub radius: f64,
    pub remaining: f64,
}

/// Seeded ballistic particles with one-way floor contacts and a fixed live budget.
pub struct Particles {
    live: Vec<Particle>,
    limit: usize,
    seed: u64,
    next_id: u64,
}

impl Particles {
    pub fn new(limit: usize, seed: u64) -> Self {
        Self {
            live: Vec::with_capacity(limit),
            limit,
            seed,
            next_id: 0,
        }
    }

    pub fn live(&self) -> &[Particle] {
        &self.live
    }

    fn sample(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.seed >> 32) as f64 / 4294967296.0
    }

    pub fn burst(&mut self, hit: &Impact, count: usize) {
        for _ in 0..count.min(self.limit - self.live.len()) {
            let angle = self.sample() * std::f64::consts::TAU;
            let spread = 0.15 + self.sample() * 0.6;
            let lift = 0.12 + self.sample() * 0.65;
            let velocity = DVec3::new(angle.cos() * spread, angle.sin() * spread, lift);
            let radius = 0.006 + self.sample() * 0.017;
            let remaining = 0.25 + self.sample() * 0.6;
            let mut center = hit.point;
            center.z = center.z.max(radius);
            let id = self.next_id;
            self.next_id += 1;
            self.live.push(Particle {
                id,
                center,
                velocity: velocity * hit.speed,
                radius,
                remaining,
            });
        }
    }

    pub fn step(&mut self, gravity: DVec3) {
        self.live.retain_mut(|p| {
            p.remaining -= DT;
            p.velocity += gravity * DT;
            p.center += p.velocity * DT;
            if p.center.z < p.radius {
                p.center.z = p.radius;
                p.velocity.z = -p.velocity.z * 0.35;
                p.velocity.x *= 0.75;
                p.velocity.y *= 0.75;
            }
            p.remaining > 0.0
        });
    }
}
