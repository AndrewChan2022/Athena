//! Two-way exchanges across rigid, deformable, liquid and thermal solvers.
pub mod heat;
pub mod materials;
pub mod phase;
pub mod surface;
use crate::sph::{Sph, SphReport};
use crate::{DVec3, Motion, World};

pub(crate) struct Solid {
    pub center: DVec3,
    pub velocity: DVec3,
    pub radius: f64,
    pub reaction: DVec3,
}

impl Sph {
    /// Explicit two-way coupling. Call once before World::step, with unique sphere IDs.
    pub fn step_with_balls(&mut self, world: &mut World, ids: &[usize]) -> SphReport {
        self.advance_balls(world, ids, world.settings().dt)
    }

    pub(crate) fn advance_balls(&mut self, world: &mut World, ids: &[usize], dt: f64) -> SphReport {
        let mut solids = Vec::new();
        for (index, &id) in ids.iter().enumerate() {
            assert!(!ids[..index].contains(&id));
            let body = &world.bodies()[id];
            solids.push(Solid {
                center: body.center,
                velocity: body.velocity,
                radius: body.radius(),
                reaction: DVec3::ZERO,
            });
        }
        let report = self.advance(dt, world.gravity, &mut solids);
        for (solid, &id) in solids.iter().zip(ids) {
            if world.bodies()[id].motion() == Motion::Dynamic && solid.reaction != DVec3::ZERO {
                let center = world.bodies()[id].center;
                world.apply_impulse(id, center, solid.reaction);
            }
        }
        report
    }
}
