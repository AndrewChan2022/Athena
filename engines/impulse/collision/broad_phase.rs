use super::{Collision, SKIN};
use crate::DVec3;
use crate::core::geometry::vec3;
use crate::spatial::{AabbTree, Bounds};
use crate::{Motion, RigidBody};
/// Pluggable candidate generator. Replace the output with unique (higher, lower)
/// index pairs in sorted order, conservatively including every overlap.
pub trait BroadPhase: Send + Sync {
    fn candidates(&mut self, boxes: &[Bounds], out: &mut Vec<(usize, usize)>);
}

impl BroadPhase for AabbTree {
    fn candidates(&mut self, boxes: &[Bounds], out: &mut Vec<(usize, usize)>) {
        self.update(boxes);
        self.pairs(out);
    }
}

impl Collision {
    // Slot 0 is the optional infinite floor. Never insert it into the finite tree.
    pub fn candidates(&mut self, bodies: &[RigidBody], floor: bool, sweep: f64) {
        self.bounds.clear();
        for (body, shape) in bodies[1..].iter().zip(&self.shapes[1..]) {
            let aabb = shape.compute_aabb(&body.pose());
            let delta = body.velocity * sweep;
            self.bounds.push(Bounds {
                min: vec3(aabb.mins) + delta.min(DVec3::ZERO) - SKIN,
                max: vec3(aabb.maxs) + delta.max(DVec3::ZERO) + SKIN,
            });
        }
        self.broad.candidates(&self.bounds, &mut self.pairs);
        for (a, b) in &mut self.pairs {
            *a += 1;
            *b += 1;
        }
        if floor {
            for (i, bounds) in self.bounds.iter().enumerate() {
                if bounds.min.z <= 0.0 {
                    self.pairs.push((i + 1, 0));
                }
            }
        }
        self.pairs.retain(|&(a, b)| {
            bodies[a].motion() == Motion::Dynamic || bodies[b].motion() == Motion::Dynamic
        });
    }
}
