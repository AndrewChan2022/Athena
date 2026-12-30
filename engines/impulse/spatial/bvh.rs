//! A sparse uniform grid for point neighborhoods and a refittable AABB tree for colliders.
use crate::DVec3;
use crate::core::geometry::vector;

use parry3d_f64::bounding_volume::Aabb;
use parry3d_f64::partitioning::{Bvh, BvhBuildStrategy, BvhWorkspace};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}

impl Bounds {
    fn aabb(self) -> Aabb {
        assert!(self.min.is_finite() && self.max.is_finite() && self.min.cmple(self.max).all());
        Aabb::new(vector(self.min), vector(self.max))
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.min.cmple(other.max).all() && self.max.cmpge(other.min).all()
    }
}

#[derive(Default)]
pub struct AabbTree {
    tree: Bvh,
    workspace: BvhWorkspace,
    leaves: Vec<Aabb>,
}

impl AabbTree {
    /// Indices stay stable until the next rebuild. Static clients can build once and query repeatedly.
    pub fn update(&mut self, boxes: &[Bounds]) {
        let rebuild = boxes.len() != self.leaves.len();
        if rebuild {
            self.leaves = boxes.iter().map(|bounds| bounds.aabb()).collect();
            self.tree = Bvh::from_leaves(BvhBuildStrategy::Binned, &self.leaves);
            return;
        }
        let mut changed = false;
        for (i, bounds) in boxes.iter().enumerate() {
            let aabb = bounds.aabb();
            if self.leaves[i] != aabb {
                self.leaves[i] = aabb;
                self.tree.insert_or_update_partially(aabb, i as u32, 0.0);
                changed = true;
            }
        }
        if changed {
            self.tree.refit(&mut self.workspace);
            self.tree.optimize_incremental(&mut self.workspace);
        }
    }

    pub fn query(&self, bounds: Bounds, mut visit: impl FnMut(usize)) {
        let query = bounds.aabb();
        for id in self.tree.intersect_aabb(&query) {
            visit(id as usize);
        }
    }

    pub fn pairs(&self, out: &mut Vec<(usize, usize)>) {
        out.clear();
        for (a, bounds) in self.leaves.iter().enumerate() {
            for b in self.tree.intersect_aabb(bounds) {
                if (b as usize) < a {
                    out.push((a, b as usize));
                }
            }
        }
        out.sort_unstable();
    }
}
