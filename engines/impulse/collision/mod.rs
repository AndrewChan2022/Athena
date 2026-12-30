mod broad_phase;
mod continuous;
mod manifold;
mod narrow_phase;
use crate::{DVec3, core::geometry::vector, spatial::Bounds};
pub use broad_phase::BroadPhase;
pub(crate) use manifold::Contact;
use manifold::Patch;
use parry3d_f64::shape::SharedShape;
use std::collections::BTreeMap;

// Keep support points on very slightly tilted faces in the same manifold.
const SKIN: f64 = 1e-3;

pub(crate) type ContactCache = BTreeMap<(usize, usize), Patch>;

pub(crate) struct Collision {
    pub shapes: Vec<SharedShape>,
    pub contacts: Vec<Contact>,
    pub pairs: Vec<(usize, usize)>,
    broad: Box<dyn BroadPhase>,
    bounds: Vec<Bounds>,
    pub(crate) cache: ContactCache,
}

impl Collision {
    pub fn new(broad: Box<dyn BroadPhase>) -> Self {
        Self {
            shapes: vec![SharedShape::halfspace(vector(DVec3::Z))],
            contacts: Vec::new(),
            pairs: Vec::new(),
            broad,
            bounds: Vec::new(),
            cache: BTreeMap::new(),
        }
    }
}
