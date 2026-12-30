use crate::DVec3;
use parry3d_f64::query::{ContactManifold, ContactManifoldsWorkspace};
#[derive(Default, Clone)]
pub(crate) struct Patch {
    pub(super) manifolds: Vec<ContactManifold<(), DVec3>>,
    pub(super) workspace: Option<ContactManifoldsWorkspace>,
    pub(super) touched: bool,
}

pub(crate) struct Contact {
    pub a: usize,
    pub b: usize,
    pub ra: DVec3,
    pub rb: DVec3,
    pub normal: DVec3,
    pub depth: f64,
    pub bounce: f64,
    pub friction: f64,
    pub impulse: DVec3,
    pub(super) manifold: usize,
    pub(super) point: usize,
}
