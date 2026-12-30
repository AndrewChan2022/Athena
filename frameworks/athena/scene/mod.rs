//! Analytic scene primitives with stable motion records and a stackless preview BVH.
pub mod snapshot;

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};

pub const PAINT: f32 = 0.;
pub const METAL: f32 = 1.;
pub const WOOD: f32 = 2.;
pub const EGG: f32 = 3.;
pub const FILM: f32 = 4.;
pub const WAX: f32 = 5.;
pub const GLOW: f32 = 6.;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Node {
    lo: Vec4,
    hi: Vec4,
    a: Vec4,
    b: Vec4,
    c: Vec4,
    paint: Vec4,
}

#[derive(Default)]
pub struct Scene {
    pub items: Vec<Node>,
    pub tracks: std::collections::BTreeMap<usize, u64>,
}

impl Node {
    /// Original primitives, before the software renderer partitions them.
    pub fn motion_data(&self) -> [Vec4; 4] {
        [self.a, self.b, self.c.with_w(self.hi.w), self.paint]
    }
}

impl Scene {
    pub fn ellipsoid(&mut self, center: Vec3, radii: Vec3, paint: Vec4) {
        self.items.push(Node {
            lo: (center - radii).extend(0.),
            hi: (center + radii).extend(1.),
            a: center.extend(0.),
            b: radii.extend(0.),
            c: Vec4::ZERO,
            paint,
        });
    }

    // V1 leaves c.xyz unused for frustums and balls. Store the run
    // boundary in that space so older players can still draw the proxies.
    pub fn mark_strand(&mut self, first: usize) {
        for (index, node) in self.items[first..].iter_mut().enumerate() {
            node.c.x = 1.;
            if index == 0 {
                node.c.y = 1.;
            }
        }
    }

    pub fn tracked_ball(&mut self, key: u64, center: Vec3, r: f32, paint: Vec4) {
        self.tracks.insert(self.items.len(), key);
        self.ball(center, r, paint);
    }

    pub fn ball(&mut self, center: Vec3, r: f32, paint: Vec4) {
        self.ellipsoid(center, Vec3::splat(r), paint);
    }

    pub fn frustum(&mut self, a: Vec3, b: Vec3, r: f32, s: f32, paint: Vec4) {
        let pad = Vec3::splat(r.max(s));
        self.items.push(Node {
            lo: (a.min(b) - pad).extend(0.),
            hi: (a.max(b) + pad).extend(2.),
            a: a.extend(r),
            b: b.extend(s),
            c: Vec4::ZERO,
            paint,
        });
    }

    pub fn triangle(&mut self, a: Vec3, b: Vec3, c: Vec3, paint: Vec4) {
        let pad = Vec3::splat(0.0001);
        self.items.push(Node {
            lo: (a.min(b).min(c) - pad).extend(0.),
            hi: (a.max(b).max(c) + pad).extend(3.),
            a: a.extend(0.),
            b: (b - a).extend(0.),
            c: (c - a).extend(0.),
            paint,
        });
    }

    pub fn build(&mut self) -> Vec<Node> {
        let mut nodes = Vec::with_capacity(self.items.len() * 2);
        if !self.items.is_empty() {
            partition(&mut self.items, &mut nodes);
        }
        nodes
    }
}

fn partition(items: &mut [Node], out: &mut Vec<Node>) {
    if items.len() == 1 {
        let mut leaf = items[0];
        leaf.lo.w = (out.len() + 1) as f32;
        out.push(leaf);
        return;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    for item in items.iter() {
        lo = lo.min(item.lo.truncate());
        hi = hi.max(item.hi.truncate());
    }
    let id = out.len();
    out.push(Node::zeroed());
    let extent = hi - lo;
    let axis = if extent.x > extent.y && extent.x > extent.z {
        0
    } else {
        usize::from(extent.z > extent.y) + 1
    };
    let mid = items.len() / 2;
    items.select_nth_unstable_by(mid, |a, b| {
        (a.lo[axis] + a.hi[axis]).total_cmp(&(b.lo[axis] + b.hi[axis]))
    });
    let (left, right) = items.split_at_mut(mid);
    partition(left, out);
    partition(right, out);
    out[id].lo = lo.extend(out.len() as f32);
    out[id].hi = hi.extend(0.);
}
