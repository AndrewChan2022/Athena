//! Compact node storage shared by particles whose quadratic supports overlap.
use glam::{DVec3, IVec3};
use std::collections::HashMap;

#[derive(Default)]
pub(crate) struct Grid<T> {
    ids: HashMap<IVec3, usize>,
    pub nodes: Vec<(IVec3, T)>,
}

impl<T: Default> Grid<T> {
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.ids.clear();
    }

    pub fn insert(&mut self, key: IVec3) -> usize {
        *self.ids.entry(key).or_insert_with(|| {
            self.nodes.push((key, T::default()));
            self.nodes.len() - 1
        })
    }
}

pub(crate) struct Stencil {
    pub base: IVec3,
    offset: DVec3,
    weights: [DVec3; 3],
}

impl Stencil {
    pub fn new(x: DVec3) -> Self {
        let base = (x - DVec3::splat(0.5)).floor().as_ivec3();
        let offset = x - base.as_dvec3();
        let a = DVec3::splat(1.5) - offset;
        let b = offset - DVec3::ONE;
        let c = offset - DVec3::splat(0.5);
        Self {
            base,
            offset,
            weights: [0.5 * a * a, DVec3::splat(0.75) - b * b, 0.5 * c * c],
        }
    }

    pub fn visit(&self, mut f: impl FnMut(usize, IVec3, DVec3, f64)) {
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    let d = IVec3::new(x as i32, y as i32, z as i32);
                    let w = self.weights[x].x * self.weights[y].y * self.weights[z].z;
                    f(x + 3 * y + 9 * z, self.base + d, d.as_dvec3() - self.offset, w);
                }
            }
        }
    }
}
