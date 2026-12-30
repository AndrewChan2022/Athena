//! Cartesian cell indices, with an extra upper plane for staggered face data.
use glam::IVec3;

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub size: IVec3,
}

impl Layout {
    pub fn index(self, p: IVec3) -> usize {
        debug_assert!(p.cmpge(IVec3::ZERO).all() && p.cmple(self.size).all());
        p.x as usize
            + (self.size.x as usize + 1) * (p.y as usize + (self.size.y as usize + 1) * p.z as usize)
    }

    pub fn inside(self, p: IVec3) -> bool {
        p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size).all()
    }

    pub fn face(self, p: IVec3, a: usize) -> bool {
        p.cmpge(IVec3::ZERO).all() && p.cmplt(self.size + IVec3::AXES[a]).all()
    }

    pub fn cells(self) -> impl Iterator<Item = IVec3> {
        let n = self.size;
        (0..n.z)
            .flat_map(move |z| (0..n.y).flat_map(move |y| (0..n.x).map(move |x| IVec3::new(x, y, z))))
    }
}
