//! Surface triangles use three independent distances so wire passes can hide diagonals.
pub(crate) mod detail;
pub mod hex;
pub mod solids;
use crate::{Mesh, Vertex};
use glam::Vec3;

#[derive(Default)]
pub struct Surface {
    pub vertices: Vec<Vertex>,
}

impl Surface {
    pub fn triangle(&mut self, mut v: [Vertex; 3], edges: [bool; 3]) {
        for (i, p) in v.iter_mut().enumerate() {
            for (j, enabled) in edges.iter().enumerate() {
                p.edge[j] = if *enabled && j != i {
                    0.
                } else {
                    1.
                };
            }
        }
        self.vertices.extend(v);
    }

    pub fn quad(&mut self, [a, b, c, d]: [Vertex; 4]) {
        self.triangle([a, b, c], [true, false, true]);
        self.triangle([a, c, d], [true, true, false]);
    }

    pub fn flat(&mut self, points: [Vec3; 4]) {
        let n = (points[1] - points[0]).cross(points[3] - points[0]).normalize_or_zero();
        self.quad(points.map(|p| {
            Vertex::new(p, n)
        }));
    }

    pub fn finish(self) -> Mesh {
        Mesh::new(self.vertices).expect("valid generated surface")
    }
}
pub mod section;
