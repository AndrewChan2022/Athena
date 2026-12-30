use super::{Kind, SoftBody};
use glam::DVec3;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub struct Fabric {
    /// Kilograms per square meter.
    pub density: f64,
    pub stretch: f64,
    pub shear: f64,
    pub bend: f64,
}

impl Default for Fabric {
    fn default() -> Self {
        Self {
            density: 0.25,
            stretch: 1e-7,
            shear: 1e-5,
            bend: 1000.0,
        }
    }
}

pub struct Cloth {
    pub body: SoftBody,
    pub triangles: Vec<[usize; 3]>,
}

impl Cloth {
    /// A parallelogram spanned by two full edge vectors. Resolution counts quads.
    pub fn grid(origin: DVec3, u: DVec3, v: DVec3, resolution: [usize; 2], fabric: Fabric) -> Self {
        let [cols, rows] = resolution;
        assert!(cols > 0 && rows > 0 && fabric.density > 0.0 && fabric.density.is_finite());
        let width = cols + 1;
        let dx = u / cols as f64;
        let dy = v / rows as f64;
        let area = dx.cross(dy).length();
        assert!(area > 0.0 && area.is_finite());
        let mut body = SoftBody::default();
        let mut triangles = Vec::new();
        for y in 0..=rows {
            for x in 0..=cols {
                // Each quad contributes one quarter of its mass to each corner.
                let nx = usize::from(x > 0) + usize::from(x < cols);
                let ny = usize::from(y > 0) + usize::from(y < rows);
                let mass = fabric.density * area * (nx * ny) as f64 * 0.25;
                let i = body.add_point(origin + dx * x as f64 + dy * y as f64, mass.recip());
                if x > 0 {
                    body.distance(i - 1, i, fabric.stretch);
                }
                if y > 0 {
                    body.distance(i - width, i, fabric.stretch);
                }
                if x > 0 && y > 0 {
                    let a = i - width - 1;
                    let b = i - width;
                    let c = i - 1;
                    body.distance(a, i, fabric.shear);
                    body.distance(b, c, fabric.shear);
                    triangles.extend([[a, b, i], [a, i, c]]);
                }
            }
        }
        let mut adjacent = BTreeMap::new();
        for &[a, b, c] in &triangles {
            for (i, j, opposite) in [(a, b, c), (b, c, a), (c, a, b)] {
                let edge = (i.min(j), i.max(j));
                if let Some(other) = adjacent.remove(&edge) {
                    body.constrain([i, j, opposite, other], Kind::Dihedral, fabric.bend);
                } else {
                    adjacent.insert(edge, opposite);
                }
            }
        }
        Self {
            body,
            triangles,
        }
    }
}
