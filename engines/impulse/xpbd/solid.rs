use super::SoftBody;
use glam::DVec3;
use std::collections::BTreeSet;

impl SoftBody {
    /// Build a volume-preserving lattice with shared edge constraints and
    /// lumped mass. Cells must use positive signed rest volumes.
    pub fn tetrahedra(
        points: &[DVec3],
        cells: &[[usize; 4]],
        density: f64,
        stretch: f64,
        volume: f64,
    ) -> Self {
        assert!(density > 0.0 && density.is_finite() && !cells.is_empty());
        let mut masses = vec![0.0; points.len()];
        let mut edges = BTreeSet::new();
        for cell in cells {
            let [a, b, c, d] = cell.map(|i| points[i]);
            let v = (b - a).dot((c - a).cross(d - a)) / 6.0;
            assert!(v > 0.0 && v.is_finite(), "invalid tetrahedron");
            for (i, &node) in cell.iter().enumerate() {
                masses[node] += v * density / 4.0;
                for &other in &cell[..i] {
                    edges.insert((node.min(other), node.max(other)));
                }
            }
        }
        let mut body = Self::default();
        for (&point, mass) in points.iter().zip(masses) {
            assert!(mass > 0.0 && mass.is_finite(), "unreferenced point or invalid mass");
            body.add_point(point, mass.recip());
        }
        for (a, b) in edges {
            body.distance(a, b, stretch);
        }
        for &cell in cells {
            body.volume(cell, volume);
        }
        body
    }
}
