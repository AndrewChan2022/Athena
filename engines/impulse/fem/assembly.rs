//! Fixed-topology linear FEM operator for device solvers.
use super::{Boundary, Error, Model};
use crate::math::Csr;

impl Model {
    /// Assemble K + M/dt² in xyz order. Eliminate zero displacement constraints
    /// symmetrically and put identity on their rows. The caller zeros their RHS.
    pub fn implicit_matrix(&self, dt: f64, fixed: &[Boundary]) -> Result<Csr, Error> {
        let inertia = 1. / (dt * dt);
        if !dt.is_finite() || dt <= 0. || !inertia.is_finite() || inertia == 0. {
            return Err(Error::InvalidData);
        }
        let n = 3 * self.nodes.len();
        let mut constrained = vec![false; n];
        for bc in fixed {
            if bc.node >= self.nodes.len() || bc.axis >= 3 || bc.value != 0. {
                return Err(Error::InvalidBoundary);
            }
            constrained[bc.node * 3 + bc.axis] = true;
        }
        let mut entries = Vec::new();
        for (i, &pinned) in constrained.iter().enumerate() {
            let diagonal = if pinned {
                1.
            } else {
                inertia * self.mass[i / 3]
            };
            entries.push((i, i, diagonal));
        }
        let lambda = self.material.lambda;
        let mu = self.material.mu;
        for (cell_id, cell) in self.cells.iter().enumerate() {
            let nodes = cell.nodes();
            let mut block = [[0.; 24]; 24];
            for point in self.samples(cell_id) {
                for (i, &a) in point.gradients[..nodes.len()].iter().enumerate() {
                    for (j, &b) in point.gradients[..nodes.len()].iter().enumerate() {
                        let diagonal = mu * a.dot(b);
                        for r in 0..3 {
                            for c in 0..3 {
                                let mut k = lambda * a[r] * b[c] + mu * a[c] * b[r];
                                if r == c {
                                    k += diagonal;
                                }
                                block[3 * i + r][3 * j + c] += point.volume * k;
                            }
                        }
                    }
                }
            }
            let size = nodes.len() * 3;
            for (i, row) in block[..size].iter().enumerate() {
                let r = nodes[i / 3] * 3 + i % 3;
                if constrained[r] {
                    continue;
                }
                for (j, &value) in row[..size].iter().enumerate() {
                    let c = nodes[j / 3] * 3 + j % 3;
                    if !constrained[c] && value != 0. {
                        entries.push((r, c, value));
                    }
                }
            }
        }
        Ok(Csr::from_triplets(n, entries)?)
    }
}
