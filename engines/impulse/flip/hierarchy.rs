//! Piecewise-constant aggregation for masked MAC pressure matrices.
//! P injects one coarse value into each occupied 2x2x2 aggregate. R = P^T.
//! Galerkin products retain wall, air and reference-row contributions.
use crate::math::{Csr, Operator, Preconditioner, SolveError};
use glam::IVec3;
use std::collections::HashMap;
use std::sync::Arc;

pub(super) struct Level {
    pub matrix: Csr,
    inverse: Vec<f64>,
    parent: Vec<usize>,
    coarse: Option<Box<Level>>,
}

impl Level {
    pub fn build(matrix: Csr, cells: &[IVec3]) -> Result<Self, SolveError> {
        let (offsets, columns, values) = matrix.arrays();
        let mut inverse = Vec::with_capacity(cells.len());
        for i in 0..cells.len() {
            let row = offsets[i]..offsets[i + 1];
            let index = columns[row.clone()]
                .binary_search(&i)
                .map_err(|_| SolveError::NonPositivePreconditioner)?;
            let diagonal = values[row.start + index];
            if diagonal <= 0.0 {
                return Err(SolveError::NonPositivePreconditioner);
            }
            inverse.push(1.0 / diagonal);
        }
        let mut parent = Vec::new();
        let mut coarse = None;
        if cells.len() > 16 {
            let mut ids = HashMap::new();
            let mut positions = Vec::new();
            for &cell in cells {
                let position = cell / 2;
                let id = ids.entry(position).or_insert_with(|| {
                    positions.push(position);
                    positions.len() - 1
                });
                parent.push(*id);
            }
            let mut entries = Vec::with_capacity(values.len());
            for (i, &row) in parent.iter().enumerate() {
                for j in offsets[i]..offsets[i + 1] {
                    entries.push((row, parent[columns[j]], values[j]));
                }
            }
            let next = Csr::from_triplets(positions.len(), entries)?;
            coarse = Some(Box::new(Self::build(next, &positions)?));
        }
        Ok(Self {
            matrix,
            inverse,
            parent,
            coarse,
        })
    }

    fn smooth(&self, rows: impl Iterator<Item = usize>, rhs: &[f64], x: &mut [f64]) {
        let (offsets, columns, values) = self.matrix.arrays();
        for i in rows {
            let mut residual = rhs[i];
            for j in offsets[i]..offsets[i + 1] {
                residual -= values[j] * x[columns[j]];
            }
            x[i] += residual * self.inverse[i];
        }
    }

    fn cycle(&self, rhs: &[f64], x: &mut [f64], work: &mut [f64]) {
        x.fill(0.0);
        let n = rhs.len();
        self.smooth(0..n, rhs, x);
        if let Some(next) = &self.coarse {
            let m = next.matrix.dimension();
            let (ax, rest) = work.split_at_mut(n);
            let (b, rest) = rest.split_at_mut(m);
            let (correction, rest) = rest.split_at_mut(m);
            b.fill(0.0);
            self.matrix.apply(x, ax);
            for (i, &row) in self.parent.iter().enumerate() {
                b[row] += rhs[i] - ax[i];
            }
            next.cycle(b, correction, rest);
            for (i, &row) in self.parent.iter().enumerate() {
                x[i] += correction[row];
            }
        } else {
            // Fixed sweep count keeps the PCG preconditioner linear and symmetric.
            for _ in 0..8 {
                self.smooth((0..n).rev(), rhs, x);
                self.smooth(0..n, rhs, x);
            }
        }
        self.smooth((0..n).rev(), rhs, x);
    }

    fn workspace(&self) -> usize {
        self.coarse
            .as_ref()
            .map_or(0, |next| self.matrix.dimension() + 2 * next.matrix.dimension() + next.workspace())
    }
}

pub(super) struct VCycle {
    root: Arc<Level>,
    work: Vec<f64>,
}

impl VCycle {
    pub fn new(root: Arc<Level>) -> Self {
        Self {
            work: vec![0.0; root.workspace()],
            root,
        }
    }
}

impl Preconditioner for VCycle {
    fn apply_inverse(&mut self, rhs: &[f64], x: &mut [f64]) {
        self.root.cycle(rhs, x, &mut self.work);
    }
}
