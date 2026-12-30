//! Staggered equilibrium and irreversible damage at each quadrature point.
use super::{Boundary, Equilibrium, Error, Model, Newton, element::outer};
use crate::fracture::damage::{History, Law};
use glam::{DMat3, DVec3};

pub struct DamageModel<'a> {
    model: &'a Model,
    law: Law,
    history: Vec<History>,
}

impl<'a> DamageModel<'a> {
    pub fn new(model: &'a Model, law: Law) -> Result<Self, Error> {
        if !law.valid() {
            return Err(Error::InvalidMaterial);
        }
        Ok(Self {
            model,
            law,
            history: vec![History::default(); model.quadrature.len()],
        })
    }

    pub fn history(&self) -> &[History] {
        &self.history
    }

    /// Freeze the degradation throughout each Newton solve, then re-equilibrate
    /// after damage. Only a converged outer step commits its quadrature history.
    pub fn solve(
        &mut self,
        loads: &[DVec3],
        bc: &[Boundary],
        initial: &[DVec3],
        options: Newton,
        max_cycles: usize,
    ) -> Result<Equilibrium, Error> {
        let mut history = self.history.clone();
        let mut u = initial.to_vec();
        let mut change = 0.0_f64;
        for _ in 0..max_cycles {
            let solution = self.model.solve_frozen(loads, bc, &u, options, &history)?;
            change = 0.0;
            for (id, cell) in self.model.cells.iter().enumerate() {
                for (k, q) in self.model.samples(id).iter().enumerate() {
                    let mut f = DMat3::IDENTITY;
                    for (&i, &g) in cell.nodes().iter().zip(&q.gradients) {
                        f += outer(solution.displacement[i], g);
                    }
                    let log_j = f.determinant().ln();
                    let norm = f.x_axis.length_squared()
                        + f.y_axis.length_squared()
                        + f.z_axis.length_squared();
                    let energy = q.volume
                        * (self.model.material.mu * (0.5 * (norm - 3.0) - log_j)
                            + 0.5 * self.model.material.lambda * log_j * log_j);
                    let point = &mut history[self.model.starts[id] + k];
                    let increment = point.advance(self.law, f, energy).ok_or(Error::InvalidData)?;
                    change = change.max(increment);
                }
            }
            if change <= 1e-10 {
                self.history = history;
                return Ok(solution);
            }
            u = solution.displacement;
        }
        Err(Error::NonlinearLimit {
            iterations: max_cycles,
            residual: change,
        })
    }
}
