//! Compressible neo-Hookean solids in a total Lagrangian formulation.
//! The static Newton solve assumes a positive definite constrained tangent.
use super::{Boundary, Error, Model, element::outer};
use crate::fracture::damage::History;
use crate::math::{Operator, Preconditioner, Tolerance, pcg};
use glam::{DMat3, DVec3};

#[derive(Clone, Copy)]
pub struct Newton {
    /// Force residual relative to the initial free residual, absolute in N.
    pub equilibrium: Tolerance,
    pub linear: Tolerance,
    pub backtracks: usize,
}

impl Default for Newton {
    fn default() -> Self {
        Self {
            equilibrium: Tolerance {
                relative: 1e-7,
                absolute: 1e-10,
                max_iterations: 24,
            },
            linear: Tolerance {
                relative: 1e-6,
                absolute: 1e-13,
                max_iterations: 2000,
            },
            backtracks: 16,
        }
    }
}

pub struct FiniteState {
    pub energy: f64,
    pub internal: Vec<DVec3>,
    pub min_j: f64,
    /// Current-volume averaged Cauchy stress per element in Pa.
    pub stress: Vec<DMat3>,
}

impl FiniteState {
    pub fn von_mises(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(self.stress.len());
        for s in &self.stress {
            let mean = (s.x_axis.x + s.y_axis.y + s.z_axis.z) / 3.0;
            let dev = *s - DMat3::IDENTITY * mean;
            values.push((1.5 * dev.to_cols_array().iter().map(|v| v * v).sum::<f64>()).sqrt());
        }
        values
    }
}

pub struct Equilibrium {
    pub displacement: Vec<DVec3>,
    pub reactions: Vec<DVec3>,
    pub state: FiniteState,
    pub residuals: Vec<f64>,
    pub linear_iterations: Vec<usize>,
    pub backtracks: usize,
}

// Store only the upper triangle of 3x3 blocks. Duplicate contributions
// from adjacent elements accumulate in the same row.
struct Tangent {
    rows: Vec<Vec<(usize, DMat3)>>,
    diagonal: Vec<DMat3>,
}

impl Tangent {
    fn new(n: usize) -> Self {
        Self {
            rows: vec![Vec::new(); n],
            diagonal: vec![DMat3::ZERO; n],
        }
    }

    fn add(&mut self, i: usize, j: usize, block: DMat3) {
        if i == j {
            self.diagonal[i] += block;
            return;
        }
        let (row, col, value) = if i < j {
            (i, j, block)
        } else {
            (j, i, block.transpose())
        };
        for (id, entry) in &mut self.rows[row] {
            if *id == col {
                *entry += value;
                return;
            }
        }
        self.rows[row].push((col, value));
    }

    fn constrain(&mut self, free: &[DVec3]) -> BlockInverse {
        let mut inverse = Vec::with_capacity(free.len());
        for (i, row) in self.rows.iter_mut().enumerate() {
            let a = DMat3::from_diagonal(free[i]);
            let d = a * self.diagonal[i] * a + DMat3::from_diagonal(DVec3::ONE - free[i]);
            self.diagonal[i] = d;
            inverse.push(d.inverse());
            for (j, block) in row {
                *block = a * *block * DMat3::from_diagonal(free[*j]);
            }
        }
        BlockInverse(inverse)
    }
}

struct BlockInverse(Vec<DMat3>);

impl Preconditioner for BlockInverse {
    fn apply_inverse(&mut self, r: &[f64], z: &mut [f64]) {
        for (i, block) in self.0.iter().enumerate() {
            let v = *block * DVec3::from_slice(&r[3 * i..]);
            z[3 * i..3 * i + 3].copy_from_slice(&v.to_array());
        }
    }
}

impl Operator for Tangent {
    fn dimension(&self) -> usize {
        self.rows.len() * 3
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for (i, row) in self.rows.iter().enumerate() {
            let xi = DVec3::from_slice(&x[3 * i..]);
            let mut sum = self.diagonal[i] * xi;
            for &(j, block) in row {
                sum += block * DVec3::from_slice(&x[3 * j..]);
                let other = block.transpose() * xi;
                for k in 0..3 {
                    y[3 * j + k] += other[k];
                }
            }
            for k in 0..3 {
                y[3 * i + k] += sum[k];
            }
        }
    }
}

impl Model {
    pub fn finite_state(&self, u: &[DVec3]) -> Result<FiniteState, Error> {
        self.assemble(u, None, &[])
    }

    fn assemble(
        &self,
        u: &[DVec3],
        mut tangent: Option<&mut Tangent>,
        history: &[History],
    ) -> Result<FiniteState, Error> {
        if !self.valid(u) {
            return Err(Error::InvalidData);
        }
        let mut result = FiniteState {
            energy: 0.0,
            internal: vec![DVec3::ZERO; u.len()],
            min_j: f64::INFINITY,
            stress: Vec::with_capacity(self.cells.len()),
        };
        for (id, cell) in self.cells.iter().enumerate() {
            let nodes = cell.nodes();
            let mut blocks = [[DMat3::ZERO; 8]; 8];
            let mut current_volume = 0.0;
            let mut stress = DMat3::ZERO;
            for (k, q) in self.samples(id).iter().enumerate() {
                let scale = history.get(self.starts[id] + k).map_or(1.0, |h| 1.0 - h.damage);
                let mu = scale * self.material.mu;
                let lambda = scale * self.material.lambda;
                let mut f = DMat3::IDENTITY;
                for (&i, &g) in nodes.iter().zip(&q.gradients) {
                    f += outer(u[i], g);
                }
                let j = f.determinant();
                if !j.is_finite() || j <= 0.0 {
                    return Err(Error::Inverted(id));
                }
                result.min_j = result.min_j.min(j);
                let log_j = j.ln();
                let b = f.inverse().transpose();
                let coeff = lambda * log_j - mu;
                let p = mu * f + coeff * b;
                let invariant =
                    f.x_axis.length_squared() + f.y_axis.length_squared() + f.z_axis.length_squared();
                result.energy += q.volume
                    * (0.5 * mu * (invariant - 3.0) - mu * log_j + 0.5 * lambda * log_j * log_j);
                current_volume += q.volume * j;
                stress += q.volume * p * f.transpose();
                for (&i, &g) in nodes.iter().zip(&q.gradients) {
                    result.internal[i] += q.volume * (p * g);
                }
                if tangent.is_some() {
                    // dP[H] = mu H + lambda (B:H) B - coeff B H^T B, B = F^-T.
                    let h = q.gradients.map(|g| b * g);
                    for a in 0..nodes.len() {
                        for c in a..nodes.len() {
                            let dot = q.gradients[a].dot(q.gradients[c]);
                            let block = DMat3::IDENTITY * (mu * dot) + lambda * outer(h[a], h[c])
                                - coeff * outer(h[c], h[a]);
                            blocks[a][c] += block * q.volume;
                        }
                    }
                }
            }
            if let Some(k) = tangent.as_deref_mut() {
                for (a, &i) in nodes.iter().enumerate() {
                    for (c, &j) in nodes.iter().enumerate().skip(a) {
                        k.add(i, j, blocks[a][c]);
                    }
                }
            }
            result.stress.push(stress * current_volume.recip());
        }
        if !result.energy.is_finite()
            || !self.valid(&result.internal)
            || result.stress.iter().any(|s| !s.is_finite())
        {
            return Err(Error::InvalidData);
        }
        Ok(result)
    }

    /// Solve for dead nodal forces. Supply the previous converged solution as
    /// initial guess for load continuation. Inputs remain unchanged on failure.
    pub fn solve_nonlinear(
        &self,
        loads: &[DVec3],
        bc: &[Boundary],
        initial: &[DVec3],
        options: Newton,
    ) -> Result<Equilibrium, Error> {
        self.solve_frozen(loads, bc, initial, options, &[])
    }

    pub(super) fn solve_frozen(
        &self,
        loads: &[DVec3],
        bc: &[Boundary],
        initial: &[DVec3],
        options: Newton,
        history: &[History],
    ) -> Result<Equilibrium, Error> {
        let tol = options.equilibrium;
        if !self.valid(loads)
            || !self.valid(initial)
            || !tol.relative.is_finite()
            || !tol.absolute.is_finite()
            || tol.relative < 0.0
            || tol.absolute < 0.0
        {
            return Err(Error::InvalidData);
        }
        let n = self.nodes.len();
        let mut u = initial.to_vec();
        let mut free = vec![DVec3::ONE; n];
        for b in bc {
            if b.node >= n
                || b.axis >= 3
                || !b.value.is_finite()
                || (free[b.node][b.axis] == 0.0 && u[b.node][b.axis] != b.value)
            {
                return Err(Error::InvalidBoundary);
            }
            free[b.node][b.axis] = 0.0;
            u[b.node][b.axis] = b.value;
        }
        self.check_support(bc)?;
        let mut residuals = Vec::new();
        let mut linear_iterations = Vec::new();
        let mut backtracks = 0;
        let residual = |state: &FiniteState| {
            let mut sum = 0.0;
            for i in 0..n {
                sum += ((loads[i] - state.internal[i]) * free[i]).length_squared();
            }
            sum.sqrt()
        };
        let mut state = self.assemble(&u, None, history)?;
        let target = tol.absolute.max(tol.relative * residual(&state));
        for iteration in 0..=tol.max_iterations {
            let norm = residual(&state);
            if !norm.is_finite() || !target.is_finite() {
                return Err(Error::InvalidData);
            }
            residuals.push(norm);
            if norm <= target {
                let mut reactions = vec![DVec3::ZERO; n];
                for i in 0..n {
                    reactions[i] = (state.internal[i] - loads[i]) * (DVec3::ONE - free[i]);
                }
                return Ok(Equilibrium {
                    displacement: u,
                    reactions,
                    state,
                    residuals,
                    linear_iterations,
                    backtracks,
                });
            }
            if iteration == tol.max_iterations {
                return Err(Error::NonlinearLimit {
                    iterations: iteration,
                    residual: norm,
                });
            }
            let mut k = Tangent::new(n);
            self.assemble(&u, Some(&mut k), history)?;
            let mut inverse = k.constrain(&free);
            let mut rhs = Vec::with_capacity(3 * n);
            for i in 0..n {
                rhs.extend_from_slice(&((loads[i] - state.internal[i]) * free[i]).to_array());
            }
            let mut du = vec![0.0; 3 * n];
            let report = pcg(&k, &mut inverse, &rhs, &mut du, options.linear)?;
            if !report.converged {
                return Err(Error::Unconverged {
                    iterations: report.iterations,
                    residual: report.residual,
                });
            }
            linear_iterations.push(report.iterations);
            let mut scale = 1.0;
            let mut trial = u.clone();
            let mut accepted = false;
            for cut in 0..=options.backtracks {
                for i in 0..n {
                    trial[i] = u[i] + scale * DVec3::from_slice(&du[3 * i..]) * free[i];
                }
                if let Ok(next) = self.assemble(&trial, None, history)
                    && residual(&next) <= norm * (1.0 - 1e-4 * scale)
                {
                    state = next;
                    u = trial;
                    backtracks += cut;
                    accepted = true;
                    break;
                }
                scale *= 0.5;
            }
            if !accepted {
                return Err(Error::LineSearch);
            }
        }
        unreachable!()
    }
}
