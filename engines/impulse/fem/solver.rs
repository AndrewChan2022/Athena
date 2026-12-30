use super::{Error, Model};
use crate::math::{Operator, Preconditioner, Report, Tolerance, pcg};
use glam::DVec3;
use std::collections::HashMap;

/// Prescribed displacement on a Cartesian axis (0 = x, 1 = y, 2 = z).
#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub node: usize,
    pub axis: usize,
    pub value: f64,
}

impl Boundary {
    pub fn fixed(node: usize) -> [Self; 3] {
        [0, 1, 2].map(|axis| Self {
            node,
            axis,
            value: 0.0,
        })
    }
}

pub struct Solution {
    pub displacement: Vec<DVec3>,
    /// K u - f including inertial terms in a dynamic solve.
    pub reactions: Vec<DVec3>,
    pub report: Report,
}

pub struct State {
    pub displacement: Vec<DVec3>,
    pub velocity: Vec<DVec3>,
}

impl State {
    pub fn rest(model: &Model) -> Self {
        Self {
            displacement: vec![DVec3::ZERO; model.nodes.len()],
            velocity: vec![DVec3::ZERO; model.nodes.len()],
        }
    }
}

fn vector(values: &[f64], i: usize) -> DVec3 {
    DVec3::from_slice(&values[3 * i..3 * i + 3])
}

fn flatten(field: &[DVec3]) -> Vec<f64> {
    field.iter().flat_map(|p| p.to_array()).collect()
}

struct System<'a> {
    model: &'a Model,
    active: Vec<DVec3>,
    inertia: f64,
}

impl System<'_> {
    // Accumulate each sample's stress times the test function gradient.
    fn multiply(&self, x: &[f64], y: &mut [f64], eliminate: bool) {
        y.fill(0.0);
        for (id, cell) in self.model.cells.iter().enumerate() {
            let nodes = cell.nodes();
            let mut local = [DVec3::ZERO; 8];
            for (i, &node) in nodes.iter().enumerate() {
                local[i] = vector(x, node);
                if eliminate {
                    local[i] *= self.active[node];
                }
            }
            for p in self.model.samples(id) {
                let stress = self.model.material.stress(p.strain(&local[..nodes.len()])) * p.volume;
                for (&node, &grad) in nodes.iter().zip(&p.gradients) {
                    let force = stress * grad;
                    for a in 0..3 {
                        y[node * 3 + a] += force[a];
                    }
                }
            }
        }
        for (i, &mass) in self.model.mass.iter().enumerate() {
            for a in 0..3 {
                let j = 3 * i + a;
                if eliminate && self.active[i][a] == 0.0 {
                    y[j] = x[j];
                } else {
                    y[j] += self.inertia * mass * x[j];
                }
            }
        }
    }
}

impl Operator for System<'_> {
    fn dimension(&self) -> usize {
        3 * self.active.len()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) {
        self.multiply(x, y, true);
    }
}

struct Diagonal(Vec<f64>);

impl Preconditioner for Diagonal {
    fn apply_inverse(&mut self, r: &[f64], z: &mut [f64]) {
        for i in 0..r.len() {
            z[i] = r[i] * self.0[i];
        }
    }
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

impl Model {
    /// Check all six rigid modes on each disconnected component. The
    /// displacement of an infinitesimal rotation is omega cross position.
    pub(super) fn check_support(&self, bc: &[Boundary]) -> Result<(), Error> {
        let mut parent: Vec<_> = (0..self.nodes.len()).collect();
        for cell in &self.cells {
            let nodes = cell.nodes();
            let first = root(&mut parent, nodes[0]);
            for &node in &nodes[1..] {
                let other = root(&mut parent, node);
                parent[other] = first;
            }
        }
        let mut bases: HashMap<usize, Vec<[f64; 6]>> = HashMap::new();
        for b in bc {
            let group = root(&mut parent, b.node);
            let basis = bases.entry(group).or_default();
            if basis.len() == 6 {
                continue;
            }
            let offset = self.nodes[b.node] - self.nodes[group];
            let torque = offset.cross(DVec3::AXES[b.axis]);
            let mut row = [0.0; 6];
            row[b.axis] = 1.0;
            row[3..].copy_from_slice(&torque.to_array());
            for direction in basis.iter() {
                let projection: f64 = row.iter().zip(direction).map(|(a, b)| a * b).sum();
                for i in 0..6 {
                    row[i] -= projection * direction[i];
                }
            }
            let norm = row.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-10 {
                basis.push(row.map(|x| x / norm));
            }
        }
        for (i, &p) in parent.iter().enumerate() {
            if i == p && bases.get(&p).is_none_or(|b| b.len() < 6) {
                return Err(Error::Underconstrained);
            }
        }
        Ok(())
    }

    pub fn solve_static(
        &self,
        loads: &[DVec3],
        bc: &[Boundary],
        tolerance: Tolerance,
    ) -> Result<Solution, Error> {
        self.solve(loads, bc, tolerance, 0.0, None)
    }

    /// Backward Euler with lumped mass. The state changes only after a successful solve.
    pub fn step_implicit(
        &self,
        state: &mut State,
        loads: &[DVec3],
        bc: &[Boundary],
        dt: f64,
        tolerance: Tolerance,
    ) -> Result<Solution, Error> {
        if !dt.is_finite()
            || dt <= 0.0
            || !self.valid(&state.displacement)
            || !self.valid(&state.velocity)
            || !self.valid(loads)
        {
            return Err(Error::InvalidData);
        }
        let inertia = 1.0 / (dt * dt);
        let mut rhs = loads.to_vec();
        for (i, f) in rhs.iter_mut().enumerate() {
            *f += (state.displacement[i] + dt * state.velocity[i]) * (self.mass[i] * inertia);
        }
        let solution = self.solve(&rhs, bc, tolerance, inertia, Some(&state.displacement))?;
        for (i, &u) in solution.displacement.iter().enumerate() {
            state.velocity[i] = (u - state.displacement[i]) / dt;
            state.displacement[i] = u;
        }
        Ok(solution)
    }

    fn solve(
        &self,
        loads: &[DVec3],
        bc: &[Boundary],
        tolerance: Tolerance,
        inertia: f64,
        guess: Option<&[DVec3]>,
    ) -> Result<Solution, Error> {
        if !self.valid(loads) || !inertia.is_finite() {
            return Err(Error::InvalidData);
        }
        let n = self.nodes.len();
        let mut system = System {
            model: self,
            active: vec![DVec3::ONE; n],
            inertia,
        };
        let mut fixed = vec![0.0; 3 * n];
        for b in bc {
            if b.node >= n || b.axis >= 3 || !b.value.is_finite() {
                return Err(Error::InvalidBoundary);
            }
            let i = 3 * b.node + b.axis;
            if system.active[b.node][b.axis] == 0.0 && fixed[i] != b.value {
                return Err(Error::InvalidBoundary);
            }
            system.active[b.node][b.axis] = 0.0;
            fixed[i] = b.value;
        }
        if inertia == 0.0 {
            self.check_support(bc)?;
        }
        let mut rhs = vec![0.0; 3 * n];
        system.multiply(&fixed, &mut rhs, false);
        let mut x = vec![0.0; 3 * n];
        let mut inverse = vec![1.0; 3 * n];
        for i in 0..n {
            for a in 0..3 {
                let j = 3 * i + a;
                if system.active[i][a] == 0.0 {
                    rhs[j] = 0.0;
                } else {
                    rhs[j] = loads[i][a] - rhs[j];
                    inverse[j] = (self.diagonal[i][a] + inertia * self.mass[i]).recip();
                    if let Some(u) = guess {
                        x[j] = u[i][a];
                    }
                }
            }
        }
        let report = pcg(&system, &mut Diagonal(inverse), &rhs, &mut x, tolerance)?;
        if !report.converged {
            return Err(Error::Unconverged {
                iterations: report.iterations,
                residual: report.residual,
            });
        }
        for (value, offset) in x.iter_mut().zip(fixed) {
            *value += offset;
        }
        system.multiply(&x, &mut rhs, false);
        let displacement = (0..n).map(|i| vector(&x, i)).collect();
        let reactions = (0..n).map(|i| vector(&rhs, i) - loads[i]).collect();
        Ok(Solution {
            displacement,
            reactions,
            report,
        })
    }

    pub fn internal_forces(&self, u: &[DVec3]) -> Result<Vec<DVec3>, Error> {
        if !self.valid(u) {
            return Err(Error::InvalidData);
        }
        let system = System {
            model: self,
            active: vec![DVec3::ONE; self.nodes.len()],
            inertia: 0.0,
        };
        let mut out = vec![0.0; 3 * u.len()];
        system.multiply(&flatten(u), &mut out, false);
        Ok((0..u.len()).map(|i| vector(&out, i)).collect())
    }
}
