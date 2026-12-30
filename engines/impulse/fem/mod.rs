//! Linear and finite-strain solids in SI units. Tet4 and trilinear Hex8.
mod assembly;
mod damage;
pub use damage::DamageModel;
mod element;
mod nonlinear;
mod solver;
use crate::math::SolveError;
pub use element::Element;
use element::Point;
use glam::{DMat3, DVec3};
pub use nonlinear::{Equilibrium, FiniteState, Newton};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    InvalidMaterial,
    InvalidConnectivity(usize),
    InvalidJacobian(usize),
    UnusedNode(usize),
    InvalidData,
    Inverted(usize),
    LineSearch,
    NonlinearLimit {
        iterations: usize,
        residual: f64,
    },
    InvalidBoundary,
    Underconstrained,
    Breakdown(SolveError),
    Unconverged {
        iterations: usize,
        residual: f64,
    },
}

impl From<SolveError> for Error {
    fn from(error: SolveError) -> Self {
        Self::Breakdown(error)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Elastic {
    pub young: f64,
    pub poisson: f64,
    pub density: f64,
}

#[derive(Clone, Copy)]
struct Lame {
    lambda: f64,
    mu: f64,
}

impl Elastic {
    fn constants(self) -> Result<Lame, Error> {
        if !self.density.is_finite()
            || self.density <= 0.0
            || !self.young.is_finite()
            || self.young <= 0.0
            || !(self.poisson > -1.0 && self.poisson < 0.5)
        {
            return Err(Error::InvalidMaterial);
        }
        let mu = self.young / (2.0 * (1.0 + self.poisson));
        let lambda = 2.0 * mu * self.poisson / (1.0 - 2.0 * self.poisson);
        if !mu.is_finite() || !lambda.is_finite() {
            return Err(Error::InvalidMaterial);
        }
        Ok(Lame {
            lambda,
            mu,
        })
    }
}

impl Lame {
    fn stress(self, strain: DMat3) -> DMat3 {
        let trace = strain.x_axis.x + strain.y_axis.y + strain.z_axis.z;
        strain * (2.0 * self.mu) + DMat3::IDENTITY * (self.lambda * trace)
    }
}

pub struct Model {
    nodes: Vec<DVec3>,
    cells: Vec<Element>,
    quadrature: Vec<Point>,
    starts: Vec<usize>,
    mass: Vec<f64>,
    diagonal: Vec<DVec3>,
    material: Lame,
}

#[derive(Debug)]
pub struct Response {
    pub strain: DMat3,
    pub stress: DMat3,
    pub von_mises: f64,
}

impl Model {
    pub fn new(nodes: Vec<DVec3>, cells: Vec<Element>, material: Elastic) -> Result<Self, Error> {
        if nodes.is_empty() || cells.is_empty() || !nodes.iter().all(|p| p.is_finite()) {
            return Err(Error::InvalidData);
        }
        let constants = material.constants()?;
        let mut mass = vec![0.0; nodes.len()];
        let mut diagonal = vec![DVec3::ZERO; nodes.len()];
        let mut quadrature = Vec::new();
        let mut starts = vec![0];
        for (id, &cell) in cells.iter().enumerate() {
            element::integrate(id, cell, &nodes, &mut mass, material.density, &mut quadrature)?;
            for point in &quadrature[starts[id]..] {
                for (&node, &g) in cell.nodes().iter().zip(&point.gradients) {
                    let normal = (constants.lambda + constants.mu) * g * g;
                    diagonal[node] += (normal + constants.mu * g.length_squared()) * point.volume;
                }
            }
            starts.push(quadrature.len());
        }
        for (i, &m) in mass.iter().enumerate() {
            if !m.is_finite() || m <= 0.0 {
                return Err(Error::UnusedNode(i));
            }
        }
        Ok(Self {
            nodes,
            cells,
            quadrature,
            starts,
            mass,
            diagonal,
            material: constants,
        })
    }

    pub fn nodes(&self) -> &[DVec3] {
        &self.nodes
    }

    pub fn cells(&self) -> &[Element] {
        &self.cells
    }

    pub fn masses(&self) -> &[f64] {
        &self.mass
    }

    pub fn volume(&self) -> f64 {
        self.quadrature.iter().map(|p| p.volume).sum()
    }

    fn samples(&self, id: usize) -> &[Point] {
        &self.quadrature[self.starts[id]..self.starts[id + 1]]
    }

    fn valid(&self, field: &[DVec3]) -> bool {
        field.len() == self.nodes.len() && field.iter().all(|v| v.is_finite())
    }

    /// Return volume-averaged strain, stress and von Mises equivalent stress per element.
    pub fn response(&self, u: &[DVec3]) -> Result<Vec<Response>, Error> {
        if !self.valid(u) {
            return Err(Error::InvalidData);
        }
        let mut results = Vec::with_capacity(self.cells.len());
        for (id, cell) in self.cells.iter().enumerate() {
            let mut local = [DVec3::ZERO; 8];
            for (i, &node) in cell.nodes().iter().enumerate() {
                local[i] = u[node];
            }
            let mut sum = DMat3::ZERO;
            let mut volume = 0.0;
            for point in self.samples(id) {
                sum += point.strain(&local[..cell.nodes().len()]) * point.volume;
                volume += point.volume;
            }
            let strain = sum * volume.recip();
            let stress = self.material.stress(strain);
            let mean = (stress.x_axis.x + stress.y_axis.y + stress.z_axis.z) / 3.0;
            let dev = stress - DMat3::IDENTITY * mean;
            let von_mises = (1.5 * dev.to_cols_array().iter().map(|v| v * v).sum::<f64>()).sqrt();
            results.push(Response {
                strain,
                stress,
                von_mises,
            });
        }
        Ok(results)
    }
}

pub use solver::{Boundary, Solution, State};
