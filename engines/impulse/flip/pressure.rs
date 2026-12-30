//! Staggered MAC velocities and free-surface incompressible projection.
use super::hierarchy::{Level, VCycle};
use crate::DVec3;
use crate::core::fluid::{Tank, lattice};
use crate::math::{Csr, SolveError, Tolerance, pcg};
use crate::spatial::uniform_grid::Layout;
use glam::IVec3;
use std::sync::Arc;

#[derive(Debug, Default, Copy, Clone)]
pub enum PressureSolver {
    /// Cache the hierarchy for large closed chambers. Keep Jacobi for small or changing masks.
    #[default]
    Auto,
    Jacobi,
    Multigrid,
}

#[derive(Debug, Default)]
pub struct Projection {
    pub multigrid: bool,
    pub reused: bool,
    pub liquid_cells: usize,
    pub iterations: usize,
    pub divergence_before: f64,
    pub divergence_after: f64,
    pub residual: f64,
}

#[derive(Debug)]
pub enum PressureError {
    Solver(SolveError),
    Unconverged {
        iterations: usize,
        residual: f64,
    },
}

impl From<SolveError> for PressureError {
    fn from(value: SolveError) -> Self {
        Self::Solver(value)
    }
}

/// Coordinates address the negative face of each cell for each component.
/// The additional upper face layer closes the tank.
#[derive(Clone)]
pub struct MacGrid {
    pub(super) layout: Layout,
    pub(super) tank: Tank,
    pub(super) h: f64,
    pub(super) velocity: Vec<DVec3>,
    pub(super) liquid: Vec<bool>,
    pressure: Vec<f64>,
    pub solver: PressureSolver,
    hierarchy: Option<(Vec<bool>, Arc<Level>)>,
}

impl MacGrid {
    pub fn new(tank: Tank, h: f64) -> Self {
        let size = lattice(tank.max - tank.min, h);
        let layout = Layout {
            size: IVec3::from_array(size.map(|x| x as i32)),
        };
        let len = layout.index(layout.size) + 1;
        Self {
            layout,
            tank,
            h,
            velocity: vec![DVec3::ZERO; len],
            liquid: vec![false; len],
            pressure: vec![0.0; len],
            solver: PressureSolver::Auto,
            hierarchy: None,
        }
    }

    pub fn dimensions(&self) -> IVec3 {
        self.layout.size
    }

    pub fn set_liquid(&mut self, p: IVec3, liquid: bool) {
        assert!(self.layout.inside(p));
        self.liquid[self.layout.index(p)] = liquid;
    }

    pub fn pressure(&self, p: IVec3) -> f64 {
        assert!(self.layout.inside(p));
        self.pressure[self.layout.index(p)]
    }

    pub fn set_face(&mut self, p: IVec3, a: usize, value: f64) {
        assert!(self.layout.face(p, a) && value.is_finite());
        self.velocity[self.layout.index(p)][a] = value;
    }

    pub fn face(&self, p: IVec3, a: usize) -> f64 {
        assert!(self.layout.face(p, a));
        self.velocity[self.layout.index(p)][a]
    }

    pub(super) fn walls(&mut self) {
        for p in self.layout.cells() {
            for (a, step) in IVec3::AXES.iter().enumerate() {
                if p[a] == 0 {
                    self.velocity[self.layout.index(p)][a] = 0.0;
                }
                if p[a] + 1 == self.layout.size[a] {
                    self.velocity[self.layout.index(p + *step)][a] = 0.0;
                }
            }
        }
    }

    pub fn divergence(&self, p: IVec3) -> f64 {
        assert!(self.layout.inside(p));
        let mut flux = 0.0;
        for (a, step) in IVec3::AXES.iter().enumerate() {
            flux +=
                self.velocity[self.layout.index(p + *step)][a] - self.velocity[self.layout.index(p)][a];
        }
        flux / self.h
    }

    /// Solve only occupied cells. Outside faces have prescribed zero normal
    /// velocity. In-domain air cells have atmospheric (zero gauge) pressure.
    pub fn project(
        &mut self,
        dt: f64,
        density: f64,
        tol: Tolerance,
    ) -> Result<Projection, PressureError> {
        assert!(dt > 0.0 && dt.is_finite() && density > 0.0 && density.is_finite());
        self.walls();
        let layout = self.layout;
        let mut row = vec![usize::MAX; self.liquid.len()];
        let mut cells = Vec::new();
        let mut closed = true;
        for p in layout.cells() {
            let i = layout.index(p);
            if self.liquid[i] {
                row[i] = cells.len();
                cells.push(p);
            } else {
                closed = false;
            }
        }
        self.pressure.fill(0.0);
        let n = cells.len();
        if n == 0 {
            return Ok(Projection::default());
        }
        let mut result = Projection {
            liquid_cells: n,
            ..Projection::default()
        };
        let use_mg = match self.solver {
            PressureSolver::Auto => closed && n >= 4096,
            PressureSolver::Jacobi => false,
            PressureSolver::Multigrid => true,
        };
        let mut rhs = vec![0.0; n];
        for (i, &p) in cells.iter().enumerate() {
            let div = self.divergence(p);
            result.divergence_before = result.divergence_before.max(div.abs());
            if !closed || i != 0 {
                rhs[i] = -density * self.h * self.h * div / dt;
            }
        }
        let assemble = || {
            let mut entries = Vec::with_capacity(7 * n);
            for (i, &p) in cells.iter().enumerate() {
                // A full rectangular tank has one constant pressure null mode.
                // Remove both the reference row and column to keep the matrix SPD.
                if closed && i == 0 {
                    entries.push((0, 0, 1.0));
                    continue;
                }

                let mut diagonal = 0.0;
                for axis in IVec3::AXES {
                    for neighbor in [p - axis, p + axis] {
                        if !layout.inside(neighbor) {
                            continue;
                        }
                        diagonal += 1.0;
                        let j = row[layout.index(neighbor)];
                        if j != usize::MAX && !(closed && j == 0) {
                            entries.push((i, j, -1.0));
                        }
                    }
                }
                entries.push((i, i, diagonal));
            }

            Csr::from_triplets(n, entries)
        };
        let mut x = vec![0.0; n];
        let report = if use_mg {
            result.multigrid = true;
            let root = if let Some((_, root)) =
                self.hierarchy.as_ref().filter(|(mask, _)| mask == &self.liquid)
            {
                result.reused = true;
                root.clone()
            } else {
                let root = Arc::new(Level::build(assemble()?, &cells)?);
                self.hierarchy = Some((self.liquid.clone(), root.clone()));
                root
            };
            pcg(&root.matrix, &mut VCycle::new(root.clone()), &rhs, &mut x, tol)?
        } else {
            let a = assemble()?;
            pcg(&a, &mut a.jacobi()?, &rhs, &mut x, tol)?
        };
        if !report.converged {
            return Err(PressureError::Unconverged {
                iterations: report.iterations,
                residual: report.residual,
            });
        }
        result.iterations = report.iterations;
        result.residual = report.residual;
        for (&p, v) in cells.iter().zip(x) {
            self.pressure[layout.index(p)] = v;
        }
        let scale = dt / (density * self.h);
        for p in layout.cells() {
            let i = layout.index(p);
            for (a, step) in IVec3::AXES.iter().enumerate() {
                if p[a] > 0 {
                    let j = layout.index(p - *step);
                    self.velocity[i][a] -= scale * (self.pressure[i] - self.pressure[j]);
                }
            }
        }
        for p in cells {
            result.divergence_after = result.divergence_after.max(self.divergence(p).abs());
        }
        Ok(result)
    }
}
