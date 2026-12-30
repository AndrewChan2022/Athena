//! Quadratic B-spline particle transfers, staggered pressure projection and RK2 advection.
mod hierarchy;
mod mapped;
mod pressure;
pub use mapped::MappedSurface;
mod surface;
use crate::core::fluid::{Marker, Tank};
use crate::spatial::uniform_grid::Layout;
use crate::{DVec3, linear::Tolerance};
use glam::{DMat3, IVec3};
pub use pressure::{MacGrid, PressureError, PressureSolver, Projection};
pub use surface::Surface;

#[derive(Clone, Copy, Debug)]
pub enum Transfer {
    Pic,
    /// Fraction of FLIP velocity change. Zero gives PIC, one gives pure FLIP.
    Flip(f64),
    Apic,
}

pub struct Flip {
    pub grid: MacGrid,
    pub particles: Vec<Marker>,
    pub transfer: Transfer,
    pub gravity: DVec3,
    pub tolerance: Tolerance,
    density: f64,
    weights: Vec<DVec3>,
    previous: Vec<DVec3>,
}

#[derive(Debug)]
pub struct FlipReport {
    pub projection: Projection,
    /// Largest marker travel in grid cells during this tick.
    pub courant: f64,
}

fn stencil(layout: Layout, p: DVec3, a: usize, mut visit: impl FnMut(usize, DVec3, f64)) {
    let offset = (DVec3::ONE - DVec3::AXES[a]) * 0.5;
    let shifted = p - offset;
    let base = (shifted - 0.5).floor().as_ivec3();
    let t = shifted - base.as_dvec3();
    let w = [0.5 * (1.5 - t) * (1.5 - t), 0.75 - (t - 1.0) * (t - 1.0), 0.5 * (t - 0.5) * (t - 0.5)];
    let upper = layout.size - IVec3::ONE + IVec3::AXES[a];
    for k in 0..3 {
        for j in 0..3 {
            for i in 0..3 {
                let raw = base + IVec3::new(i as i32, j as i32, k as i32);
                let index = layout.index(raw.clamp(IVec3::ZERO, upper));
                let weight = w[i].x * w[j].y * w[k].z;
                visit(index, raw.as_dvec3() - shifted, weight);
            }
        }
    }
}

impl Flip {
    pub fn new(tank: Tank, h: f64, density: f64, transfer: Transfer) -> Self {
        assert!(density > 0.0 && density.is_finite());
        let grid = MacGrid::new(tank, h);
        let n = grid.velocity.len();
        Self {
            grid,
            particles: Vec::new(),
            transfer,
            gravity: crate::GRAVITY,
            tolerance: Tolerance::default(),
            density,
            weights: vec![DVec3::ZERO; n],
            previous: vec![DVec3::ZERO; n],
        }
    }

    pub fn particle_to_grid(&mut self) {
        let grid = &mut self.grid;
        grid.liquid.fill(false);
        grid.velocity.fill(DVec3::ZERO);
        self.weights.fill(DVec3::ZERO);
        for marker in &self.particles {
            let p = (marker.position - grid.tank.min) / grid.h;
            assert!(p.is_finite() && marker.velocity.is_finite() && marker.affine.is_finite());
            assert!(grid.layout.inside(p.floor().as_ivec3()), "marker outside tank");
            grid.set_liquid(p.floor().as_ivec3(), true);
            for a in 0..3 {
                stencil(grid.layout, p, a, |i, delta, w| {
                    let mut speed = marker.velocity[a];
                    if matches!(self.transfer, Transfer::Apic) {
                        speed += (marker.affine * delta)[a] * grid.h;
                    }
                    grid.velocity[i][a] += w * speed;
                    self.weights[i][a] += w;
                });
            }
        }
        for (velocity, weight) in grid.velocity.iter_mut().zip(&self.weights) {
            for a in 0..3 {
                if weight[a] > 0.0 {
                    velocity[a] /= weight[a];
                }
            }
        }
        // Save before enforcing wall velocities so FLIP sees wall impulses.
        self.previous.copy_from_slice(&grid.velocity);
        grid.walls();
    }

    fn sample(&self, position: DVec3, gradient: bool) -> (DVec3, DVec3, DMat3) {
        let grid = &self.grid;
        let p = (position - grid.tank.min) / grid.h;
        let mut velocity = DVec3::ZERO;
        let mut change = DVec3::ZERO;
        let mut rows = [DVec3::ZERO; 3];
        for a in 0..3 {
            stencil(grid.layout, p, a, |i, delta, w| {
                let value = grid.velocity[i][a];
                velocity[a] += w * value;
                change[a] += w * (value - self.previous[i][a]);
                if gradient {
                    // Quadratic B-spline second moment is h^2 / 4.
                    rows[a] += delta * (w * value * 4.0 / grid.h);
                }
            });
        }
        let affine = DMat3::from_cols(rows[0], rows[1], rows[2]).transpose();
        (velocity, change, affine)
    }

    pub fn step(&mut self, dt: f64) -> Result<FlipReport, PressureError> {
        assert!(dt.is_finite() && dt > 0.0 && self.gravity.is_finite());
        if let Transfer::Flip(blend) = self.transfer {
            assert!((0.0..=1.0).contains(&blend));
        }
        self.particle_to_grid();
        for (v, weight) in self.grid.velocity.iter_mut().zip(&self.weights) {
            for a in 0..3 {
                if weight[a] > 0.0 {
                    v[a] += dt * self.gravity[a];
                }
            }
        }
        let projection = self.grid.project(dt, self.density, self.tolerance)?;
        let mut courant = 0.0f64;
        for i in 0..self.particles.len() {
            let old = self.particles[i];
            let (pic, delta, affine) =
                self.sample(old.position, matches!(self.transfer, Transfer::Apic));
            let midpoint = (old.position + 0.5 * dt * pic).clamp(self.grid.tank.min, self.grid.tank.max);
            let advect = self.sample(midpoint, false).0;
            let p = &mut self.particles[i];
            p.velocity = match self.transfer {
                Transfer::Flip(blend) => pic.lerp(old.velocity + delta, blend),
                _ => pic,
            };
            p.affine = affine;
            p.position += dt * advect;
            self.grid.tank.contain(p, 0.01 * self.grid.h);
            courant = courant.max(advect.length() * dt / self.grid.h);
        }
        Ok(FlipReport {
            projection,
            courant,
        })
    }
}
