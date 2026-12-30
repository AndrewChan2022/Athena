//! Cubic spline SPH with a Tait equation of state or two DFSPH pressure projections.
//! Density ratios and gradients are normalized by rest density.
use crate::core::fluid::{Marker, Tank, lattice};
use crate::{DVec3, coupling::Solid, spatial::SpatialHash};

#[derive(Debug, Clone, Copy)]
pub enum Pressure {
    WeaklyCompressible {
        sound_speed: f64,
    },
    Dfsph {
        iterations: usize,
        tolerance: f64,
    },
}

impl Default for Pressure {
    fn default() -> Self {
        Self::Dfsph {
            iterations: 30,
            tolerance: 0.001,
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SphReport {
    /// Net impulse on coupled sphere boundaries during this substep, in N s.
    pub sphere_impulse: DVec3,
    pub density_converged: bool,
    pub divergence_converged: bool,
    pub pairs: usize,
    pub density_iterations: usize,
    pub divergence_iterations: usize,
    pub predicted_compression: f64,
    pub corrected_compression: f64,
    pub compression_rate_before: f64,
    pub compression_rate_after: f64,
    pub max_speed: f64,
}

struct Pair {
    i: usize,
    j: usize,
    gradient: DVec3,
    weight: f64,
}

struct Boundary {
    i: usize,
    solid: Option<usize>,
    gradient: DVec3,
}

#[derive(Default)]
struct Neighborhood {
    pairs: Vec<Pair>,
    boundaries: Vec<Boundary>,
    density: Vec<f64>,
    denominator: Vec<f64>,
}

/// Unnormalized cubic spline and its radial derivative divided by distance.
pub(crate) fn kernel(delta: DVec3, h: f64) -> (f64, DVec3) {
    let q = delta.length() / h;
    if q >= 2.0 {
        return (0.0, DVec3::ZERO);
    }
    if q < 1.0 {
        let w = 1.0 - 1.5 * q * q + 0.75 * q * q * q;
        return (w, delta * ((-3.0 + 2.25 * q) / (h * h)));
    }
    (0.25 * (2.0 - q).powi(3), delta * (-0.75 * (2.0 - q).powi(2) / (q * h * h)))
}

pub(crate) fn normalization(spacing: f64, h: f64) -> f64 {
    let mut sum = 0.0;
    for z in -2..=2 {
        for y in -2..=2 {
            for x in -2..=2 {
                let cell = DVec3::new(x as f64, y as f64, z as f64);
                sum += kernel(cell * spacing, h).0;
            }
        }
    }
    sum.recip()
}

pub(crate) fn tait(rho: f64, sound_speed: f64) -> f64 {
    sound_speed.powi(2) * (rho.powi(7) - 1.0).max(0.0) / (7.0 * rho * rho)
}

pub struct Sph {
    tank: Tank,
    spacing: f64,
    h: f64,
    scale: f64,
    mass: f64,
    method: Pressure,
    pub particles: Vec<Marker>,
    /// Kinematic viscosity in m^2/s.
    pub viscosity: f64,
    search: SpatialHash,
    walls: Vec<DVec3>,
    wall_index: SpatialHash,
    graph: Neighborhood,
}

impl Sph {
    pub fn new(tank: Tank, spacing: f64, rest_density: f64, method: Pressure) -> Self {
        assert!(rest_density > 0.0 && rest_density.is_finite());
        match method {
            Pressure::WeaklyCompressible {
                sound_speed,
            } => {
                assert!(sound_speed > 0.0 && sound_speed.is_finite());
            }
            Pressure::Dfsph {
                iterations,
                tolerance,
            } => {
                assert!(iterations > 0 && tolerance > 0.0 && tolerance.is_finite());
            }
        }
        let [nx, ny, nz] = lattice(tank.max - tank.min, spacing).map(|v| v as i32);
        let h = 1.15 * spacing;
        let mut walls = Vec::new();
        // Complete the rest lattice across all faces, including edges and corners.
        for z in -2..nz + 2 {
            for y in -2..ny + 2 {
                for x in -2..nx + 2 {
                    let cell = DVec3::new(x as f64, y as f64, z as f64);
                    if x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz {
                        walls.push(tank.min + (cell + 0.5) * spacing);
                    }
                }
            }
        }
        let mut wall_index = SpatialHash::new(2.0 * h);
        wall_index.rebuild(&walls);
        Self {
            tank,
            spacing,
            h,
            scale: normalization(spacing, h),
            mass: rest_density * spacing.powi(3),
            method,
            particles: Vec::new(),
            viscosity: 1e-6,
            search: SpatialHash::new(2.0 * h),
            walls,
            wall_index,
            graph: Neighborhood::default(),
        }
    }

    pub fn particle_mass(&self) -> f64 {
        self.mass
    }

    /// A conservative acoustic/advection and explicit diffusion step estimate.
    pub fn timestep(&self) -> f64 {
        let speed = self.particles.iter().map(|p| p.velocity.length()).fold(0.0, f64::max);
        let sound = match self.method {
            Pressure::WeaklyCompressible {
                sound_speed,
            } => sound_speed,
            Pressure::Dfsph {
                ..
            } => 0.0,
        };
        (0.25 * self.h / (sound + speed).max(1e-8))
            .min(0.1 * self.h * self.h / self.viscosity.max(1e-12))
    }

    fn rebuild(&mut self, solids: &[Solid]) {
        let positions: Vec<_> = self.particles.iter().map(|p| p.position).collect();
        self.search.rebuild(&positions);
        let g = &mut self.graph;
        g.pairs.clear();
        g.boundaries.clear();
        g.density.clear();
        g.density.resize(positions.len(), self.scale);
        g.denominator.clear();
        g.denominator.resize(positions.len(), 0.0);
        let mut gradients = vec![DVec3::ZERO; positions.len()];
        let mut near = Vec::new();
        for (i, &x) in positions.iter().enumerate() {
            self.search.within(x, 2.0 * self.h, &mut near);
            for &j in &near {
                if j >= i {
                    continue;
                }
                let (w, grad) = kernel(x - positions[j], self.h);
                let gradient = grad * self.scale;
                let weight = w * self.scale;
                g.pairs.push(Pair {
                    i,
                    j,
                    gradient,
                    weight,
                });
                g.density[i] += weight;
                g.density[j] += weight;
                gradients[i] += gradient;
                gradients[j] -= gradient;
                g.denominator[i] += gradient.length_squared();
                g.denominator[j] += gradient.length_squared();
            }
            self.wall_index.within(x, 2.0 * self.h, &mut near);
            for &j in &near {
                let (w, grad) = kernel(x - self.walls[j], self.h);
                g.density[i] += w * self.scale;
                gradients[i] += grad * self.scale;
                g.boundaries.push(Boundary {
                    i,
                    solid: None,
                    gradient: grad * self.scale,
                });
            }
        }
        // Each sphere displaces a volume of fluid. Aggregate its quadrature samples
        // into one gradient per nearby marker, keeping the force radial.
        for (id, solid) in solids.iter().enumerate() {
            self.search.within(solid.center, solid.radius + 2.0 * self.h, &mut near);
            for &i in &near {
                let delta = positions[i] - solid.center;
                let n = delta.try_normalize().unwrap_or(DVec3::Z);
                let mut gradient = DVec3::ZERO;
                let depth = (delta.length() - solid.radius).max(0.0);
                // Locally planar ghost lattice, centered on the closest surface point.
                let (u, v) = n.any_orthonormal_pair();
                for z in [0.5, 1.5] {
                    for y in -2..=2 {
                        for x in -2..=2 {
                            let offset = n * (depth + z * self.spacing)
                                + (u * x as f64 + v * y as f64) * self.spacing;
                            let (w, grad) = kernel(offset, self.h);
                            g.density[i] += w * self.scale;
                            gradient += grad * self.scale;
                        }
                    }
                }
                gradients[i] += gradient;
                g.boundaries.push(Boundary {
                    i,
                    solid: Some(id),
                    gradient,
                });
            }
        }
        for (denom, grad) in g.denominator.iter_mut().zip(gradients) {
            *denom += grad.length_squared();
        }
    }

    pub fn density_ratios(&mut self) -> &[f64] {
        self.rebuild(&[]);
        &self.graph.density
    }

    fn rates(&self, solids: &[Solid], rates: &mut [f64]) {
        rates.fill(0.0);
        for pair in &self.graph.pairs {
            let v = self.particles[pair.i].velocity - self.particles[pair.j].velocity;
            let change = v.dot(pair.gradient);
            rates[pair.i] += change;
            rates[pair.j] += change;
        }
        for b in &self.graph.boundaries {
            let wall = b.solid.map_or(DVec3::ZERO, |id| solids[id].velocity);
            rates[b.i] += (self.particles[b.i].velocity - wall).dot(b.gradient);
        }
    }

    fn correct(&mut self, pressure: &[f64], solids: &mut [Solid]) {
        for p in &self.graph.pairs {
            let impulse = p.gradient * (pressure[p.i] + pressure[p.j]);
            self.particles[p.i].velocity -= impulse;
            self.particles[p.j].velocity += impulse;
        }
        for b in &self.graph.boundaries {
            let impulse = b.gradient * pressure[b.i];
            self.particles[b.i].velocity -= impulse;
            if let Some(id) = b.solid {
                solids[id].reaction += self.mass * impulse;
            }
        }
    }

    fn project(
        &mut self,
        dt: f64,
        solids: &mut [Solid],
        density: bool,
        limit: usize,
        tolerance: f64,
    ) -> (usize, f64, f64) {
        let n = self.particles.len();
        let mut rates = vec![0.0; n];
        let mut multipliers = vec![0.0; n];
        let mut update = vec![0.0; n];
        let mut first = 0.0;
        for iteration in 0..=limit {
            self.rates(solids, &mut rates);
            let mut peak = 0.0f64;
            for i in 0..n {
                let rho = self.graph.density[i];
                let mut error = rates[i];
                if density {
                    error += (rho - 1.0) / dt;
                } else if rho < 0.98 {
                    // The free surface is allowed to move into unoccupied space.
                    error = 0.0;
                }
                peak = peak.max(error);
                let denom = self.graph.denominator[i];
                if denom > 1e-12 {
                    let next = (multipliers[i] + 0.4 * error / denom).max(0.0);
                    update[i] = next - multipliers[i];
                    multipliers[i] = next;
                }
            }
            if iteration == 0 {
                first = peak;
            }
            if peak * dt <= tolerance || iteration == limit {
                return (iteration, first, peak);
            }
            self.correct(&update, solids);
        }
        unreachable!()
    }

    pub fn step(&mut self, dt: f64, gravity: DVec3) -> SphReport {
        self.advance(dt, gravity, &mut [])
    }

    pub(crate) fn advance(&mut self, dt: f64, gravity: DVec3, solids: &mut [Solid]) -> SphReport {
        assert!(dt > 0.0 && dt.is_finite() && gravity.is_finite());
        assert!(self.viscosity >= 0.0 && self.viscosity.is_finite());
        self.rebuild(solids);
        let mut report = SphReport {
            pairs: self.graph.pairs.len(),
            ..SphReport::default()
        };
        let mut dv = vec![gravity * dt; self.particles.len()];
        for p in &self.graph.pairs {
            let drag = (self.particles[p.j].velocity - self.particles[p.i].velocity)
                * (self.viscosity * dt * 6.0 * p.weight / (self.h * self.h));
            dv[p.i] += drag;
            dv[p.j] -= drag;
        }
        for (p, delta) in self.particles.iter_mut().zip(dv) {
            p.velocity += delta;
        }
        match self.method {
            Pressure::WeaklyCompressible {
                sound_speed,
            } => {
                let pressure: Vec<_> =
                    self.graph.density.iter().map(|&rho| dt * tait(rho, sound_speed)).collect();
                self.correct(&pressure, solids);
            }
            Pressure::Dfsph {
                iterations,
                tolerance,
            } => {
                let (steps, start, end) = self.project(dt, solids, true, iterations, tolerance);
                report.density_iterations = steps;
                report.predicted_compression = start * dt;
                report.corrected_compression = end * dt;
            }
        }
        // Project divergence at the predicted end-of-step boundary pose too.
        for solid in solids.iter_mut() {
            solid.center += solid.velocity * dt;
        }
        let radius = self.spacing * 0.5;
        for p in &mut self.particles {
            p.position += dt * p.velocity;
            for solid in solids.iter_mut() {
                let center = solid.center;
                let delta = p.position - center;
                if delta.length_squared() < (solid.radius + radius).powi(2) {
                    let n = delta.try_normalize().unwrap_or(DVec3::Z);
                    let change = n * (solid.velocity - p.velocity).dot(n).max(0.0);
                    p.position = center + n * (solid.radius + radius);
                    p.velocity += change;
                    solid.reaction -= self.mass * change;
                }
            }
            self.tank.contain(p, radius);
        }
        if let Pressure::Dfsph {
            iterations,
            tolerance,
        } = self.method
        {
            self.rebuild(solids);
            let (steps, start, end) = self.project(dt, solids, false, iterations, tolerance * 0.1);
            report.divergence_iterations = steps;
            report.compression_rate_before = start;
            report.compression_rate_after = end;
        }
        for body in solids.iter() {
            report.sphere_impulse += body.reaction;
        }
        report.density_converged = true;
        report.divergence_converged = true;
        if let Pressure::Dfsph {
            tolerance,
            ..
        } = self.method
        {
            report.density_converged = report.corrected_compression <= tolerance;
            report.divergence_converged = report.compression_rate_after * dt <= tolerance * 0.1;
        }
        report.max_speed = self.particles.iter().map(|p| p.velocity.length()).fold(0.0, f64::max);
        report
    }
}
