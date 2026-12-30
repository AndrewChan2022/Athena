//! Two-way discrete sphere/triangle contact for SPH markers and XPBD meshes.
//! Run exchange after both solvers advance by the same small timestep.
use crate::{
    DVec3,
    spatial::SpatialHash,
    sph::Sph,
    xpbd::{Cloth, Obstacle, SoftBody, Step},
};
use std::collections::HashSet;

#[derive(Default, Debug)]
pub struct Exchange {
    /// Present when this contact pass also advanced SPH.
    pub projection: Option<crate::sph::SphReport>,
    pub candidates: usize,
    pub contacts: usize,
    pub fluid_impulse: DVec3,
    pub solid_impulse: DVec3,
    /// Impulse passed to the supports of pinned nodes.
    pub support_impulse: DVec3,
    pub max_overlap: f64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    InvalidSurface,
}

pub struct Interface {
    radius: f64,
    friction: f64,
    passes: usize,
    index: SpatialHash,
    near: Vec<usize>,
    positions: Vec<DVec3>,
}

pub(super) fn closest(p: DVec3, [a, b, c]: [DVec3; 3]) -> (DVec3, DVec3) {
    let u = b - a;
    let v = c - a;
    let n = u.cross(v);
    let d = n.length_squared();
    if d > 1e-28 {
        let y = (p - a).cross(v).dot(n) / d;
        let z = u.cross(p - a).dot(n) / d;
        let weights = DVec3::new(1.0 - y - z, y, z);
        if weights.min_element() >= 0.0 {
            return (a + y * u + z * v, weights);
        }
    }
    let points = [a, b, c];
    let mut best = a;
    let mut weights = DVec3::X;
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let edge = points[j] - points[i];
        let t = ((p - points[i]).dot(edge) / edge.length_squared().max(1e-30)).clamp(0.0, 1.0);
        let q = points[i] + t * edge;
        if q.distance_squared(p) < best.distance_squared(p) {
            best = q;
            weights = DVec3::AXES[i].lerp(DVec3::AXES[j], t);
        }
    }
    (best, weights)
}

impl Interface {
    /// Radius is the minimum allowed marker-center distance from the sheet.
    pub fn new(radius: f64, friction: f64, passes: usize) -> Result<Self, Error> {
        if !radius.is_finite() || radius <= 0.0 || !friction.is_finite() || friction < 0.0 || passes == 0
        {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            radius,
            friction,
            passes,
            index: SpatialHash::new(2.0 * radius),
            near: Vec::new(),
            positions: Vec::new(),
        })
    }

    pub(crate) fn validate(fluid: &Sph, body: &SoftBody, triangles: &[[usize; 3]]) -> Result<(), Error> {
        if !fluid.viscosity.is_finite()
            || fluid.viscosity < 0.0
            || fluid.particles.iter().any(|p| !p.position.is_finite() || !p.velocity.is_finite())
        {
            return Err(Error::InvalidInput);
        }
        let mut unique = HashSet::new();
        if !body.valid_state() || triangles.is_empty() {
            return Err(Error::InvalidSurface);
        }
        for &triangle in triangles {
            let mut key = triangle;
            key.sort_unstable();
            if key[2] >= body.points.len() || key[0] == key[1] || key[1] == key[2] || !unique.insert(key)
            {
                return Err(Error::InvalidSurface);
            }
        }
        Ok(())
    }

    pub fn step_cloth(
        &mut self,
        fluid: &mut Sph,
        cloth: &mut Cloth,
        step: Step,
        obstacles: &[Obstacle],
    ) -> Result<Exchange, Error> {
        Self::validate(fluid, &cloth.body, &cloth.triangles)?;
        if !step.dt.is_finite()
            || step.dt <= 0.0
            || step.dt > fluid.timestep()
            || !step.gravity.is_finite()
            || step.iterations == 0
            || !(0.0..=1.0).contains(&step.retention)
            || !step.thickness.is_finite()
            || step.thickness < 0.0
        {
            return Err(Error::InvalidInput);
        }
        cloth.body.advance(step, obstacles);
        let projection = fluid.step(step.dt, step.gravity);
        let mut result = self.solve(fluid, &mut cloth.body, &cloth.triangles);
        result.projection = Some(projection);
        Ok(result)
    }

    pub fn exchange(
        &mut self,
        fluid: &mut Sph,
        body: &mut SoftBody,
        triangles: &[[usize; 3]],
    ) -> Result<Exchange, Error> {
        Self::validate(fluid, body, triangles)?;
        Ok(self.solve(fluid, body, triangles))
    }

    fn solve(&mut self, fluid: &mut Sph, body: &mut SoftBody, triangles: &[[usize; 3]]) -> Exchange {
        let mut report = Exchange::default();
        let inv = fluid.particle_mass().recip();
        for _ in 0..self.passes {
            self.positions.clear();
            self.positions.extend(fluid.particles.iter().map(|p| p.position));
            self.index.rebuild(&self.positions);
            for &ids in triangles {
                let vertices = ids.map(|id| body.points[id]);
                let center = vertices.iter().copied().sum::<DVec3>() / 3.0;
                let extent = vertices.iter().map(|x| x.distance(center)).fold(0.0, f64::max);
                // Large faces can span many empty bins. For these queries
                // use the bounded cost of enumerating the markers.
                if (2.0 + extent / self.radius).powi(3) > self.positions.len() as f64 {
                    self.near.clear();
                    self.near.extend(0..self.positions.len());
                } else {
                    self.index.within(center, extent + self.radius, &mut self.near);
                }
                report.candidates += self.near.len();
                for &id in &self.near {
                    let marker = &mut fluid.particles[id];
                    let vertices = ids.map(|i| body.points[i]);
                    let (q, w) = closest(marker.position, vertices);
                    let delta = marker.position - q;
                    let depth = self.radius - delta.length();
                    if depth <= 0.0 {
                        continue;
                    }
                    let mut relative = marker.velocity;
                    let mut effective = inv;
                    for (k, &i) in ids.iter().enumerate() {
                        relative -= w[k] * body.velocity[i];
                        effective += w[k] * w[k] * body.inverse_mass(i);
                    }
                    let n = delta.try_normalize().unwrap_or_else(|| {
                        let [a, b, c] = vertices;
                        let axis = (b - a).cross(c - a).try_normalize().unwrap_or(DVec3::Z);
                        if relative.dot(axis) > 0.0 {
                            -axis
                        } else {
                            axis
                        }
                    });
                    let inward = (-relative.dot(n)).max(0.0);
                    let tangent = relative - n * relative.dot(n);
                    let drag = (self.friction * inward).min(tangent.length());
                    let impulse = (n * inward - tangent.normalize_or_zero() * drag) / effective;
                    let correction = n * (depth / effective);
                    marker.velocity += impulse * inv;
                    marker.position += correction * inv;
                    report.fluid_impulse += impulse;
                    report.contacts += 1;
                    report.max_overlap = report.max_overlap.max(depth);
                    for (k, &i) in ids.iter().enumerate() {
                        let mass_inv = body.inverse_mass(i);
                        let reaction = -w[k] * impulse;
                        if mass_inv == 0.0 {
                            report.support_impulse += reaction;
                        } else {
                            body.velocity[i] += reaction * mass_inv;
                            body.points[i] -= correction * (mass_inv * w[k]);
                            report.solid_impulse += reaction;
                        }
                    }
                }
            }
        }
        report
    }
}
