//! Explicit central-force lattice with an irreversible bilinear opening law.
//! All points are mobile. Broken bonds cease transmitting force. Nearby
//! particles and optional free sphere strikers interact by penalty contact.
use crate::{DVec3, spatial::SpatialHash};

#[derive(Debug, Clone, Copy)]
pub struct Cohesion {
    /// Tensile stiffness of one link in N/m.
    pub stiffness: f64,
    /// Engineering tensile strain at peak force and at complete separation.
    pub onset: f64,
    pub failure: f64,
    pub contact_stiffness: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct Particle {
    pub position: DVec3,
    pub velocity: DVec3,
    pub mass: f64,
    pub radius: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bond {
    pub ends: [usize; 2],
    pub rest: f64,
    pub damage: f64,
    pub dissipated: f64,
}

impl Bond {
    fn traction(&mut self, length: f64, law: Cohesion) -> f64 {
        self.scaled_traction(length, law, 1.0)
    }

    /// Only newly created crack area dissipates energy at the current stiffness.
    /// Changing the solid fraction must never rewrite earlier fracture work.
    pub(crate) fn scaled_traction(&mut self, length: f64, law: Cohesion, solid: f64) -> f64 {
        let extension = length - self.rest;
        let a = self.rest * law.onset;
        let b = self.rest * law.failure;
        if extension > a {
            let peak = extension.min(b);
            let d = if peak >= b {
                1.0
            } else {
                b * (peak - a) / (peak * (b - a))
            };
            if d > self.damage {
                let previous = a * b / (b - self.damage * (b - a));
                let increment = (peak - previous).max(0.0) / (b - a);
                self.dissipated += 0.5 * solid * law.stiffness * a * b * increment;
                self.damage = d;
            }
        }
        solid * (1.0 - self.damage) * law.stiffness * extension
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    Coincident,
    TimeStep,
    NonFinite,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Report {
    pub broken: usize,
    pub softened: usize,
    pub dissipated: f64,
    pub contacts: usize,
}

pub struct Lattice {
    particles: Vec<Particle>,
    bonds: Vec<Bond>,
    law: Cohesion,
    max_radius: f64,
    dt_limit: f64,
    hash: SpatialHash,
    positions: Vec<DVec3>,
    nearby: Vec<usize>,
    forces: Vec<DVec3>,
    next: Vec<Particle>,
    trial: Vec<Bond>,
}

fn valid(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

pub(crate) fn connected(
    count: usize,
    bonds: &[Bond],
    include: impl Fn(usize) -> bool,
) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); count];
    for b in bonds {
        if b.damage < 1.0 {
            let [i, j] = b.ends;
            neighbors[i].push(j);
            neighbors[j].push(i);
        }
    }
    let mut groups = Vec::new();
    let mut seen = vec![false; neighbors.len()];
    let mut stack = Vec::new();
    for id in 0..neighbors.len() {
        if seen[id] || !include(id) {
            continue;
        }
        seen[id] = true;
        stack.push(id);
        let mut group = Vec::new();
        while let Some(i) = stack.pop() {
            group.push(i);
            for &j in &neighbors[i] {
                if !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        groups.push(group);
    }
    groups
}

impl Lattice {
    /// Join reference neighbors within the horizon. The initial gap between
    /// separate objects must exceed it. Contact is rebuilt in current space.
    pub fn new(particles: Vec<Particle>, horizon: f64, law: Cohesion) -> Result<Self, Error> {
        if particles.is_empty()
            || !valid(horizon)
            || !valid(law.stiffness)
            || !valid(law.contact_stiffness)
            || !valid(law.onset)
            || !valid(law.failure)
            || law.failure <= law.onset
        {
            return Err(Error::InvalidInput);
        }
        let mut max_radius = 0.0_f64;
        let mut positions = Vec::with_capacity(particles.len());
        for p in &particles {
            if !valid(p.radius) || !valid(p.mass) || !p.position.is_finite() || !p.velocity.is_finite() {
                return Err(Error::InvalidInput);
            }
            positions.push(p.position);
            max_radius = max_radius.max(p.radius);
        }
        let mut hash = SpatialHash::new(horizon);
        hash.rebuild(&positions);
        let mut bonds = Vec::new();
        let mut degree = vec![0_usize; particles.len()];
        let mut nearby = Vec::new();
        for (i, &x) in positions.iter().enumerate() {
            hash.within(x, horizon, &mut nearby);
            for &j in &nearby {
                if j <= i {
                    continue;
                }
                let rest = x.distance(positions[j]);
                if rest <= 1e-12 {
                    return Err(Error::Coincident);
                }
                bonds.push(Bond {
                    ends: [i, j],
                    rest,
                    damage: 0.0,
                    dissipated: 0.0,
                });
                degree[i] += 1;
                degree[j] += 1;
            }
        }
        let mut dt_limit = f64::INFINITY;
        for (p, n) in particles.iter().zip(degree) {
            let stiffness = n as f64 * law.stiffness + law.contact_stiffness;
            dt_limit = dt_limit.min(0.4 * (p.mass / stiffness).sqrt());
        }
        let forces = vec![DVec3::ZERO; particles.len()];
        Ok(Self {
            particles,
            bonds,
            law,
            max_radius,
            dt_limit,
            hash: SpatialHash::new(2.0 * max_radius),
            positions,
            nearby,
            forces,
            next: Vec::new(),
            trial: Vec::new(),
        })
    }

    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }

    pub fn suggested_dt(&self) -> f64 {
        self.dt_limit
    }

    /// Mean irreversible damage over each particle's original bonds.
    pub fn damage(&self) -> Vec<f64> {
        let mut sums = vec![0.0; self.particles.len()];
        let mut counts = vec![0_usize; self.particles.len()];
        for link in &self.bonds {
            for id in link.ends {
                sums[id] += link.damage;
                counts[id] += 1;
            }
        }
        for (value, n) in sums.iter_mut().zip(counts) {
            *value /= n.max(1) as f64;
        }
        sums
    }

    /// Connected components of the surviving bond graph. Isolated particles
    /// (including free impactors) each form a component.
    pub fn components(&self) -> Vec<Vec<usize>> {
        connected(self.particles.len(), &self.bonds, |_| true)
    }

    fn contacts(&mut self) -> Result<usize, Error> {
        for (x, p) in self.positions.iter_mut().zip(&self.particles) {
            *x = p.position;
        }
        self.hash.rebuild(&self.positions);
        let mut count = 0;
        for (i, p) in self.particles.iter().enumerate() {
            self.hash.within(p.position, p.radius + self.max_radius, &mut self.nearby);
            for &j in &self.nearby {
                if j <= i {
                    continue;
                }
                let q = self.particles[j];
                let delta = q.position - p.position;
                let length = delta.length();
                let overlap = p.radius + q.radius - length;
                if overlap <= 0.0 {
                    continue;
                }
                if length <= 1e-12 {
                    return Err(Error::Coincident);
                }
                let repulsion = self.law.contact_stiffness * overlap * (delta / length);
                self.forces[i] -= repulsion;
                self.forces[j] += repulsion;
                count += 1;
            }
        }
        Ok(count)
    }

    /// Symplectic Euler. The bond state is sampled at the start of each step.
    /// External forces are in N and may be empty for free flight.
    pub fn step(&mut self, dt: f64, gravity: DVec3, loads: &[DVec3]) -> Result<Report, Error> {
        if !valid(dt)
            || !gravity.is_finite()
            || (!loads.is_empty() && loads.len() != self.particles.len())
            || loads.iter().any(|p| !p.is_finite())
        {
            return Err(Error::InvalidInput);
        }
        if dt > self.dt_limit {
            return Err(Error::TimeStep);
        }
        self.forces.fill(DVec3::ZERO);
        if !loads.is_empty() {
            self.forces.copy_from_slice(loads);
        }
        let mut report = Report {
            contacts: self.contacts()?,
            ..Report::default()
        };
        self.trial.clone_from(&self.bonds);
        for b in &mut self.trial {
            let [i, j] = b.ends;
            if b.damage < 1.0 {
                let d = self.positions[j] - self.positions[i];
                let length = d.length();
                if length <= 1e-12 {
                    return Err(Error::Coincident);
                }
                let force = b.traction(length, self.law) * d / length;
                self.forces[i] += force;
                self.forces[j] -= force;
            }
            report.dissipated += b.dissipated;
            report.broken += usize::from(b.damage >= 1.0);
            report.softened += usize::from(b.damage > 0.0 && b.damage < 1.0);
        }
        self.next.clear();
        for (&old, force) in self.particles.iter().zip(&self.forces) {
            let mut new = old;
            new.velocity += dt * (gravity + *force / old.mass);
            new.position += dt * new.velocity;
            if !new.velocity.is_finite() || !new.position.is_finite() {
                return Err(Error::NonFinite);
            }
            self.next.push(new);
        }
        std::mem::swap(&mut self.bonds, &mut self.trial);
        std::mem::swap(&mut self.particles, &mut self.next);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unloading_is_irreversible_and_damage_work_matches_envelope() {
        let law = Cohesion {
            stiffness: 1000.0,
            onset: 0.01,
            failure: 0.03,
            contact_stiffness: 1000.0,
        };
        let mut link = Bond {
            ends: [0, 1],
            rest: 1.0,
            damage: 0.0,
            dissipated: 0.0,
        };
        assert!((link.traction(1.02, law) - 5.0).abs() < 1e-10);
        let work = link.dissipated;
        assert!((work - 0.075).abs() < 1e-10);
        assert!((link.traction(1.01, law) - 2.5).abs() < 1e-10);
        assert_eq!(link.dissipated, work);
        assert_eq!(link.traction(1.04, law), 0.0);
        assert_eq!(link.traction(1.005, law), 0.0);
        assert!((link.dissipated - 0.15).abs() < 1e-10);
    }
}
