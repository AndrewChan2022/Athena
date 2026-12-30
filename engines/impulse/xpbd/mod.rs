//! Compliant distance, signed-volume and dihedral constraints.
mod cloth;
mod constraints;
mod rod;
mod solid;

use crate::{DT, DVec3, GRAVITY, spatial::SpatialHash};
pub use cloth::{Cloth, Fabric};
use constraints::{Constraint, Kind};
use std::collections::HashSet;

#[derive(Clone, Copy)]
pub struct Step {
    pub dt: f64,
    pub iterations: usize,
    pub gravity: DVec3,
    /// Fraction of velocity retained per time step.
    pub retention: f64,
    pub thickness: f64,
}

impl Default for Step {
    fn default() -> Self {
        Self {
            dt: DT,
            iterations: 24,
            gravity: GRAVITY,
            retention: 0.994,
            thickness: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
pub enum Obstacle {
    Floor(f64),
    Sphere {
        center: DVec3,
        radius: f64,
    },
}

impl Obstacle {
    fn project(self, p: &mut DVec3, thickness: f64) {
        match self {
            Self::Floor(z) => {
                p.z = p.z.max(z + thickness);
            }
            Self::Sphere {
                center,
                radius,
            } => {
                let delta = *p - center;
                if delta.length_squared() < (radius + thickness).powi(2) {
                    *p = center + delta.try_normalize().unwrap_or(DVec3::Z) * (radius + thickness);
                }
            }
        }
    }
}

#[derive(Default)]
pub struct SoftBody {
    pub points: Vec<DVec3>,
    pub velocity: Vec<DVec3>,
    inverse_mass: Vec<f64>,
    constraints: Vec<Constraint>,
    before: Vec<DVec3>,
    excluded: HashSet<(usize, usize)>,
    contact: Option<(f64, SpatialHash)>,
}

impl SoftBody {
    pub(crate) fn valid_state(&self) -> bool {
        self.points.len() == self.inverse_mass.len()
            && self.points.len() == self.velocity.len()
            && self.points.iter().chain(&self.velocity).all(|p| p.is_finite())
    }

    /// Zero denotes a prescribed (pinned) vertex.
    pub fn inverse_mass(&self, index: usize) -> f64 {
        self.inverse_mass[index]
    }

    pub fn add_point(&mut self, point: DVec3, inverse_mass: f64) -> usize {
        assert!(point.is_finite() && inverse_mass.is_finite() && inverse_mass >= 0.0);
        self.points.push(point);
        self.inverse_mass.push(inverse_mass);
        self.velocity.push(DVec3::ZERO);
        self.points.len() - 1
    }

    fn constrain(&mut self, ids: [usize; 4], kind: Kind, compliance: f64) {
        assert!(compliance >= 0.0 && compliance.is_finite());
        let mut constraint = Constraint {
            ids,
            kind,
            rest: 0.0,
            compliance,
            lambda: 0.0,
        };
        constraint.rest = constraint.evaluate(&self.points).0;
        self.constraints.push(constraint);
    }

    pub fn distance(&mut self, i: usize, j: usize, compliance: f64) {
        assert_ne!(i, j);
        self.excluded.insert((i.max(j), i.min(j)));
        self.constrain([i, j, i, i], Kind::Length, compliance);
    }

    pub fn volume(&mut self, ids: [usize; 4], compliance: f64) {
        self.constrain(ids, Kind::Volume, compliance);
    }

    /// Axial constraints preserve length. Second-neighbor chords resist curvature.
    pub fn rod(start: DVec3, end: DVec3, segments: usize, bend: f64) -> Self {
        assert!(segments >= 2 && start != end);
        let mut rod = Self::default();
        for i in 0..=segments {
            rod.add_point(start.lerp(end, i as f64 / segments as f64), 1.0);
            if i >= 1 {
                rod.distance(i - 1, i, 1e-9);
            }
            if i >= 2 {
                rod.distance(i - 2, i, bend);
            }
        }
        rod
    }

    /// Enable particle self-contact, excluding edges with distance constraints.
    pub fn set_contact_radius(&mut self, radius: f64) {
        assert!(radius > 0.0 && radius.is_finite());
        self.contact = Some((2.0 * radius, SpatialHash::new(2.0 * radius)));
    }

    pub fn set_strand_radius(&mut self, radius: f64) {
        self.set_contact_radius(radius);
    }

    fn separate(&mut self, near: &mut Vec<usize>) {
        let Some((diameter, index)) = &mut self.contact else {
            return;
        };
        index.rebuild(&self.points);
        for i in 0..self.points.len() {
            index.within(self.points[i], *diameter, near);
            for &j in near.iter() {
                if j >= i || self.excluded.contains(&(i, j)) {
                    continue;
                }
                let delta = self.points[i] - self.points[j];
                let weight = self.inverse_mass[i] + self.inverse_mass[j];
                if weight > 0.0 && delta.length() < *diameter {
                    let change = delta.try_normalize().unwrap_or(DVec3::X)
                        * (*diameter - delta.length())
                        / weight;
                    self.points[i] += change * self.inverse_mass[i];
                    self.points[j] -= change * self.inverse_mass[j];
                }
            }
        }
    }

    pub fn pin(&mut self, index: usize, position: DVec3) {
        assert!(position.is_finite());
        self.inverse_mass[index] = 0.0;
        self.points[index] = position;
        self.velocity[index] = DVec3::ZERO;
    }

    pub fn step(&mut self, floor: f64) {
        self.advance(Step::default(), &[Obstacle::Floor(floor)]);
    }

    pub fn advance(&mut self, step: Step, obstacles: &[Obstacle]) {
        assert!(step.dt.is_finite() && step.dt > 0.0 && step.iterations > 0);
        assert!(step.gravity.is_finite() && (0.0..=1.0).contains(&step.retention));
        assert!(step.thickness >= 0.0 && step.thickness.is_finite());
        for obstacle in obstacles {
            match *obstacle {
                Obstacle::Floor(z) => {
                    assert!(z.is_finite());
                }
                Obstacle::Sphere {
                    center,
                    radius,
                } => {
                    assert!(center.is_finite() && radius > 0.0 && radius.is_finite());
                }
            }
        }
        self.before.clone_from(&self.points);
        for c in &mut self.constraints {
            c.lambda = 0.0;
        }
        for (i, p) in self.points.iter_mut().enumerate() {
            if self.inverse_mass[i] > 0.0 {
                *p += (self.velocity[i] + step.gravity * step.dt) * step.dt;
            }
        }
        let mut near = Vec::new();
        for _ in 0..step.iterations {
            for c in &mut self.constraints {
                c.project(&mut self.points, &self.inverse_mass, step.dt);
            }
            self.separate(&mut near);
            for (i, p) in self.points.iter_mut().enumerate() {
                if self.inverse_mass[i] > 0.0 {
                    for obstacle in obstacles {
                        obstacle.project(p, step.thickness);
                    }
                }
            }
        }
        for (i, p) in self.points.iter().enumerate() {
            self.velocity[i] = (*p - self.before[i]) * (step.retention / step.dt);
        }
    }
}
