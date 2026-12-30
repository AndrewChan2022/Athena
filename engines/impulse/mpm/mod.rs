//! Three-dimensional explicit MLS-MPM. SI units, right-handed Z up.
mod constitutive;
use crate::fracture::damage;
use crate::spatial::sparse_grid::{Grid, Stencil};
pub use constitutive::{Law, Material, Response};
use glam::{DMat3, DVec3};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Material,
    InvalidInput,
    Deformation,
    TimeStep,
}

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub position: DVec3,
    pub velocity: DVec3,
    pub affine: DMat3,
    rest_volume: f64,
    material: Material,
    response: Response,
    damage_law: Option<damage::Law>,
    history: damage::History,
}

impl Point {
    pub fn new(
        position: DVec3,
        velocity: DVec3,
        rest_volume: f64,
        material: Material,
    ) -> Result<Self, Error> {
        let response = material.update(DMat3::IDENTITY, 1.0)?;
        if !position.is_finite()
            || !velocity.is_finite()
            || !rest_volume.is_finite()
            || rest_volume <= 0.0
        {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            position,
            velocity,
            rest_volume,
            material,
            response,
            damage_law: None,
            history: damage::History::default(),
            affine: DMat3::ZERO,
        })
    }

    pub fn with_damage(mut self, law: damage::Law) -> Result<Self, Error> {
        if !law.valid() || self.damage_law.is_some() {
            return Err(Error::Material);
        }
        self.damage_law = Some(law);
        Ok(self)
    }

    pub fn damage(&self) -> damage::History {
        self.history
    }

    pub fn material(&self) -> Material {
        self.material
    }

    pub fn rest_volume(&self) -> f64 {
        self.rest_volume
    }

    pub fn state(&self) -> Response {
        self.response
    }

    pub fn mass(&self) -> f64 {
        self.material.density * self.rest_volume
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Floor {
    pub height: f64,
    pub friction: f64,
}

#[derive(Default)]
struct Node {
    mass: f64,
    momentum: DVec3,
}

#[derive(Default, Debug)]
pub struct Report {
    pub active_nodes: usize,
    pub grid_mass: f64,
    pub yielded: usize,
    pub max_speed: f64,
}

pub struct Solver {
    h: f64,
    grid: Grid<Node>,
    ids: Vec<[usize; 27]>,
    next: Vec<Point>,
}

impl Solver {
    pub fn new(cell_width: f64) -> Result<Self, Error> {
        if !cell_width.is_finite() || cell_width <= 0.0 {
            return Err(Error::InvalidInput);
        }
        Ok(Self {
            h: cell_width,
            grid: Grid::default(),
            ids: Vec::new(),
            next: Vec::new(),
        })
    }

    /// Conservative nominal wave-speed check, including affine motion.
    pub fn suggested_dt(&self, points: &[Point]) -> f64 {
        let mut speed = 0.0_f64;
        for p in points {
            let c = p.affine;
            let rate =
                (c.x_axis.length_squared() + c.y_axis.length_squared() + c.z_axis.length_squared())
                    .sqrt();
            speed = speed.max(p.response.wave_speed + p.velocity.length() + self.h * rate);
        }
        0.35 * self.h / speed
    }

    fn scatter(&mut self, points: &[Point], dt: f64) -> Result<(), Error> {
        self.grid.clear();
        self.ids.resize(points.len(), [0; 27]);
        for (p, ids) in points.iter().zip(&mut self.ids) {
            let x = p.position / self.h;
            if !x.is_finite()
                || x.abs().max_element() > 1e9
                || !p.velocity.is_finite()
                || !p.affine.is_finite()
                || !p.mass().is_finite()
                || p.mass() <= 0.0
            {
                return Err(Error::InvalidInput);
            }
            let m = p.mass();
            let affine = m * p.affine * self.h - (4.0 * dt * p.rest_volume / self.h) * p.response.stress;
            Stencil::new(x).visit(|k, key, d, w| {
                let id = self.grid.insert(key);
                ids[k] = id;
                let n = &mut self.grid.nodes[id].1;
                n.mass += w * m;
                n.momentum += w * (m * p.velocity + affine * d);
            });
        }
        Ok(())
    }

    /// Uses one shared velocity field. A rejected step leaves the particle slice unchanged.
    pub fn step(
        &mut self,
        points: &mut [Point],
        dt: f64,
        gravity: DVec3,
        floor: Option<Floor>,
    ) -> Result<Report, Error> {
        self.step_grid(points, dt, gravity, floor, |_, _, _| {})
    }

    /// Contact modifies nodal velocities after forces and before G2P transfer.
    pub(crate) fn step_grid(
        &mut self,
        points: &mut [Point],
        dt: f64,
        gravity: DVec3,
        floor: Option<Floor>,
        mut contact: impl FnMut(DVec3, f64, &mut DVec3),
    ) -> Result<Report, Error> {
        if points.is_empty()
            || !dt.is_finite()
            || dt <= 0.0
            || !gravity.is_finite()
            || floor
                .is_some_and(|f| !f.height.is_finite() || !f.friction.is_finite() || f.friction < 0.0)
        {
            return Err(Error::InvalidInput);
        }
        if dt > self.suggested_dt(points) {
            return Err(Error::TimeStep);
        }
        self.scatter(points, dt)?;
        let mut report = Report::default();
        for (key, node) in &mut self.grid.nodes {
            if node.mass == 0.0 {
                continue;
            }
            report.grid_mass += node.mass;
            report.active_nodes += 1;
            let mut v = node.momentum / node.mass + dt * gravity;
            if let Some(f) = floor {
                let gap = key.z as f64 * self.h - f.height;
                let min_z = -gap.max(0.0) / dt;
                if v.z < min_z {
                    let slip = v.truncate().length();
                    let ratio = (1.0 - f.friction * (min_z - v.z) / slip.max(1e-30)).max(0.0);
                    v = DVec3::new(v.x * ratio, v.y * ratio, min_z);
                }
            }
            contact(key.as_dvec3() * self.h, node.mass, &mut v);
            node.momentum = v;
        }
        self.next.clear();
        for (old, ids) in points.iter().zip(&self.ids) {
            let mut p = *old;
            p.velocity = DVec3::ZERO;
            p.affine = DMat3::ZERO;
            Stencil::new(p.position / self.h).visit(|k, _, d, w| {
                let v = self.grid.nodes[ids[k]].1.momentum * w;
                p.velocity += v;
                p.affine += DMat3::from_cols(v * d.x, v * d.y, v * d.z);
            });
            p.affine *= 4.0 / self.h;
            p.position += dt * p.velocity;
            if let Some(f) = floor
                && p.position.z < f.height
            {
                p.position.z = f.height;
                p.velocity.z = p.velocity.z.max(0.0);
            }
            let trial = (DMat3::IDENTITY + dt * p.affine) * old.response.elastic;
            p.response = p.material.update(trial, old.response.plastic_j)?;
            if let Some(law) = p.damage_law {
                let f = p.response.elastic;
                let energy = p.material.energy(p.response)? * p.rest_volume;
                p.history.advance(law, f, energy).ok_or(Error::Deformation)?;
                p.response.stress *= 1.0 - p.history.damage;
            }
            if !p.position.is_finite() || !p.velocity.is_finite() {
                return Err(Error::Deformation);
            }
            report.yielded += usize::from(p.response.yielded);
            report.max_speed = report.max_speed.max(p.velocity.length());
            self.next.push(p);
        }
        points.copy_from_slice(&self.next);
        Ok(report)
    }
}
