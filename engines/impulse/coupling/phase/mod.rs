//! Thermomechanical particles in free space. Particle indices, mass and
//! momentum persist through partial melt, bond failure and solidification.
//! Heat and mechanical integration are split, with a single commit boundary.
mod energy;
pub use energy::{Balance, Energy};
mod mechanics;
mod transport;

use crate::{
    DVec3,
    fracture::cohesive::{Bond, Cohesion, connected},
    spatial::SpatialHash,
    sph,
    thermal::phase::{Curve, Mixture, State, Vapor},
};

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub curve: Curve,
    pub cohesion: Cohesion,
    pub density: f64,
    pub spacing: f64,
    /// Reference neighborhood for nucleation and solid thermal bonds, in m.
    pub horizon: f64,
    /// Thermal conductance of one intact link in W/K.
    pub conductance: f64,
    /// Fraction of incremental fracture work deposited locally as heat.
    pub fracture_heat_fraction: f64,
    pub sound_speed: f64,
    /// Kinematic viscosity in m²/s.
    pub viscosity: f64,
}

impl Material {
    fn valid(self) -> bool {
        let law = self.cohesion;
        let positive = [
            self.spacing,
            self.density,
            self.horizon,
            self.sound_speed,
            law.stiffness,
            law.contact_stiffness,
            law.onset,
            law.failure,
            self.mass(),
            2.3 * self.spacing,
        ];
        positive.iter().all(|x| x.is_normal() && *x > 0.0)
            && self.curve.valid()
            && law.failure > law.onset
            && self.conductance >= 0.0
            && self.conductance.is_finite()
            && self.viscosity >= 0.0
            && self.viscosity.is_finite()
            && (0.0..=1.0).contains(&self.fracture_heat_fraction)
    }

    pub fn mass(self) -> f64 {
        self.density * self.spacing.powi(3)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub position: DVec3,
    pub velocity: DVec3,
    /// J/kg relative to the solid at its melting point.
    pub enthalpy: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    InvalidInput,
    InvalidTemperature,
    Coincident,
    NonFinite,
    PhaseEquilibrium,
    TimeStep {
        limit: f64,
    },
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Report {
    pub external_heat: f64,
    /// New irreversible work in J during this step only.
    pub fracture_work: f64,
    pub fracture_heat: f64,
    pub broken: usize,
    pub dissolved: usize,
    pub formed: usize,
    pub liquid_mass: f64,
    pub gas_mass: f64,
    pub volume: f64,
    pub balance: Balance,
    pub thermal_energy: f64,
    pub dt_limit: f64,
}

#[derive(Clone, Default)]
struct Frame {
    points: Vec<Point>,
    states: Vec<State>,
    vapor: Option<Vapor>,
    reference_density: f64,
    mix: Vec<Mixture>,
    bonds: Vec<Bond>,
}

impl Frame {
    fn refresh(&mut self, curve: Curve) -> Result<(), Error> {
        self.states.clear();
        self.mix.clear();
        for p in &self.points {
            let (state, mix) = curve
                .mixture(p.enthalpy, self.reference_density, self.vapor)
                .map_err(|_| Error::InvalidTemperature)?;
            self.states.push(state);
            self.mix.push(mix);
        }
        Ok(())
    }

    fn solid(&self, i: usize) -> bool {
        self.mix[i].solid > 0.0
    }

    fn dissolve(&mut self) -> usize {
        let before = self.bonds.len();
        self.bonds.retain(|b| {
            let [i, j] = b.ends;
            self.mix[i].solid > 0.0 && self.mix[j].solid > 0.0
        });
        before - self.bonds.len()
    }
}

struct Pair {
    i: usize,
    j: usize,
    length: f64,
    normal: DVec3,
    weight: f64,
    gradient: f64,
}

struct Workspace {
    hash: SpatialHash,
    positions: Vec<DVec3>,
    nearby: Vec<usize>,
    pairs: Vec<Pair>,
    density: Vec<f64>,
    local: Vec<f64>,
    targets: Vec<(f64, f64)>,
    acoustic: f64,
    forces: Vec<DVec3>,
    heat: Vec<f64>,
    rates: Vec<f64>,
    stiffness: Vec<f64>,
    scale: f64,
}

pub struct System {
    material: Material,
    current: Frame,
    trial: Frame,
    work: Workspace,
}

fn solid_weight(states: &[Mixture], i: usize, j: usize) -> f64 {
    states[i].solid * states[j].solid
}

impl System {
    pub fn new(material: Material, points: Vec<Point>) -> Result<Self, Error> {
        Self::build(material, points, None)
    }

    pub fn with_vapor(material: Material, points: Vec<Point>, vapor: Vapor) -> Result<Self, Error> {
        Self::build(material, points, Some(vapor))
    }

    fn build(material: Material, points: Vec<Point>, vapor: Option<Vapor>) -> Result<Self, Error> {
        if !material.valid()
            || points.is_empty()
            || points.iter().any(|p| !p.position.is_finite() || !p.velocity.is_finite())
        {
            return Err(Error::InvalidInput);
        }
        let n = points.len();
        let mut current = Frame {
            vapor,
            reference_density: material.density,
            points,
            ..Frame::default()
        };
        current.refresh(material.curve)?;
        let mut work = Workspace {
            hash: SpatialHash::new(material.horizon.max(2.3 * material.spacing)),
            positions: Vec::with_capacity(n),
            nearby: Vec::new(),
            pairs: Vec::new(),
            density: vec![0.0; n],
            local: vec![0.0; n],
            targets: Vec::with_capacity(n),
            acoustic: 0.0,
            forces: vec![DVec3::ZERO; n],
            heat: vec![0.0; n],
            rates: vec![0.0; n],
            stiffness: vec![0.0; n],
            scale: sph::normalization(material.spacing, 1.15 * material.spacing),
        };
        work.rebuild(material, &current)?;
        work.nucleate(material, &mut current, None);
        Ok(Self {
            material,
            current,
            trial: Frame::default(),
            work,
        })
    }

    pub fn material(&self) -> Material {
        self.material
    }

    pub fn vapor(&self) -> Option<Vapor> {
        self.current.vapor
    }

    pub fn particles(&self) -> &[Point] {
        &self.current.points
    }

    pub fn states(&self) -> &[State] {
        &self.current.states
    }

    pub fn mixtures(&self) -> &[Mixture] {
        &self.current.mix
    }

    pub fn density(&self, i: usize) -> f64 {
        self.material.density / self.current.mix[i].relative_volume
    }

    pub fn bonds(&self) -> &[Bond] {
        &self.current.bonds
    }

    /// Surviving solid components, including isolated solid particles.
    pub fn fragments(&self) -> Vec<Vec<usize>> {
        connected(self.current.points.len(), self.bonds(), |i| self.current.solid(i))
    }

    /// Loads are forces in N. Heat is signed energy in J per particle for
    /// this step. Empty slices mean no external load or heat respectively.
    /// Any error leaves the particles, phase states and bonds unchanged.
    pub fn step(
        &mut self,
        dt: f64,
        gravity: DVec3,
        loads: &[DVec3],
        heat: &[f64],
    ) -> Result<Report, Error> {
        let n = self.current.points.len();
        if !dt.is_finite()
            || dt <= 0.0
            || !gravity.is_finite()
            || (!loads.is_empty() && loads.len() != n)
            || loads.iter().any(|v| !v.is_finite())
            || (!heat.is_empty() && heat.len() != n)
            || heat.iter().any(|v| !v.is_finite())
        {
            return Err(Error::InvalidInput);
        }
        let m = self.material;
        let mut report = Report {
            dt_limit: f64::INFINITY,
            ..Report::default()
        };
        self.trial.clone_from(&self.current);
        self.work.rebuild(m, &self.current)?;
        report.balance.before = self.work.energy(m, &self.current)?;
        self.work.transport(m, &mut self.trial, heat, dt, &mut report)?;
        report.balance.phase_work = self.work.equilibrate(m, &mut self.trial)?;
        report.dissolved = self.trial.dissolve();
        report.formed = self.work.nucleate(m, &mut self.trial, Some(&self.current));
        self.work.forces.fill(DVec3::ZERO);
        if !loads.is_empty() {
            self.work.forces.copy_from_slice(loads);
        }
        self.work.mechanics(m, &mut self.trial, dt, &mut report)?;
        for (i, p) in self.trial.points.iter_mut().enumerate() {
            p.velocity += dt * (gravity + self.work.forces[i] / m.mass());
            p.position += dt * p.velocity;
            if !p.velocity.is_finite() || !p.position.is_finite() {
                return Err(Error::NonFinite);
            }
            let external = gravity * m.mass() + loads.get(i).copied().unwrap_or_default();
            report.balance.external_work += external.dot(dt * p.velocity);
        }
        self.work.rebuild(m, &self.trial)?;
        let mut after = self.work.energy(m, &self.trial)?;
        if report.fracture_heat > 0.0 || report.balance.viscous_heat > 0.0 {
            for (p, q) in self.trial.points.iter_mut().zip(&self.work.heat) {
                p.enthalpy += q / m.mass();
            }
            report.balance.phase_work += self.work.equilibrate(m, &mut self.trial)?;
            report.dissolved += self.trial.dissolve();
            after = self.work.energy(m, &self.trial)?;
        }
        let ledger = &mut report.balance;
        ledger.after = after;
        ledger.fracture_loss = report.fracture_work - report.fracture_heat;
        ledger.residual =
            after.total() - ledger.before.total() - report.external_heat - ledger.external_work
                + ledger.fracture_loss;
        report.thermal_energy = after.thermal;
        for mix in &self.trial.mix {
            report.liquid_mass += mix.liquid * m.mass();
            report.gas_mass += mix.gas * m.mass();
            report.volume += mix.relative_volume * m.spacing.powi(3);
        }
        if !ledger.residual.is_finite()
            || !report.volume.is_finite()
            || !ledger.phase_work.is_finite()
            || !report.thermal_energy.is_finite()
            || !report.external_heat.is_finite()
            || !report.liquid_mass.is_finite()
            || !report.fracture_work.is_finite()
        {
            return Err(Error::NonFinite);
        }
        std::mem::swap(&mut self.current, &mut self.trial);
        Ok(report)
    }
}
