//! Stored energy and exchange at fixed geometry, in joules.
use super::{Error, Frame, Material, Workspace, solid_weight};

#[derive(Clone, Copy, Default, Debug)]
pub struct Energy {
    pub kinetic: f64,
    pub cohesive: f64,
    pub contact: f64,
    pub compression: f64,
    pub thermal: f64,
}

impl Energy {
    pub fn potential(self) -> f64 {
        self.cohesive + self.contact + self.compression
    }

    pub fn total(self) -> f64 {
        self.kinetic + self.potential() + self.thermal
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Balance {
    pub before: Energy,
    pub after: Energy,
    /// Signed work by loads and gravity over actual displacement.
    pub external_work: f64,
    /// Energy transferred from thermal to mechanical storage at fixed geometry.
    pub phase_work: f64,
    pub viscous_heat: f64,
    pub fracture_loss: f64,
    /// Uncompensated integration and splitting error.
    pub residual: f64,
}

// Integral of the clamped polytropic pressure coefficient with respect
// to density ratio. Use the same derivative in the force calculation.
pub(super) fn compression(r: f64, c: f64, gas: f64) -> (f64, f64) {
    if r <= 1.0 {
        return (0.0, 0.0);
    }
    let liquid_energy = c * c * ((r.powi(6) - 1.0) / 6.0 + 1.0 / r - 1.0) / 7.0;
    let liquid_pressure = crate::sph::tait(r, c);
    if gas == 0.0 {
        return (liquid_energy.max(0.0), liquid_pressure);
    }
    let vapor_energy = c * c * ((r.powf(0.4) - 1.0) / 0.4 + 1.0 / r - 1.0) / 1.4;
    let vapor_pressure = c * c * (r.powf(1.4) - 1.0) / (1.4 * r * r);
    (
        ((1.0 - gas) * liquid_energy + gas * vapor_energy).max(0.0),
        (1.0 - gas) * liquid_pressure + gas * vapor_pressure,
    )
}

impl Workspace {
    /// Assign half of each pair potential to each endpoint. Store pressure
    /// coefficients in density for the following mechanics pass.
    pub(super) fn energy(&mut self, m: Material, frame: &Frame) -> Result<Energy, Error> {
        let mut e = Energy::default();
        self.local.fill(0.0);
        for (i, p) in frame.points.iter().enumerate() {
            e.thermal += m.mass() * p.enthalpy;
            e.kinetic += 0.5 * m.mass() * p.velocity.length_squared();
            self.density[i] = self.scale * frame.mix[i].relative_volume;
        }
        for b in &frame.bonds {
            let [i, j] = b.ends;
            let gap = frame.points[i].position.distance(frame.points[j].position) - b.rest;
            let energy = 0.5
                * m.cohesion.stiffness
                * (1.0 - b.damage)
                * gap
                * gap
                * solid_weight(&frame.mix, i, j);
            e.cohesive += energy;
            self.local[i] += 0.5 * energy;
            self.local[j] += 0.5 * energy;
        }
        for pair in &self.pairs {
            let (i, j) = (pair.i, pair.j);
            let solid = solid_weight(&frame.mix, i, j);
            let overlap = (m.spacing - pair.length).max(0.0);
            let energy = 0.5 * m.cohesion.contact_stiffness * solid * overlap * overlap;
            e.contact += energy;
            self.local[i] += 0.5 * energy;
            self.local[j] += 0.5 * energy;
            let w = pair.weight * (1.0 - solid);
            self.density[i] += w * frame.mix[j].relative_volume;
            self.density[j] += w * frame.mix[i].relative_volume;
        }
        self.acoustic = 0.0;
        for (i, rho) in self.density.iter_mut().enumerate() {
            let gas = frame.mix[i].gas;
            let (potential, pressure) = compression(*rho, m.sound_speed, gas);
            // Exclude the isolated marker's self term from stored pair energy.
            let reference = self.scale * frame.mix[i].relative_volume;
            let potential = potential - compression(reference, m.sound_speed, gas).0;
            let r = rho.max(1.0);
            let tangent = (1.0 - gas) * r.powi(6) + gas * r.powf(0.4);
            self.acoustic = self.acoustic.max(m.sound_speed * tangent.sqrt());
            *rho = pressure;
            e.compression += m.mass() * potential;
            self.local[i] += m.mass() * potential;
        }
        if !e.total().is_finite() || !self.acoustic.is_finite() {
            return Err(Error::NonFinite);
        }
        Ok(e)
    }

    /// Conserve local enthalpy plus stored mechanical energy during a change
    /// of phase. Refuse a nonconverged trial instead of hiding a correction in
    /// the energy residual. Newly nucleated bonds have zero potential.
    pub(super) fn equilibrate(&mut self, m: Material, frame: &mut Frame) -> Result<f64, Error> {
        self.targets.clear();
        for (p, &u) in frame.points.iter().zip(&self.local) {
            self.targets.push((p.enthalpy, u));
        }
        for _ in 0..32 {
            frame.refresh(m.curve)?;
            self.energy(m, frame)?;
            let mut work = 0.0;
            let mut converged = true;
            for (i, p) in frame.points.iter_mut().enumerate() {
                let (initial, old) = self.targets[i];
                let change = self.local[i] - old;
                let h = initial - change / m.mass();
                work += change;
                if (h - p.enthalpy).abs() > 1e-14 * (1.0 + h.abs()) {
                    p.enthalpy = h;
                    converged = false;
                }
            }
            if converged {
                return Ok(work);
            }
        }
        Err(Error::PhaseEquilibrium)
    }
}
