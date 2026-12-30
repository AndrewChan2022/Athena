//! Isothermal melting and freezing. Specific enthalpy is measured relative
//! to fully solid material at the melting point. SI units throughout.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curve {
    pub melting_point: f64,
    /// J/(kg K) below the melting point.
    pub solid_capacity: f64,
    /// J/(kg K) above the melting point.
    pub liquid_capacity: f64,
    /// J/kg required to melt a solid at its melting point.
    pub latent_heat: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State {
    pub temperature: f64,
    pub liquid_fraction: f64,
}

impl Curve {
    pub fn valid(self) -> bool {
        [self.melting_point, self.solid_capacity, self.liquid_capacity, self.latent_heat]
            .into_iter()
            .all(|x| x.is_normal() && x > 0.0)
    }

    /// Specify the melt fraction explicitly on the temperature plateau.
    pub fn enthalpy(self, state: State) -> Result<f64, super::Error> {
        let t = state.temperature;
        let f = state.liquid_fraction;
        if !self.valid()
            || !t.is_finite()
            || t <= 0.0
            || !(0.0..=1.0).contains(&f)
            || (t < self.melting_point && f != 0.0)
            || (t > self.melting_point && f != 1.0)
        {
            return Err(super::Error::InvalidState);
        }
        let capacity = if t <= self.melting_point {
            self.solid_capacity
        } else {
            self.liquid_capacity
        };
        let h = (t - self.melting_point) * capacity + f * self.latent_heat;
        self.state(h)?;
        Ok(h)
    }

    pub fn state(self, h: f64) -> Result<State, super::Error> {
        if !self.valid() || !h.is_finite() {
            return Err(super::Error::InvalidState);
        }
        let offset = if h < 0.0 {
            h / self.solid_capacity
        } else if h > self.latent_heat {
            (h - self.latent_heat) / self.liquid_capacity
        } else {
            0.0
        };
        let temperature = self.melting_point + offset;
        if !temperature.is_finite() || temperature <= 0.0 {
            return Err(super::Error::InvalidState);
        }
        Ok(State {
            temperature,
            liquid_fraction: (h / self.latent_heat).clamp(0.0, 1.0),
        })
    }
}

/// Second equilibrium plateau with fixed phase reference densities in kg/m³.
#[derive(Clone, Copy, Debug)]
pub struct Vapor {
    pub boiling_point: f64,
    pub latent_heat: f64,
    pub gas_capacity: f64,
    pub liquid_density: f64,
    pub gas_density: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mixture {
    pub solid: f64,
    pub liquid: f64,
    pub gas: f64,
    /// Specific volume divided by that of the unmelted solid.
    pub relative_volume: f64,
}

impl Curve {
    pub fn mixture(
        self,
        h: f64,
        density: f64,
        vapor: Option<Vapor>,
    ) -> Result<(State, Mixture), super::Error> {
        if !density.is_normal() || density <= 0.0 {
            return Err(super::Error::InvalidState);
        }
        let mut state = self.state(h)?;
        let solid = 1.0 - state.liquid_fraction;
        let mut gas = 0.0;
        let mut volume = 1.0;
        if let Some(v) = vapor {
            let start = self.latent_heat + (v.boiling_point - self.melting_point) * self.liquid_capacity;
            let end = start + v.latent_heat;
            if v.boiling_point <= self.melting_point
                || !end.is_finite()
                || end <= start
                || [v.liquid_density, v.gas_density, v.gas_capacity, v.latent_heat]
                    .iter()
                    .any(|x| !x.is_normal() || *x <= 0.0)
            {
                return Err(super::Error::InvalidState);
            }
            if h >= start {
                gas = if h >= end {
                    1.0
                } else {
                    (h - start) / v.latent_heat
                };
                state.temperature = v.boiling_point + (h - end).max(0.0) / v.gas_capacity;
                state.liquid_fraction = 1.0 - gas;
            }
            volume = solid + density * (state.liquid_fraction / v.liquid_density + gas / v.gas_density);
        }
        if !volume.is_normal() || !state.temperature.is_finite() {
            return Err(super::Error::InvalidState);
        }
        Ok((
            state,
            Mixture {
                solid,
                liquid: state.liquid_fraction,
                gas,
                relative_volume: volume,
            },
        ))
    }
}
