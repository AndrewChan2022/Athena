//! Lumped thermal bodies. Temperature in K, heat capacity in J/K.
pub mod phase;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    temperature: f64,
    capacity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidState,
    InvalidContact,
}

impl Body {
    pub fn new(temperature: f64, capacity: f64) -> Result<Self, Error> {
        if !temperature.is_finite() || !capacity.is_normal() || temperature <= 0.0 || capacity <= 0.0 {
            return Err(Error::InvalidState);
        }
        Ok(Self {
            temperature,
            capacity,
        })
    }

    pub fn temperature(self) -> f64 {
        self.temperature
    }

    pub fn capacity(self) -> f64 {
        self.capacity
    }

    pub fn add_heat(&mut self, joules: f64) -> Result<(), Error> {
        *self = Self::new(self.temperature + joules / self.capacity, self.capacity)?;
        Ok(())
    }

    /// Exact two-capacity conduction over dt. Return heat delivered to other.
    pub fn exchange(&mut self, other: &mut Self, conductance: f64, dt: f64) -> Result<f64, Error> {
        if !dt.is_finite() || dt <= 0.0 || !conductance.is_finite() || conductance < 0.0 {
            return Err(Error::InvalidContact);
        }
        let inverse = 1.0 / self.capacity + 1.0 / other.capacity;
        let fraction = -(-inverse * conductance * dt).exp_m1();
        let q = (self.temperature - other.temperature) * fraction / inverse;
        let a = Self::new(self.temperature - q / self.capacity, self.capacity)?;
        let b = Self::new(other.temperature + q / other.capacity, other.capacity)?;
        *self = a;
        *other = b;
        Ok(q)
    }
}
