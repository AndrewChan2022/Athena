use super::{Cell, Error};

/// Illustrative single-step reaction in a constant-density carrier.
/// Ratios are kg per kg fuel, rate in 1/s, energy in J per kg fuel.
#[derive(Debug, Clone, Copy)]
pub struct Reaction {
    pub ignition: f64,
    pub rate: f64,
    pub oxidizer_ratio: f64,
    pub smoke_yield: f64,
    pub heat_release: f64,
}

impl Reaction {
    pub(super) fn validate(self) -> Result<(), Error> {
        if [self.ignition, self.rate, self.oxidizer_ratio, self.heat_release]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
            || !(0.0..=1.0).contains(&self.smoke_yield)
        {
            return Err(Error::InvalidInput);
        }
        Ok(())
    }

    pub(super) fn burn(self, cell: &mut Cell, dt: f64, capacity: f64) -> f64 {
        if cell.temperature < self.ignition || cell.fuel == 0.0 || cell.oxidizer == 0.0 {
            return 0.0;
        }
        let reacted = (-(-self.rate * dt).exp_m1() * cell.fuel).min(cell.oxidizer / self.oxidizer_ratio);
        cell.fuel -= reacted;
        cell.oxidizer = (cell.oxidizer - reacted * self.oxidizer_ratio).max(0.0);
        cell.smoke += reacted * self.smoke_yield;
        cell.products += reacted * (1.0 + self.oxidizer_ratio - self.smoke_yield);
        cell.temperature += reacted * self.heat_release / capacity;
        reacted
    }
}
