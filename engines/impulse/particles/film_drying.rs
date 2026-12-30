//! Isothermal evaporation and a local linear thin-film instability.
//! All quantities are SI. Material constants are inputs, not a lifetime fit.
use super::{FilmFlow, PI};
use glam::DVec3;

#[derive(Clone, Copy)]
pub struct Drying {
    pub relative_humidity: f64,
    pub saturated_vapor_density: f64,
    pub transfer_velocity: f64,
    pub hamaker: f64,
    pub viscosity: f64,
    pub seed_m: f64,
}

impl FilmFlow {
    pub(super) fn dry(&mut self, dt: f64, tension: f64, air: Drying) -> Option<DVec3> {
        assert!(dt.is_finite() && dt > 0.);
        assert!((0.0..=1.0).contains(&air.relative_humidity));
        assert!(air.seed_m > 0. && air.viscosity > 0.);
        assert!(air.saturated_vapor_density >= 0. && air.transfer_velocity >= 0.);
        assert!(air.hamaker >= 0.);
        let flux = air.transfer_velocity * (1. - air.relative_humidity) * air.saturated_vapor_density;
        let loss = dt * flux / self.parameters.density;
        let mut failure = None;
        let mut maximum = 0.;
        if self.growth.is_empty() {
            self.growth.resize(self.cells.len(), 0.);
            self.next_growth.resize(self.cells.len(), 0.);
        }
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let scale = self.inverse_area_ratio[i];
            let before = cell.x * scale;
            let after = (before - loss).max(air.seed_m.min(before));
            let old = self.growth[i] / cell.x.max(f64::MIN_POSITIVE);
            // Fastest unstable mode of a viscous sheet with attractive
            // disjoining pressure, mobility h^3/(3 mu) and capillary smoothing.
            let h = (0.5 * (before + after)).max(air.seed_m);
            let rate = air.hamaker.powi(2) / (48. * PI * PI * air.viscosity * tension * h.powi(5));
            let amplification = old + rate * dt;
            cell.x = after / scale;
            self.growth[i] = cell.x * amplification;
            // Break when the disturbance reaches the remaining thickness.
            let margin = amplification - (after.max(air.seed_m) / air.seed_m).ln();
            if margin >= maximum {
                maximum = margin;
                failure = Some(self.directions[i]);
            }
        }
        failure
    }
}
