use crate::{DT, Material};
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub dt: f64,
    pub iterations: usize,
    pub bounce_threshold: f64,
    /// Zero disables sleeping.
    pub sleep_ticks: u32,
    pub max_ccd_steps: usize,
    pub floor: Option<Material>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            dt: DT,
            iterations: 12,
            bounce_threshold: 0.2,
            sleep_ticks: 120,
            max_ccd_steps: 8,
            floor: Some(Material {
                restitution: 1.0,
                friction: 0.8,
            }),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Statistics {
    pub requested_dt: f64,
    pub accepted_dt: f64,
    pub substeps: usize,
    pub candidates: usize,
    pub contacts: usize,
    pub warm_starts: usize,
    pub ccd_splits: usize,
    pub ccd_limit_reached: bool,
    pub islands: usize,
    pub sleeping: usize,
}
