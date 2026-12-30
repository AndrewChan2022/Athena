//! Lowest quadrupole mode of a thin soap film. Two interfaces supply tension.
#[path = "film_flow.rs"]
mod flow;
#[path = "film_ligament.rs"]
mod ligament;
pub use ligament::{Ligament, LigamentSpray, Packet};
use crate::DT;
pub use flow::{
    Breakup, BubbleDynamics, CapillaryShape, Droplet, Drying, FilmFlow, FilmParameters, Front,
    FoamNetwork, FoamSettings, Gas, RimState, Rupture, SurfaceState,
};
use std::f64::consts::PI;

pub struct SoapFilm {
    pub radius: f64,
    pub strain: f64,
    pub rate: f64,
    pub tension: f64,
    pub effective_mass: f64,
}

impl SoapFilm {
    pub fn step(&mut self) {
        // Near a sphere, A = 4 pi r² (1 + 2 strain² / 5 + ...).
        let stiffness = 6.4 * PI * self.tension / self.effective_mass;
        self.rate -= (stiffness * self.strain + 1.6 * self.rate) * DT;
        self.strain += self.rate * DT;
    }

    pub fn axes(&self) -> (f64, f64) {
        let scale = self.strain.exp();
        (self.radius / scale.sqrt(), self.radius * scale)
    }
}
