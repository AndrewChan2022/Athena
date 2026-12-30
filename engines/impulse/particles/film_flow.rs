//! Conservative surface transport in SI units on a sphere or evolving spheroid.
#[path = "film_dynamics.rs"]
mod dynamics;
#[path = "film_drying.rs"]
mod drying;
pub use drying::Drying;
#[path = "film_modes.rs"]
mod modes;
#[path = "film_rupture.rs"]
mod rupture;
#[path = "film_rim.rs"]
mod rim;
pub use rim::{Breakup, Droplet, RimState};
pub use rupture::{Front, Rupture};
pub use modes::CapillaryShape;
pub use dynamics::{FoamNetwork, FoamSettings, BubbleDynamics, Gas, SurfaceState};
use glam::{DVec2, DVec3};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy)]
pub struct FilmParameters {
    pub radius: f64,
    pub density: f64,
    pub gravity: f64,
    /// Effective resistance to tangential motion, kg / (m² s).
    pub drag: f64,
    /// Minus the slope of tension vs relative surface concentration, N/m.
    pub elasticity: f64,
    /// Imposed differential rotation about Z in radians/s at the north pole.
    pub shear: f64,
}

struct Face {
    a: usize,
    b: usize,
    // Next upstream cell for each flow direction. Repeat the end cell at a pole.
    outer: [usize; 2],
    marangoni: f64,
    drainage: f64,
    drift: f64,
    rate: f64,
    // Streamfunction endpoints in the reference parametrization.
    corners: [usize; 2],
    conductance: f64,
    height_scale: f64,
}

/// Rows are uniform in reference normal.z, columns in longitude from -pi.
/// Store liquid volume and surfactant per unit reference area. Divide by
/// the current area ratio to recover physical thickness and coverage.
pub struct FilmFlow {
    cells: Vec<DVec2>,
    directions: Vec<DVec3>,
    faces: Vec<Face>,
    outgoing: Vec<f64>,
    next: Vec<DVec2>,
    // Volume-weighted log disturbance amplitude, advected with the liquid.
    growth: Vec<f64>,
    next_growth: Vec<f64>,
    area: f64,
    parameters: FilmParameters,
    size: [usize; 2],
    inverse_area_ratio: Vec<f64>,
    corners: Vec<DVec3>,
    stream: Vec<f64>,
}

impl FilmFlow {
    pub fn new(
        [width, height]: [usize; 2],
        p: FilmParameters,
        mut initial: impl FnMut(DVec3) -> (f64, f64),
    ) -> Self {
        assert!(width >= 3 && height >= 2);
        for value in [p.radius, p.density, p.drag] {
            assert!(value.is_finite() && value > 0.);
        }
        assert!(p.gravity.is_finite() && p.shear.is_finite());
        assert!(p.elasticity.is_finite() && p.elasticity >= 0.);
        let dphi = TAU / width as f64;
        let dz = 2. / height as f64;
        let mut corners = Vec::with_capacity(width * (height + 1));
        for y in 0..=height {
            let z = y as f64 * dz - 1.;
            let r = (1. - z * z).max(0.).sqrt();
            for x in 0..width {
                let phi = x as f64 * dphi - PI;
                corners.push(DVec3::new(r * phi.cos(), r * phi.sin(), z));
            }
        }
        let mut directions = Vec::with_capacity(width * height);
        let mut cells = Vec::with_capacity(width * height);
        let mut faces = Vec::with_capacity(2 * width * height);
        // Two free interfaces contribute gradients of surface tension.
        let diffusion = 2. * p.elasticity / (p.drag * p.radius.powi(2));
        for y in 0..height {
            let z = (y as f64 + 0.5) * dz - 1.;
            let r = (1. - z * z).sqrt();
            for x in 0..width {
                let phi = (x as f64 + 0.5) * dphi - PI;
                let direction = DVec3::new(r * phi.cos(), r * phi.sin(), z);
                directions.push(direction);
                let (h, coverage) = initial(direction);
                assert!(h.is_finite() && h >= 0.);
                assert!(coverage.is_finite() && coverage >= 0.);
                let a = cells.len();
                cells.push(DVec2::new(h, coverage));
                let east = y * width + (x + 1) % width;
                faces.push(Face {
                    a,
                    b: east,
                    outer: [y * width + (x + width - 1) % width, y * width + (x + 2) % width],
                    corners: [east, east + width],
                    conductance: 1.,
                    height_scale: 1.,
                    marangoni: diffusion / (r * dphi).powi(2),
                    drainage: 0.,
                    drift: p.shear * z / dphi,
                    rate: 0.,
                });
                // Polar faces have zero length. The metric factor for the
                // gradient in z is also needed for tangential gravity.
                if y + 1 < height {
                    let metric = 1. - (z + dz * 0.5).powi(2);
                    faces.push(Face {
                        a,
                        b: a + width,
                        outer: [y.saturating_sub(1) * width + x, (y + 2).min(height - 1) * width + x],
                        corners: [east + width, a + width],
                        conductance: 1.,
                        height_scale: 1.,
                        marangoni: metric * diffusion / dz.powi(2),
                        drainage: metric * p.density * p.gravity / (p.drag * p.radius * dz),
                        drift: 0.,
                        rate: 0.,
                    });
                }
            }
        }
        Self {
            parameters: p,
            size: [width, height],
            inverse_area_ratio: vec![1.; cells.len()],
            stream: vec![0.; corners.len()],
            corners,
            faces,
            outgoing: vec![0.; cells.len()],
            next: cells.clone(),
            growth: Vec::new(),
            next_growth: Vec::new(),
            cells,
            directions,
            area: p.radius.powi(2) * dz * dphi,
        }
    }

    pub fn thickness(&self) -> impl Iterator<Item = f64> + '_ {
        self.cells.iter().zip(&self.inverse_area_ratio).map(|(cell, scale)| {
            cell.x * scale
        })
    }

    pub fn liquid_volume(&self) -> f64 {
        self.area * self.cells.iter().copied().sum::<DVec2>().x
    }

    pub fn surfactant_integral(&self) -> f64 {
        self.area * self.cells.iter().copied().sum::<DVec2>().y
    }

    pub fn advance(&mut self, mut seconds: f64) {
        assert!(seconds.is_finite() && seconds >= 0.);
        while seconds > 0. {
            self.outgoing.fill(0.);
            for face in &mut self.faces {
                let sa = self.inverse_area_ratio[face.a];
                let sb = self.inverse_area_ratio[face.b];
                let a = self.cells[face.a] * sa;
                let b = self.cells[face.b] * sb;
                let upstream = if face.drainage >= 0. {
                    b.x
                } else {
                    a.x
                };
                let circulating = self.stream[face.corners[1]] - self.stream[face.corners[0]];
                let stress = face.marangoni * (a.y - b.y) - face.drainage * face.height_scale * upstream;
                let flux = face.drift + circulating + face.conductance * stress;
                face.rate = if flux >= 0. {
                    flux * sa
                } else {
                    flux * sb
                };
                // Bound donor loss plus the explicit diffusion rate even
                // for nearly uniform coverage.
                let rate = face.marangoni * face.conductance * a.y.max(b.y) * sa.max(sb);
                self.outgoing[face.a] += face.rate.max(0.) + rate;
                self.outgoing[face.b] += (-face.rate).max(0.) + rate;
            }
            let limit = self.outgoing.iter().copied().fold(0., f64::max);
            let dt = seconds.min(0.8 / limit);
            assert!(seconds - dt < seconds, "film timestep underflow");
            self.next.copy_from_slice(&self.cells);
            self.next_growth.copy_from_slice(&self.growth);
            for face in &self.faces {
                let (up, donor, down) = if face.rate >= 0. {
                    (face.outer[0], face.a, face.b)
                } else {
                    (face.outer[1], face.b, face.a)
                };
                // Minmod reconstruction limits the loss of small interference
                // bands. Reconstruct physical thickness on the changing area,
                // leaving the surfactant diffusion flux and its CFL intact.
                let h = self.cells[donor].x * self.inverse_area_ratio[donor];
                let left = h - self.cells[up].x * self.inverse_area_ratio[up];
                let right = self.cells[down].x * self.inverse_area_ratio[down] - h;
                let mut state = self.cells[donor];
                if left * right > 0. {
                    let slope = left.abs().min(right.abs()).copysign(left);
                    // With total Courant number c <= 0.8 the maximum donor
                    // loss is c * (1 + (1 - c)/2), strictly below one.
                    let c = dt * self.outgoing[donor];
                    state.x += 0.5 * (1. - c) * slope / self.inverse_area_ratio[donor];
                }
                let flux = state * (dt * face.rate);
                if !self.growth.is_empty() {
                    let advected = flux.x * self.growth[donor] / self.cells[donor].x.max(f64::MIN_POSITIVE);
                    self.next_growth[face.a] -= advected;
                    self.next_growth[face.b] += advected;
                }
                self.next[face.a] -= flux;
                self.next[face.b] += flux;
            }
            std::mem::swap(&mut self.growth, &mut self.next_growth);
            std::mem::swap(&mut self.cells, &mut self.next);
            seconds -= dt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMETERS: FilmParameters = FilmParameters {
        radius: 0.012,
        density: 1000.,
        gravity: 9.81,
        drag: 2.,
        elasticity: 4e-6,
        shear: 0.8,
    };

    #[test]
    fn shear_advects_a_periodic_band_without_smearing_the_crest() {
        let p = FilmParameters {
            gravity: 0.,
            elasticity: 0.,
            shear: 2.,
            ..PARAMETERS
        };
        let mut film = FilmFlow::new([96, 2], p, |n| {
            (1e-7 * (1. + (4. * n.y.atan2(n.x)).cos()), 1.)
        });
        let initial = film.cells.clone();
        film.advance(TAU / 4.);
        let mut peak = 0.0_f64;
        let mut error = 0.;
        for (a, b) in film.cells.iter().zip(initial) {
            peak = peak.max(a.x);
            assert!((0.0..=2e-7).contains(&a.x));
            error += (a.x - b.x).abs();
        }
        assert!(peak > 1.90e-7);
        assert!(error / (film.cells.len() as f64) < 0.045e-7);
    }

    #[test]
    fn drainage_conserves_liquid_and_surfactant() {
        let mut film = FilmFlow::new([32, 16], PARAMETERS, |n| {
            (4e-7 * (1. + 0.35 * n.x), 1. + 0.12 * n.y)
        });
        let volume = film.liquid_volume();
        film.advance(0.8);
        assert!((film.liquid_volume() / volume - 1.).abs() < 1e-12);
        let mut total = 0.;
        let mut moment = 0.;
        for (i, c) in film.cells.iter().enumerate() {
            assert!(c.is_finite() && c.min_element() > 0.);
            total += c.y;
            moment += c.x * ((i / 32) as f64 - 7.5);
        }
        assert!((total - 512.).abs() < 1e-10);
        assert!(moment < -1e-5);
    }

    #[test]
    fn marangoni_relaxes_coverage_without_gravity() {
        let p = FilmParameters {
            gravity: 0.,
            shear: 0.,
            ..PARAMETERS
        };
        let mut film = FilmFlow::new([24, 12], p, |n| {
            (4e-7, 1. + 0.2 * n.y)
        });
        let initial = film.cells.clone();
        let variance = |cells: &[DVec2]| {
            cells.iter().map(|c| {
                (c.y - 1.).powi(2)
            }).sum::<f64>()
        };
        film.advance(1.);
        assert!(variance(&film.cells) < 0.95 * variance(&initial));
        // At the equator, the least covered cell draws in liquid from
        // its neighbors while the most covered cell loses liquid.
        let low = 6 * 24 + 5;
        let high = 6 * 24 + 17;
        assert!(film.cells[low].x > initial[low].x);
        assert!(film.cells[high].x < initial[high].x);
        let mut still = FilmFlow::new([24, 12], p, |_| {
            (4e-7, 1.)
        });
        still.advance(1.);
        assert!(still.thickness().all(|h| {
            h == 4e-7
        }));
    }
}
