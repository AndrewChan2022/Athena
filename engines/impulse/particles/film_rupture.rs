//! Taylor-Culick retraction on a frozen, deformed coating. Each meridian
//! integrates local travel time and swept inventories from the puncture.
use super::{BubbleDynamics, CapillaryShape, FilmFlow, PI, TAU};
use glam::DVec3;

const BANDS: usize = 96;
pub(super) const LANES: usize = 64;

#[derive(Clone, Copy, Default)]
struct Band {
    time: f64,
    liquid: f64,
    soap: f64,
}

pub struct Rupture {
    axis: DVec3,
    lanes: Vec<[Band; BANDS]>,
    duration: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Front {
    pub axis: DVec3,
    pub angle: f64,
    pub rim_volume: f64,
    pub film_volume: f64,
    pub rim_surfactant: f64,
    pub film_surfactant: f64,
    angles: [f64; LANES],
    pub(super) swept: [glam::DVec2; LANES],
}

impl Front {
    /// Longitude measured from axis.any_orthonormal_vector().
    pub fn angle_at(&self, phi: f64) -> f64 {
        let x = phi.rem_euclid(TAU) * LANES as f64 / TAU;
        let i = x as usize % LANES;
        self.angles[i] + x.fract() * (self.angles[(i + 1) % LANES] - self.angles[i])
    }

    pub fn tube_radius(&self, perimeter: f64) -> f64 {
        assert!(perimeter.is_finite() && perimeter > 0.);
        (self.rim_volume / (PI * perimeter)).sqrt()
    }
}

impl BubbleDynamics {
    /// Switch from the sealed gas model to this open-sheet solution.
    pub fn puncture(&self, axis: DVec3) -> Rupture {
        Rupture::new(self.film(), axis, self.state().axes, self.shape(), self.tension())
    }

    pub fn rupture_below(&self, threshold_m: f64) -> Option<Rupture> {
        assert!(threshold_m.is_finite() && threshold_m >= 0.);
        let flow = self.film();
        let (index, h) = flow.thickness().enumerate().min_by(|a, b| {
            a.1.total_cmp(&b.1)
        })?;
        if h <= threshold_m {
            return Some(self.puncture(flow.directions[index]));
        }
        None
    }
}

impl FilmFlow {
    // Interpolate physical thickness and both conserved densities from
    // the periodic equal-area chart at a reference direction.
    fn coating(&self, n: DVec3) -> DVec3 {
        let [w, h] = self.size;
        let x = (n.y.atan2(n.x) / TAU + 0.5) * w as f64 - 0.5;
        let y = ((n.z + 1.) * 0.5 * h as f64 - 0.5).clamp(0., (h - 1) as f64);
        let col = (x.floor() as isize).rem_euclid(w as isize) as usize;
        let fetch = |i: usize| {
            let cell = self.cells[i];
            DVec3::new(cell.x * self.inverse_area_ratio[i], cell.x, cell.y)
        };
        let row = |r: usize| {
            fetch(r * w + col).lerp(fetch(r * w + (col + 1) % w), x - x.floor())
        };
        row(y as usize).lerp(row((y as usize + 1).min(h - 1)), y.fract())
    }
}

impl Rupture {
    fn new(flow: &FilmFlow, axis: DVec3, axes: DVec3, shape: CapillaryShape, tension: f64) -> Self {
        assert!(axis.is_normalized());
        let mut lanes = vec![[Band::default(); BANDS]; LANES];
        let step = PI / BANDS as f64;
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let mut totals = DVec3::ZERO;
        for (j, lane) in lanes.iter_mut().enumerate() {
            let (s, c) = (TAU * j as f64 / LANES as f64).sin_cos();
            let radial = u * c + v * s;
            let direction = |theta: f64| {
                axis * theta.cos() + radial * theta.sin()
            };
            let mut sum = DVec3::ZERO;
            for (i, band) in lane.iter_mut().enumerate() {
                let theta = step * (i as f64 + 0.5);
                let n = direction(theta);
                let coating = flow.coating(n);
                let (point, area) = shape.surface(n);
                let tangent = direction(theta + PI / 2.);
                // Differentiate the radial graph along this meridian.
                let derivative = tangent * point.length() - point * (area.dot(tangent) / area.dot(n));
                let distance = (axes * derivative).length() * step;
                // U^2 = 2 gamma / (rho h). Liquid and surfactant densities
                // live in the reference chart, so integrate over solid angle.
                let span = (step * i as f64).cos() - (step * (i + 1) as f64).cos();
                sum.x += distance * (flow.parameters.density * coating.x / (2. * tension)).sqrt();
                sum.y += span * coating.y;
                sum.z += span * coating.z;
                *band = Band {
                    time: sum.x,
                    liquid: sum.y,
                    soap: sum.z,
                };
            }
            totals += sum;
        }
        // A single connected rim closes at one antipode. Rescale each
        // meridian to the average closure time, then smooth the arrival
        // times across neighboring lanes. This is a reduced rim coupling.
        let duration = totals.x / LANES as f64;
        let mass = flow.liquid_volume() / totals.y.max(f64::MIN_POSITIVE);
        let surfactant = flow.surfactant_integral() / totals.z.max(f64::MIN_POSITIVE);
        for lane in &mut lanes {
            let time = lane[BANDS - 1].time;
            for (i, band) in lane.iter_mut().enumerate() {
                if time > 0. {
                    band.time *= duration / time;
                } else {
                    band.time = duration * (i + 1) as f64 / BANDS as f64;
                }
                band.liquid *= mass;
                band.soap *= surfactant;
            }
        }
        let original = lanes.clone();
        for (j, lane) in lanes.iter_mut().enumerate() {
            for (i, band) in lane.iter_mut().enumerate() {
                let a = original[(j + LANES - 1) % LANES][i].time;
                let b = original[(j + 1) % LANES][i].time;
                band.time = 0.5 * band.time + 0.25 * (a + b);
            }
            lane[BANDS - 1].time = duration;
        }
        Self {
            axis,
            lanes,
            duration,
        }
    }

    pub fn duration(&self) -> f64 {
        self.duration
    }

    /// Random-access front evaluation within a shutter or solver step.
    pub fn sample(&self, seconds: f64) -> Front {
        assert!(seconds.is_finite());
        let time = seconds.clamp(0., self.duration);
        let mut front = Front {
            axis: self.axis,
            angle: 0.,
            angles: [0.; LANES],
            swept: [glam::DVec2::ZERO; LANES],
            rim_volume: 0.,
            film_volume: 0.,
            rim_surfactant: 0.,
            film_surfactant: 0.,
        };
        let step = PI / BANDS as f64;
        for (j, lane) in self.lanes.iter().enumerate() {
            let index = lane.partition_point(|b| {
                b.time <= time
            }).min(BANDS - 1);
            let a = if index == 0 {
                Band::default()
            } else {
                lane[index - 1]
            };
            let b = lane[index];
            let fraction = if b.time > a.time {
                (time - a.time) / (b.time - a.time)
            } else {
                1.
            };
            let start = index as f64 * step;
            let angle = ((index as f64 + fraction) * step).min(PI);
            let swept = ((start.cos() - angle.cos()) / (start.cos() - (start + step).cos())).clamp(0., 1.);
            let liquid = a.liquid + swept * (b.liquid - a.liquid);
            let soap = a.soap + swept * (b.soap - a.soap);
            front.swept[j] = glam::DVec2::new(liquid, soap);
            front.angles[j] = angle;
            front.angle += angle / LANES as f64;
            front.rim_volume += liquid;
            front.rim_surfactant += soap;
            front.film_volume += lane[BANDS - 1].liquid - liquid;
            front.film_surfactant += lane[BANDS - 1].soap - soap;
        }
        front
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::FilmParameters;

    #[test]
    fn constant_sheet_matches_cap_area_speed_and_mass() {
        let p = FilmParameters {
            radius: 0.03,
            density: 1000.,
            gravity: 0.,
            drag: 2.,
            elasticity: 0.,
            shear: 0.,
        };
        let film = FilmFlow::new([64, 32], p, |_| {
            (4e-7, 1.)
        });
        let hole = Rupture::new(&film, DVec3::Z, DVec3::splat(p.radius), Default::default(), 0.032);
        let time = PI * p.radius / (0.064_f64 / 0.0004).sqrt();
        assert!((hole.duration() - time).abs() < 1e-12);
        for i in 0..=120 {
            let t = f64::from(i) / 120.;
            let front = hole.sample(time * t);
            let fraction = 0.5 * (1. - (PI * t).cos());
            let total = front.rim_volume + front.film_volume;
            assert!((front.rim_volume / total - fraction).abs() < 1e-11);
            assert!((total / film.liquid_volume() - 1.).abs() < 1e-11);
            let soap = front.rim_surfactant + front.film_surfactant;
            assert!((soap / film.surfactant_integral() - 1.).abs() < 1e-11);
        }
    }

    #[test]
    fn thinner_sector_retracts_faster() {
        let p = FilmParameters {
            radius: 0.03,
            density: 1000.,
            gravity: 0.,
            drag: 2.,
            elasticity: 0.,
            shear: 0.,
        };
        let film = FilmFlow::new([128, 64], p, |n| {
            (4e-7 * (1. + 0.65 * n.x * n.z), 1. + 0.2 * n.x)
        });
        let hole = Rupture::new(&film, DVec3::Z, DVec3::splat(p.radius), Default::default(), 0.032);
        let mut previous = 0.;
        for i in 0..=100 {
            let state = hole.sample(hole.duration() * f64::from(i) / 100.);
            assert!(state.rim_volume >= previous);
            previous = state.rim_volume;
            assert!(((state.rim_volume + state.film_volume) / film.liquid_volume() - 1.).abs() < 1e-10);
            if i == 50 {
                let east = DVec3::Z.any_orthonormal_vector();
                let phi = DVec3::Z.cross(east).x.atan2(east.x);
                assert!(state.angle_at(phi) < state.angle_at(phi + PI) - 0.08);
            }
        }
        assert!((previous / film.liquid_volume() - 1.).abs() < 1e-10);
    }
}
