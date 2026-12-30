//! Periodic liquid rim coupled to a prescribed retracting film front.
//! Each sector stores liquid, surfactant and tangential momentum per density.
use super::{BubbleDynamics, CapillaryShape, Front, PI, Rupture, TAU, rupture::LANES};
use glam::{DVec2, DVec3};

const STEPS: usize = 384;

#[derive(Clone, Copy, Debug)]
pub struct Droplet {
    pub birth: f64,
    /// Local stretching axis at detachment.
    pub axis: DVec3,
    pub center: DVec3,
    pub velocity: DVec3,
    pub volume: f64,
    pub surfactant: f64,
}

impl Droplet {
    pub fn radius(&self) -> f64 {
        (3. * self.volume / (4. * PI)).cbrt()
    }

    pub fn velocity_at(&self, time: f64) -> DVec3 {
        let age = (time - self.birth).max(0.);
        let decay = 2. * 1000. * self.radius().powi(2) / (9. * 1.81e-5);
        let weight = (-age / decay).exp();
        self.velocity * weight - DVec3::Z * (9.81 * decay * (1. - weight))
    }

    /// World-space trajectory with a linearized air-drag relaxation.
    pub fn position(&self, time: f64) -> DVec3 {
        let age = (time - self.birth).max(0.);
        let decay = 2. * 1000. * self.radius().powi(2) / (9. * 1.81e-5);
        let travel = -decay * (-age / decay).exp_m1();
        self.center + self.velocity * travel - DVec3::Z * (9.81 * decay * (age - travel))
    }
}

#[derive(Clone, Copy, Default)]
struct Sector {
    inventory: DVec2,
    momentum: f64,
    growth: f64,
    amplitude: f64,
}

struct Snapshot {
    cells: [Sector; LANES],
    swept: [DVec2; LANES],
    count: usize,
}

pub struct Breakup {
    front: Rupture,
    history: Vec<Snapshot>,
    drops: Vec<Droplet>,
}

pub struct RimState<'a> {
    pub front: Front,
    pub drops: &'a [Droplet],
    pub time: f64,
    density: [f64; LANES],
}

impl RimState<'_> {
    /// Relative cross-section weight. The mesher normalizes using actual
    /// edge lengths, including finite angular resolution and wave distortion.
    pub fn weight(&self, phi: f64) -> f64 {
        let x = phi.rem_euclid(TAU) * LANES as f64 / TAU;
        let a = x as usize % LANES;
        let b = (a + 1) % LANES;
        self.density[a] + x.fract() * (self.density[b] - self.density[a])
    }
}

fn positions(front: &Front, axes: DVec3, shape: CapillaryShape) -> [DVec3; LANES] {
    let u = front.axis.any_orthonormal_vector();
    let v = front.axis.cross(u);
    std::array::from_fn(|j| {
        let phi = TAU * j as f64 / LANES as f64;
        let (s, c) = front.angle_at(phi).sin_cos();
        let n = front.axis * c + (u * phi.cos() + v * phi.sin()) * s;
        axes * shape.surface(n).0
    })
}

fn up(j: usize) -> usize {
    (j + 1) % LANES
}

fn down(j: usize) -> usize {
    (j + LANES - 1) % LANES
}

fn length(points: &[DVec3; LANES], j: usize) -> f64 {
    0.5 * (points[j].distance(points[down(j)]) + points[j].distance(points[up(j)]))
}

// Long-wave Rayleigh-Plateau dispersion with viscous damping. Use the
// fastest inviscid mode k a = 1/sqrt(2) if it fits inside the sector.
fn growth_rate(radius: f64, k: f64, tension: f64, density: f64, viscosity: f64) -> f64 {
    let x = (k * radius).powi(2);
    if x >= 1. || radius <= 0. {
        return 0.;
    }
    let damping = 1.5 * viscosity / density * k * k;
    let drive = tension * x * (1. - x) / (2. * density * radius.powi(3));
    drive / ((drive + damping * damping).sqrt() + damping).max(1e-30)
}

fn transport(
    cells: &mut [Sector; LANES],
    points: &[DVec3; LANES],
    tension_over_density: f64,
    dt: f64,
) {
    let old = *cells;
    let mut pressure = [0.; LANES];
    for j in 0..LANES {
        let ds = length(points, j).max(1e-12);
        let radius = (old[j].inventory.x / (PI * ds)).sqrt();
        pressure[j] = tension_over_density / radius.max(1e-7);
    }
    for a in 0..LANES {
        let b = up(a);
        let dx = points[a].distance(points[b]).max(1e-12);
        let mass = old[a].inventory.x.min(old[b].inventory.x);
        if mass <= 0. {
            continue;
        }
        // Equal and opposite pressure impulses and donor-limited advection.
        let impulse = (pressure[a] - pressure[b]) * mass * dt / (2. * dx);
        cells[a].momentum -= impulse;
        cells[b].momentum += impulse;
        let speed = 0.5 * (old[a].momentum / old[a].inventory.x + old[b].momentum / old[b].inventory.x);
        let donor = if speed >= 0. {
            a
        } else {
            b
        };
        let fraction = (speed * dt / dx).clamp(-0.34, 0.34);
        let flux = old[donor].inventory * fraction;
        let momentum = old[donor].momentum * fraction;
        cells[a].inventory -= flux;
        cells[b].inventory += flux;
        cells[a].momentum -= momentum;
        cells[b].momentum += momentum;
    }
}

impl BubbleDynamics {
    /// Capture an open-film solution once. Replaying shutter samples reads
    /// immutable event history and never advances the closed gas model.
    pub fn breakup(&self, axis: DVec3, viscosity: f64) -> Breakup {
        assert!(viscosity > 0. && viscosity.is_finite());
        let front = self.puncture(axis);
        let state = self.state();
        let shape = self.shape();
        let density = self.film().parameters.density;
        let gamma = self.tension();
        let dt = front.duration() / STEPS as f64;
        assert!(dt > 0.);
        let mut history = Vec::with_capacity(STEPS + 1);
        let mut drops = Vec::new();
        let mut cells = [Sector::default(); LANES];
        let mut previous = front.sample(0.);
        let mut last = positions(&previous, state.axes, shape);
        history.push(Snapshot {
            cells,
            swept: previous.swept,
            count: 0,
        });
        for step in 1..=STEPS {
            let time = dt * step as f64;
            let sample = front.sample(time);
            let points = positions(&sample, state.axes, shape);
            for j in 0..LANES {
                cells[j].inventory += sample.swept[j] - previous.swept[j];
            }
            if step < STEPS {
                transport(&mut cells, &points, gamma / density, dt);
                for (j, cell) in cells.iter_mut().enumerate() {
                    let ds = length(&points, j);
                    let volume = cell.inventory.x;
                    let a = (volume / (PI * ds.max(1e-12))).sqrt();
                    if a < 1e-7 || ds < TAU * a {
                        continue;
                    }
                    let k = (0.5_f64.sqrt() / a).max(TAU / ds);
                    let omega = growth_rate(a, k, gamma, density, viscosity);
                    let speed = (points[j] - last[j]) / dt;
                    let tangent = (points[up(j)] - points[down(j)]).normalize_or_zero();
                    let outward = (points[j] / state.axes).normalize_or_zero();
                    let wavelength = TAU / k;
                    // A finite initial disturbance grows to one tube radius.
                    // The capillary time is integrated even across short steps.
                    let gradient = (sample.angle_at(TAU * up(j) as f64 / LANES as f64)
                        - sample.angle_at(TAU * down(j) as f64 / LANES as f64)).abs();
                    let seed = 0.003 + 0.08 * gradient.min(1.);
                    cell.growth += omega * dt;
                    cell.amplitude = seed * cell.growth.min(12.).exp();
                    if cell.amplitude < 1. {
                        continue;
                    }
                    let fraction = (wavelength / ds).min(0.38);
                    let fluid = cell.inventory * fraction;
                    let tangent_speed = cell.momentum / volume;
                    let capillary = (gamma / (density * a)).sqrt();
                    let velocity = self.velocity() + speed + tangent * tangent_speed + outward * capillary;
                    let drop = Droplet {
                        birth: time,
                        axis: tangent,
                        center: state.center + self.velocity() * time + points[j]
                            + outward * (a + (3. * fluid.x / (4. * PI)).cbrt()),
                        velocity,
                        volume: fluid.x,
                        surfactant: fluid.y,
                    };
                    drops.push(drop);
                    cell.inventory -= fluid;
                    cell.momentum -= fluid.x * tangent_speed;
                    cell.growth = 0.;
                    cell.amplitude = seed;
                }
            }
            history.push(Snapshot {
                cells,
                swept: sample.swept,
                count: drops.len(),
            });
            previous = sample;
            last = points;
        }
        Breakup {
            front,
            history,
            drops,
        }
    }
}

impl Breakup {
    pub fn duration(&self) -> f64 {
        self.front.duration()
    }

    pub fn sample(&self, seconds: f64) -> RimState<'_> {
        let mut front = self.front.sample(seconds);
        let mut index = ((seconds / self.duration()).clamp(0., 1.) * STEPS as f64) as usize;
        if index < STEPS && seconds >= self.duration() / STEPS as f64 * (index + 1) as f64 {
            index += 1;
        }
        let recorded = &self.history[index];
        let mut density = [0.; LANES];
        let mut rim = DVec2::ZERO;
        for (i, sector) in recorded.cells.iter().enumerate() {
            let v = sector.inventory + (front.swept[i] - recorded.swept[i]);
            density[i] = v.x * (1. + 0.55 * sector.amplitude);
            rim += v;
        }
        front.rim_volume = rim.x;
        front.rim_surfactant = rim.y;
        RimState {
            front,
            drops: &self.drops[..recorded.count],
            time: seconds,
            density,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viscosity_damps_unstable_modes_and_short_waves_do_not_grow() {
        let radius = 8e-5_f64;
        let k = 0.5_f64.sqrt() / radius;
        let water = growth_rate(radius, k, 0.032, 1000., 0.001);
        let viscous = growth_rate(radius, k, 0.032, 1000., 0.1);
        assert!(water > viscous && viscous > 0.);
        assert_eq!(growth_rate(radius, 1.01 / radius, 0.032, 1000., 0.001), 0.);
        assert_eq!(growth_rate(radius, k, 0., 1000., 0.001), 0.);
    }

    #[test]
    fn periodic_fluxes_preserve_tangential_momentum_and_both_inventories() {
        let mut cells = [Sector::default(); LANES];
        let mut points = [DVec3::ZERO; LANES];
        for j in 0..LANES {
            let phi = TAU * j as f64 / LANES as f64;
            points[j] = 0.01 * DVec3::new(phi.cos(), phi.sin(), 0.);
            cells[j].inventory = DVec2::new(1e-11 * (1. + 0.7 * phi.cos()), 1e-5 * (1. + 0.5 * phi.sin()));
            cells[j].momentum = 0.25 * cells[j].inventory.x;
        }
        let totals = |rim: &[Sector]| {
            rim.iter().map(|s| {
                s.inventory.extend(s.momentum)
            }).sum::<DVec3>()
        };
        let initial = totals(&cells);
        for _ in 0..100 {
            transport(&mut cells, &points, 0.032 / 1000., 2e-5);
        }
        assert!((totals(&cells) / initial - DVec3::ONE).abs().max_element() < 1e-12);
        for cell in cells {
            assert!(cell.inventory.min_element() > 0.);
        }
    }
}
