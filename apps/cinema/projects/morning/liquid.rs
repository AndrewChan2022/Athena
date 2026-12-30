//! Particle state is kept in fixed launch order so every marker retains its material label.
use anyhow::{Result, ensure};
use glam::Vec3;
use athena_prism::capture::Headless;
use impulse_fields::{
    grid::{Domain, Grid, Method, MovingSphere, PressureSettings, spray::Ligaments},
    particles::{Particle, ParticlePool},
};

const SIDE: u32 = 64;
const DEPTH: u32 = 12;
pub(super) const FLOOR: f32 = -(DEPTH as f32) * DX;
pub const DX: f32 = 0.035;
pub const DT: f32 = 1. / 600.;
pub const HALF: f32 = SIDE as f32 * DX * 0.5;
pub const RADIUS: f32 = 0.17;
// Time is accounted in exact binary fractions of a publication tick.
const PARTS: u32 = 8;
pub(super) const SPEED: f32 = 9.5;
const BED: f32 = RADIUS + FLOOR + 0.5 * DX;
const GLASS_DENSITY: f32 = 2400.;
const LIQUID_DENSITY: f32 = 1000.;
const FOCUS_EXPONENT: f64 = 0.12;
pub const KINEMATIC_VISCOSITY: f32 = 0.00025;
pub const TENSION_OVER_DENSITY: f32 = 0.006;

/// Hold slow motion through the crown and ease back toward real time for
/// the collapse. The integrator always advances in whole fixed steps.
pub fn shot_time(seconds: f32) -> f32 {
    let elapsed = seconds - impulse_fields::SPLASH_TIME;
    0.24 * elapsed + 0.12 * (elapsed - 1.5).max(0.).powi(2)
}

pub fn center(t: f32) -> Vec3 {
    Vec3::new(0.16 * t, -0.084 * t, RADIUS - SPEED * t - 4.905 * t * t)
}

/// Partitioned frictionless coupling. Sphere normals pass through its centre,
/// so pressure changes linear momentum without exerting torque.
struct Body {
    position: Vec3,
    velocity: Vec3,
    pressure_impulse: Vec3,
    entry_work: f32,
    gravity: f32,
    incident_speed: f32,
}

impl Body {
    fn predict(&self, dt: f32) -> MovingSphere {
        let mut velocity = self.velocity - self.gravity * dt * Vec3::Z;
        velocity.z = velocity.z.max((BED - self.position.z) / dt);
        MovingSphere {
            center: self.position.to_array(),
            radius: RADIUS,
            velocity: velocity.to_array(),
        }
    }

    fn commit(&mut self, wall: MovingSphere, reaction: [f32; 3], dt: f32) {
        let impulse = Vec3::from(reaction) * LIQUID_DENSITY;
        let mass = GLASS_DENSITY * std::f32::consts::TAU * RADIUS.powi(3) * (2. / 3.);
        self.pressure_impulse += impulse;
        let drift = Vec3::from(wall.velocity);
        self.entry_work += (-impulse.dot(drift)).max(0.);
        self.position += drift * dt;
        self.velocity = drift + impulse / mass;
        if self.position.z <= BED + 1e-6 {
            self.velocity.z = self.velocity.z.max(0.);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capillary {
    Cells,
    Markers,
    Adaptive,
    Satellites,
    Swept,
    Sheet,
    Closure,
    Rim,
    Continuous,
    Calibrated,
}

impl Capillary {
    fn continuous(self) -> bool {
        matches!(self, Self::Continuous | Self::Calibrated)
    }

    fn rim(self) -> bool {
        self == Self::Rim || self.continuous()
    }

    fn cavity(self) -> bool {
        self == Self::Closure || self.rim()
    }

    fn fine(self) -> bool {
        self == Self::Sheet || self.cavity()
    }

    fn satellites(self) -> bool {
        matches!(self, Self::Satellites | Self::Swept) || self.fine()
    }

    fn adaptive(self) -> bool {
        self == Self::Adaptive || self.satellites()
    }
}

#[derive(Clone, Copy)]
struct Resolution {
    side: u32,
    depth: u32,
    cell: f32,
}

const STANDARD: Resolution = Resolution {
    side: SIDE,
    depth: DEPTH,
    cell: DX,
};

const FINE: Resolution = Resolution {
    side: 80,
    depth: 15,
    cell: 0.028,
};

pub struct Liquid {
    pub continuous: bool,
    pub spacing: f32,
    pub detached_markers: usize,
    pub(super) bridges: Option<Ligaments>,
    pub peak_capillary: [u32; 3],
    pub separated: usize,
    pub satellites: usize,
    pub peak_bridges: u32,
    pub grid: Grid,
    body: Body,
    pub rest: Vec<Vec3>,
    pub tick: u32,
    sampler: super::spray::Sampler,
    pub spray: super::spray::Spray,
    pub readback: u64,
    pub retries: u32,
    pub splits: u32,
    committed_parts: u32,
    pub peak_patches: [u32; 3],
    pub fine_residual: f32,
    pub max_courant: f32,
    pub max_divergence: f32,
}

// Resolve the impulsive ejecta below the grid scale as an initial velocity
// distribution. Nothing constrains the resulting free surface or spray.
fn entry_impulse(p: Vec3) -> Vec3 {
    let r = p.truncate().length();
    let q = (r - RADIUS * 1.208) / (1.55 * DX);
    let energy = (-q * q - (p.z / (1.68 * DX)).powi(2)).exp();
    let radial = p.with_z(0.).normalize_or_zero();
    let a = p.y.atan2(p.x);
    let angle = a + 0.031 * (6. * a).cos() + 0.015 * (11. * a).sin();
    let variation = 1.
        + 0.26 * (9. * angle + 1.3).sin()
        + 0.16 * (14. * angle + 0.3).cos()
        + 0.1 * (21. * angle).sin();
    (0.558 * radial + 0.87 * Vec3::Z) * (SPEED * energy * variation)
}

fn seed(resolution: Resolution) -> Vec<Particle> {
    let Resolution {
        side,
        depth,
        cell,
    } = resolution;
    let mut points = Vec::with_capacity((8 * side * side * depth) as usize);
    let mut seed = 74351u32;
    let mut noise = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as f32 / u32::MAX as f32 - 0.5
    };
    for z in 0..2 * depth {
        for y in 0..2 * side {
            for x in 0..2 * side {
                let ijk = Vec3::new(x as f32, y as f32, z as f32);
                let mut jitter = Vec3::new(noise(), noise(), noise()) * 0.31;
                if z >= 2 * depth - 2 {
                    jitter.z = 0.;
                }
                let offset = Vec3::new(HALF, HALF, DEPTH as f32 * DX);
                let p = (ijk + 0.5 + jitter) * (0.5 * cell) - offset;
                points.push(Particle {
                    position: p.to_array(),
                    radius: cell * 0.25,
                    velocity: entry_impulse(p).to_array(),
                    lifetime: 10.,
                });
            }
        }
    }
    points
}

// Invert the area swept by a submerged hemisphere in the active layer.
// The impact is prescribed at entry. The ring then evolves freely.
fn expand_impact(points: &mut [Particle], mode: Capillary) {
    let depth = RADIUS;
    let area_over_pi = (2. / 3.) * RADIUS.powi(3) / depth;
    let budget = pulse_budget(points);
    for point in points.iter_mut() {
        let p = Vec3::from(point.position);
        let r2 = p.truncate().length_squared();
        if r2 <= area_over_pi {
            point.velocity = [0.; 3];
            continue;
        }
        let source = (p * (1. - area_over_pi / r2).sqrt()).with_z(p.z);
        // The high-speed skin turns upward while the slower liquid feeds
        // the expanding rim. Azimuthal shear varies through the section
        // so successive neck cuts can leave on different trajectories.
        let v = entry_impulse(source);
        let radial = p.with_z(0.).normalize_or_zero();
        let tangent = Vec3::Z.cross(radial);
        let angle = p.y.atan2(p.x);
        if mode.cavity() {
            let section = (source.truncate().length() - 1.208 * RADIUS) / (1.55 * DX);
            let flow = super::closure::ejecta(v, radial, tangent, angle, section);
            point.velocity = if mode.rim() {
                let depth = source.z / (1.68 * DX);
                let rim = super::closure::feed_rim(v, flow, radial, section, depth);
                if mode.continuous() {
                    let velocity = super::closure::sheet_flow(v, rim, radial, section, depth);
                    if mode == Capillary::Calibrated {
                        (velocity + super::closure::crest_turn(v, radial, section, depth)).to_array()
                    } else {
                        velocity.to_array()
                    }
                } else {
                    rim.to_array()
                }
            } else {
                flow.to_array()
            };
            continue;
        }
        let intensity = v.length() / SPEED;
        let shear = (intensity - 0.75) * (0.55 * (5. * angle + 1.1).sin() + 0.26 * (13. * angle).cos());
        let slope = 0.27 * (intensity - 0.95);
        let tilt = slope * (0.54 * Vec3::Z - 0.84 * radial);
        point.velocity = (v + v.length() * (shear * tangent + tilt)).to_array();
    }
    let exponent = if mode.rim() {
        0.095
    } else if mode.cavity() {
        0.070
    } else {
        0.105
    };
    fit_pulse(points, budget, exponent);
}

fn pulse_budget(points: &[Particle]) -> (glam::DVec3, f64) {
    let mut momentum = glam::DVec3::ZERO;
    let mut energy = 0.;
    for p in points {
        let v = Vec3::from(p.velocity).as_dvec3();
        momentum += v;
        energy += v.length_squared();
    }
    (momentum, energy)
}

// At entry, transfer kinetic energy from the incoming sphere to the
// annular flow. Scale only deviations from the liquid mean. Equal and
// opposite changes of bulk and sphere momentum close the energy budget.
fn feed_energy(points: &mut [Particle], spacing: f32, approach: f32, mode: Capillary) -> f32 {
    let (sum, squares) = pulse_budget(points);
    let count = points.len() as f64;
    let mean = sum / count;
    let liquid = f64::from(LIQUID_DENSITY) * f64::from(spacing).powi(3) * count;
    let sphere = f64::from(GLASS_DENSITY) * std::f64::consts::TAU * f64::from(RADIUS).powi(3) * (2. / 3.);
    let ratio = if mode.continuous() {
        super::closure::SHEET_SPEED_RATIO
    } else {
        super::closure::RIM_SPEED_RATIO
    };
    let gain = (ratio * ratio - 1.) * liquid * (squares / count - mean.length_squared());
    let closing = f64::from(approach) + mean.z;
    let rest = closing * closing - gain * (1. / sphere + 1. / liquid);
    assert!(rest >= 0. && closing > 0.);
    let impulse = gain / (closing + rest.sqrt());
    let recoil = (1. - ratio) * mean - glam::DVec3::Z * (impulse / liquid);
    for p in points {
        let v = Vec3::from(p.velocity).as_dvec3();
        p.velocity = (ratio * v + recoil).as_vec3().to_array();
    }
    (impulse / sphere) as f32
}

fn focus_entry(points: &mut [Particle]) {
    fit_pulse(points, pulse_budget(points), FOCUS_EXPONENT);
}

// Subtract weighted translation and rescale the remaining variation
// to recover both the original momentum and kinetic energy.
fn fit_pulse(points: &mut [Particle], budget: (glam::DVec3, f64), exponent: f64) {
    use glam::DVec3;
    let mut weighted = DVec3::ZERO;
    let (momentum, energy) = budget;
    let mut mass = 0.;
    for p in points.iter() {
        let velocity = Vec3::from(p.velocity).as_dvec3();
        let speed = velocity.length();
        let value = velocity * (speed / f64::from(SPEED)).powf(exponent);
        weighted += value;
        mass += speed;
    }
    let mut quadratic = 0.;
    let mut linear = 0.;
    let mut constant = -energy;
    for p in points.iter() {
        let v = Vec3::from(p.velocity).as_dvec3();
        let baseline = momentum * (v.length() / mass);
        let deviation = v * (v.length() / f64::from(SPEED)).powf(exponent) - weighted * (v.length() / mass);
        quadratic += deviation.length_squared();
        linear += baseline.dot(deviation);
        constant += baseline.length_squared();
    }
    let discriminant = linear * linear - quadratic * constant;
    assert!(quadratic > 0. && discriminant >= 0.);
    let factor = (discriminant.sqrt() - linear) / quadratic;
    let bias = (momentum - factor * weighted) / mass;
    for p in points {
        let v = Vec3::from(p.velocity).as_dvec3();
        let value = factor * v * (v.length() / f64::from(SPEED)).powf(exponent) + v.length() * bias;
        p.velocity = value.as_vec3().to_array();
    }
}

impl Liquid {
    fn configure_capillarity(&mut self, d: &wgpu::Device, mode: Capillary) {
        assert_eq!(self.tick, 0);
        // The seed lattice has two equal-volume markers per axis per cell.
        self.grid.capillary_marker_volume = (mode != Capillary::Cells).then_some(self.spacing.powi(3));
        self.spray.capillary = mode.satellites();
        self.spray.sheet = mode.fine();
        self.spray.swept = mode == Capillary::Swept || mode.fine();
        if mode.cavity() {
            self.spray.cavity = Some(super::closure::Cavity::default());
            self.body.gravity = super::closure::GRAVITY;
            self.body.incident_speed *= super::closure::ENTRY_RATIO;
            self.body.velocity.z = -self.body.incident_speed;
        }
        self.grid.refine_capillarity = mode.adaptive();
        if mode.satellites() {
            // Calibrate radial relaxation to the viscous diffusion time
            // across a marker, independently of the transfer scheme.
            self.grid.strand_damping = 6. * KINEMATIC_VISCOSITY / self.spacing.powi(2);
        }
        self.bridges = self.grid.refine_capillarity.then(|| {
            if mode.cavity() {
                let necks = Ligaments::with_beads(d, &self.grid).with_viscosity(KINEMATIC_VISCOSITY);
                if mode.continuous() {
                    necks.with_rim_flux().with_dispersion()
                } else if mode.rim() {
                    necks.with_rim_flux()
                } else {
                    necks
                }
            } else if mode.fine() {
                Ligaments::with_beads(d, &self.grid)
            } else if mode.satellites() {
                Ligaments::with_satellites(d, &self.grid)
            } else {
                Ligaments::new(d, &self.grid)
            }
        });
    }

    #[cfg(test)]
    pub fn new(gpu: &Headless, method: Method) -> Self {
        Self::for_mode(gpu, method, Capillary::Cells)
    }

    pub fn for_mode(gpu: &Headless, method: Method, mode: Capillary) -> Self {
        let resolution = if mode.fine() {
            FINE
        } else {
            STANDARD
        };
        Self::at_resolution(gpu, method, mode, resolution)
    }

    fn at_resolution(gpu: &Headless, method: Method, mode: Capillary, resolution: Resolution) -> Self {
        let d = &gpu.device;
        let mut points = seed(resolution);
        let spacing = 0.5 * resolution.cell;
        if mode.fine() {
            expand_impact(&mut points, mode);
        }
        if mode.satellites() {
            focus_entry(&mut points);
        }
        let mut recoil = 0.;
        if mode.cavity() {
            for p in &mut points {
                p.velocity = (Vec3::from(p.velocity) * super::closure::ENTRY_RATIO).to_array();
            }
        }
        if mode.rim() {
            recoil = feed_energy(&mut points, spacing, SPEED * super::closure::ENTRY_RATIO, mode);
        }
        let mut rest = Vec::with_capacity(points.len());
        for p in &points {
            rest.push(Vec3::from(p.position));
        }
        let pool = ParticlePool::new(d, points.len() as u32);
        let mut encoder = d.create_command_encoder(&Default::default());
        pool.emit(d, &mut encoder, &points);
        gpu.queue.submit([encoder.finish()]);
        let domain = Domain {
            cells: [resolution.side, resolution.side, 4 * resolution.depth],
            spacing: resolution.cell,
            origin: [-HALF, -HALF, FLOOR],
        };
        let mut grid = Grid::new(d, pool, domain, method);
        grid.refine_sheets = true;
        grid.sheet_levels = 3;
        grid.strand_damping = 90.;
        grid.liquid_cfl_limit = 0.95;
        grid.surface_tension_over_density = TENSION_OVER_DENSITY;
        grid.pressure = PressureSettings {
            multigrid: true,
            iterations: 24,
            relative: 0.0001,
            absolute: 1e-6,
        };
        let mut liquid = Self {
            continuous: mode.continuous(),
            spacing,
            detached_markers: 0,
            bridges: None,
            peak_capillary: [0; 3],
            separated: 0,
            satellites: 0,
            peak_bridges: 0,
            spray: super::spray::Spray::new(d, &grid, spacing),
            grid,
            body: Body {
                position: center(0.),
                velocity: Vec3::new(0.16, -0.084, -SPEED),
                pressure_impulse: Vec3::ZERO,
                entry_work: 0.,
                gravity: 9.81,
                incident_speed: SPEED,
            },
            rest,
            tick: 0,
            sampler: super::spray::Sampler::new(d),
            readback: 0,
            retries: 0,
            splits: 0,
            committed_parts: 0,
            peak_patches: [0; 3],
            fine_residual: 0.,
            max_courant: 0.,
            max_divergence: 0.,
        };
        liquid.configure_capillarity(d, mode);
        liquid.body.velocity.z += recoil;
        liquid
    }

    pub fn approach(&self, time: f32) -> Vec3 {
        let extra = (self.body.incident_speed - SPEED) * time + 0.5 * (self.body.gravity - 9.81) * time.powi(2);
        center(time) - extra * Vec3::Z
    }

    pub fn position(&self) -> Vec3 {
        self.body.position
    }

    fn integrate_tick(&mut self, gpu: &Headless) -> Result<()> {
        let d = &gpu.device;
        // Thin, rapidly rotating ligaments can require an extra two
        // subdivisions on re-entry. Keep the same acceptance thresholds.
        let capacity = if self.spray.cavity.is_some() {
            4 * PARTS
        } else {
            PARTS
        };
        let mut parts = capacity;
        while self.committed_parts < capacity {
            while parts > capacity - self.committed_parts {
                parts /= 2;
            }
            let dt = DT * (parts as f32 / capacity as f32);
            let wall = self.body.predict(dt);
            // Keep the finest supported patch inside the explicit
            // capillary bound used by Impulse's local projection.
            if Vec3::from(wall.velocity).length() * dt > self.spacing || dt > self.grid.sheet_step_limit() {
                ensure!(parts > 1, "impact or capillarity exceeds the substep budget");
                parts /= 2;
                self.splits += 1;
                continue;
            }
            let step = |grid: &Grid| {
                let mut encoder = d.create_command_encoder(&Default::default());
                grid.step_with_boundary(d, &mut encoder, dt, [0., 0., -self.body.gravity], Some(wall));
                gpu.queue.submit([encoder.finish()]);
                grid.report(d, &gpu.queue)
            };
            let mut report = step(&self.grid);
            // Grid status is seventeen words. PCG status is ten words.
            self.readback += 108;
            if report.failure == 16 {
                self.readback += 108;
                self.retries += 1;
                // The true residual can marginally exceed the recurrence's
                // estimate. Commit is guarded, so retry with a tighter solve.
                let settings = self.grid.pressure;
                self.grid.pressure.relative *= 0.5;
                self.grid.pressure.iterations *= 2;
                report = step(&self.grid);
                self.grid.pressure = settings;
            }
            // Both the markers and affine history are unchanged on a
            // rejected trial. Do not advance the body, spray or tick yet.
            if matches!(report.failure, 2 | 18) && parts > 1 {
                parts /= 2;
                self.splits += 1;
                continue;
            }
            ensure!(report.accepted(), "liquid projection at {} failed {report:?}", self.tick);
            for (peak, patches) in self.peak_patches.iter_mut().zip(report.patches) {
                *peak = (*peak).max(patches);
            }
            for (peak, patches) in self.peak_capillary.iter_mut().zip(report.capillary_patches) {
                *peak = (*peak).max(patches);
            }
            self.fine_residual = self.fine_residual.max(report.fine_divergence_after);
            self.body.commit(wall, report.wall_impulse, dt);
            self.committed_parts += parts;
            self.max_courant = self.max_courant.max(report.courant);
            self.max_divergence = self.max_divergence.max(report.divergence_after);
        }
        self.committed_parts = 0;
        Ok(())
    }

    pub fn advance(&mut self, gpu: &Headless, end: u32) -> Result<()> {
        ensure!(end >= self.tick, "cannot rewind liquid in place");
        while self.tick < end {
            self.integrate_tick(gpu)?;
            self.tick += 1;
            let before = self.spray.exchange.readback;
            let drops = if let Some(bridges) = &mut self.bridges {
                let drops = bridges.advance(
                    &gpu.device,
                    &gpu.queue,
                    &self.grid,
                    &mut self.spray.exchange,
                    DT,
                );
                self.peak_bridges = self.peak_bridges.max(bridges.unstable);
                self.separated += drops.len();
                for parcel in &drops {
                    self.detached_markers += parcel.count();
                }
                self.satellites += bridges.satellites as usize;
                drops
            } else {
                Vec::new()
            };
            // Do not advance freshly detached tips by a second tick.
            self.spray.advance(gpu, &self.grid, self.body.position, self.tick, self.body.gravity);
            self.spray.release(drops, &self.rest, self.tick);
            if self.spray.capillary {
                self.spray.combine(self.tick);
            }
            let check_core = !self.spray.rebounded && (60..=300).contains(&self.tick);
            let check_rim = self.bridges.is_none() && (30..=120).contains(&self.tick);
            if self.spray.sheet {
                if self.body.position.z <= BED + 1e-5 && !self.spray.rebounded
                    && (self.spray.cavity.is_some() || self.tick.is_multiple_of(10))
                {
                    self.spray.rebound(gpu, &self.grid, &self.rest, self.tick, self.body.entry_work, self.body.position);
                }
            } else if self.tick.is_multiple_of(10) && (check_core || check_rim) {
                let points = self.sampler.read(gpu, self.grid.pool().state());
                self.readback += std::mem::size_of_val(points.as_slice()) as u64;
                self.spray.emit(gpu, &self.grid, &points, &self.rest, self.tick, self.body.entry_work);
            }
            self.readback += self.spray.exchange.readback - before;
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn markers(&self, gpu: &Headless) -> Vec<Particle> {
        impulse_fields::compute::download(
            &gpu.device,
            &gpu.queue,
            self.grid.pool().state(),
            self.rest.len(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rim_feed_draws_from_the_body_and_conserves_combined_momentum_and_energy() {
        for mode in [Capillary::Rim, Capillary::Continuous, Capillary::Calibrated] {
            check_feed_energy(mode);
        }
    }

    fn check_feed_energy(mode: Capillary) {
        let mut points = seed(FINE);
        expand_impact(&mut points, mode);
        focus_entry(&mut points);
        for p in &mut points {
            p.velocity = (Vec3::from(p.velocity) * super::super::closure::ENTRY_RATIO).to_array();
        }
        let spacing = FINE.cell * 0.5;
        let marker = f64::from(LIQUID_DENSITY) * f64::from(spacing).powi(3);
        let sphere = f64::from(GLASS_DENSITY) * 4. * std::f64::consts::PI * f64::from(RADIUS).powi(3) / 3.;
        let total = |particles: &[Particle], speed: f32| {
            let (sum, squares) = pulse_budget(particles);
            let velocity = -f64::from(speed) * glam::DVec3::Z;
            let momentum = marker * sum + sphere * velocity;
            let energy = 0.5 * (marker * squares + sphere * velocity.length_squared());
            (momentum, energy)
        };
        let speed = SPEED * super::super::closure::ENTRY_RATIO;
        let (initial, energy) = total(&points, speed);
        let recoil = feed_energy(&mut points, spacing, speed, mode);
        assert!(recoil > 0. && recoil < speed);
        let (final_momentum, final_energy) = total(&points, speed - recoil);
        assert!((initial - final_momentum).length() < 1e-6 * initial.length());
        assert!((energy - final_energy).abs() < 1e-6 * energy);
    }

    #[test]
    fn displaced_entry_conserves_its_budget_at_both_resolutions() {
        fn radial_moment(points: &[Particle]) -> f64 {
            let mut moment = 0.;
            for p in points {
                let radius = Vec3::from(p.position).truncate().length();
                moment += f64::from(radius) * Vec3::from(p.velocity).as_dvec3().length_squared();
            }
            moment
        }

        for (resolution, mode) in [
            (STANDARD, Capillary::Sheet),
            (FINE, Capillary::Sheet),
            (FINE, Capillary::Closure),
            (FINE, Capillary::Rim),
            (FINE, Capillary::Continuous),
            (FINE, Capillary::Calibrated),
        ] {
            let mut particles = seed(resolution);
            let volume = (resolution.cell * 0.5).powi(3) * particles.len() as f32;
            let tank = 4. * HALF.powi(2) * DEPTH as f32 * DX;
            assert!((volume - tank).abs() < 1e-6);
            let (momentum, energy) = pulse_budget(&particles);
            let radius = radial_moment(&particles);
            expand_impact(&mut particles, mode);
            focus_entry(&mut particles);
            let (current, after) = pulse_budget(&particles);
            assert!((current - momentum).length() < 1e-7 * momentum.length());
            assert!((after - energy).abs() < 1e-7 * energy);
            assert!(radial_moment(&particles) > radius * 1.1);
        }
    }

    #[test]
    fn focused_entry_preserves_momentum_and_kinetic_energy() {
        fn totals(points: &[Particle]) -> (glam::DVec3, f64) {
            let mut momentum = glam::DVec3::ZERO;
            let mut energy = 0.;
            for point in points {
                let velocity = Vec3::from(point.velocity).as_dvec3();
                momentum += velocity;
                energy += velocity.length_squared();
            }
            (momentum, energy)
        }

        let mut points = seed(STANDARD);
        points[0].velocity = [0.; 3];
        let (momentum, energy) = totals(&points);
        focus_entry(&mut points);
        let (after, current) = totals(&points);
        assert_eq!(points[0].velocity, [0.; 3]);
        assert!((after - momentum).length() < momentum.length() * 1e-7);
        assert!((current - energy).abs() < energy * 1e-7);
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn moving_sphere_displaces_liquid() -> Result<()> {
        check_splash(Capillary::Cells)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn marker_tension_survives_splash_and_reentry() -> Result<()> {
        check_splash(Capillary::Markers)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn adaptive_capillary_splash() -> Result<()> {
        check_splash(Capillary::Adaptive)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn satellite_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Satellites)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn swept_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Swept)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn sheet_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Sheet)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn sheet_resolution_controls() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        for (mode, resolution, name) in [
            (Capillary::Swept, STANDARD, "swept-64"),
            (Capillary::Swept, FINE, "swept-80"),
            (Capillary::Sheet, STANDARD, "sheet-64"),
            (Capillary::Sheet, FINE, "sheet-80"),
        ] {
            let mut liquid = Liquid::at_resolution(&gpu, Method::Flip(0.94), mode, resolution);
            for tick in [80, 120, 174, 225, 300] {
                liquid.advance(&gpu, tick)?;
                let mut radii = Vec::new();
                let mut highest = 0f32;
                for particle in liquid.markers(&gpu) {
                    let p = Vec3::from(particle.position);
                    if particle.radius > 0. && p.z > 0.05 {
                        radii.push(p.truncate().length());
                        highest = highest.max(p.z);
                    }
                }
                assert!(liquid.max_courant < 1. && liquid.fine_residual < 0.05);
                assert!(highest < 1.26 && !radii.is_empty());
                let rank = radii.len() * 95 / 100;
                let radius = *radii.select_nth_unstable_by(rank, f32::total_cmp).1;
                let raised = radii.len() as f32 * liquid.spacing.powi(3);
                println!("control {name} tick={tick} p95={radius} height={highest} volume={raised}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn measure_sheet_flight() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut liquid = Liquid::for_mode(&gpu, Method::Flip(0.94), Capillary::Sheet);
        let mut apex = (0, 0f32);
        let mut spray_peak = 0f32;
        for tick in (30..=330).step_by(10) {
            liquid.advance(&gpu, tick)?;
            let mut rebound = None;
            for drop in &liquid.spray.drops {
                let p = drop.center;
                if drop.radius > 0.05 {
                    assert!(rebound.is_none());
                    assert!(p.distance(liquid.position()) >= RADIUS + drop.radius);
                    rebound = Some((p.z, drop.velocity.z));
                    if p.z > apex.1 {
                        apex = (tick, p.z);
                    }
                } else if p.z > 0.2 {
                    println!("bead {tick} {} {} {} {}", p.x, p.y, p.z, drop.radius);
                    if tick == 170 {
                        spray_peak = spray_peak.max(p.z);
                    }
                }
            }
            println!("flight {tick} {rebound:.3?}");
            if tick == 170 {
                let (height, velocity) = rebound.expect("missing axial rebound");
                assert!((0.58..0.80).contains(&height) && velocity > 0.);
                assert!((0.9..1.25).contains(&spray_peak));
            }
        }
        assert!((260..=320).contains(&apex.0));
        assert!((0.8..1.).contains(&apex.1));
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn measure_closure_flight() -> Result<()> {
        record_return(Capillary::Closure, 460)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn measure_calibrated_flight() -> Result<()> {
        record_return(Capillary::Calibrated, 460)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn calibrated_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Calibrated)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn measure_continuous_flight() -> Result<()> {
        record_return(Capillary::Continuous, 460)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn continuous_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Continuous)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn measure_rim_flight() -> Result<()> {
        record_return(Capillary::Rim, 460)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn rim_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Rim)
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn measure_sheet_return() -> Result<()> {
        record_return(Capillary::Sheet, 640)
    }

    fn record_return(mode: Capillary, end: u32) -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut liquid = Liquid::for_mode(&gpu, Method::Flip(0.94), mode);
        let mut prev = false;
        let mut peak = (0, 0.);
        let mut landing = 0;
        let mut fed = 0u64;
        let mut spray_peak = 0f32;
        for tick in 1..=end {
            liquid.advance(&gpu, tick)?;
            fed += u64::from(liquid.bridges.as_ref().unwrap().fed_sections);
            let mut rebound = None;
            for drop in &liquid.spray.drops {
                let p = drop.center;
                if drop.radius > 0.05 {
                    assert!(rebound.is_none());
                    assert!(p.distance(liquid.position()) >= RADIUS + drop.radius);
                    rebound = Some((p.z, drop.velocity.z));
                    if p.z > peak.1 {
                        peak = (tick, p.z);
                    }
                } else if p.z > 0.2 && tick % 10 == 0 {
                    if tick == 170 {
                        spray_peak = spray_peak.max(p.z);
                    }
                    println!("bead {tick} {} {} {} {}", p.x, p.y, p.z, drop.radius);
                }
            }
            if prev && rebound.is_none() {
                landing = tick;
            }
            if rebound.is_some() != prev || tick % 10 == 0 {
                println!("flight {tick} {rebound:.4?}");
                prev = rebound.is_some();
            }
            if matches!(tick, 90 | 120 | 174 | 225 | 260 | 300 | 350 | 400) {
                let mut high = 0f32;
                let mut radii = Vec::new();
                let mut rim = [0u32; 48];
                for point in liquid.markers(&gpu) {
                    let p = Vec3::from(point.position);
                    if point.radius > 0. && p.z > 0.05 {
                        high = high.max(p.z);
                        let r = p.truncate().length();
                        radii.push(r);
                        if (0.18..0.85).contains(&r) && p.z > 0.10 {
                            let angle = p.y.atan2(p.x).rem_euclid(std::f32::consts::TAU);
                            let bin = (angle * 48. / std::f32::consts::TAU) as usize;
                            rim[bin.min(47)] += 1;
                        }
                    }
                }
                radii.sort_unstable_by(f32::total_cmp);
                let edge = radii.get(radii.len() * 95 / 100).copied().unwrap_or_default();
                println!("bulk {tick} {high:.4} {edge:.4} {}", radii.len());
                let covered = rim.iter().filter(|&&count| {
                    count >= 8
                }).count();
                println!("rim {tick} {covered} {}", rim.iter().sum::<u32>());
                // Fixed measurement sector around the front (-Y) axis.
                let front = &rim[30..42];
                let filled = front.iter().filter(|&&n| {
                    n >= 8
                }).count();
                println!("front {tick} {filled} {} {front:?}", front.iter().sum::<u32>());
            }
        }
        println!("apex {} {:.5}", peak.0, peak.1);
        if mode.rim() {
            println!("fed section ticks {fed}");
            assert!(fed > 0);
        }
        if mode.cavity() {
            assert!((225..=265).contains(&peak.0));
            assert!((0.75..0.90).contains(&peak.1));
            assert!((375..=430).contains(&landing));
            assert!((0.90..1.22).contains(&spray_peak));
        }
        println!("flight stats {:?}", liquid.spray.stats);
        assert!(liquid.spray.rebounded && !prev);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn closure_splash_returns_reserved_markers() -> Result<()> {
        check_splash(Capillary::Closure)
    }

    fn check_splash(mode: Capillary) -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        for method in [Method::Flip(0.94), Method::Apic] {
            let start = std::time::Instant::now();
            let mut liquid = Liquid::for_mode(&gpu, method, mode);
            for tick in [12, 40, 80, 120, 174, 225, 300, 450, 640, 820] {
                liquid.advance(&gpu, tick)?;
                let markers = liquid.markers(&gpu);
                let mut highest = 0f32;
                let mut speed = 0f32;
                let mut above = 0;
                let mut radii = Vec::new();
                let mut reserved = std::collections::BTreeSet::new();
                for drop in &liquid.spray.drops {
                    for slot in drop.parcel.indices() {
                        assert!(reserved.insert(slot));
                    }
                }
                assert_eq!(liquid.spray.withdrawn, liquid.spray.returned + reserved.len());
                println!(
                    "withdrawn {} returned {} airborne {}",
                    liquid.spray.withdrawn,
                    liquid.spray.returned,
                    reserved.len()
                );
                for (i, p) in markers.into_iter().enumerate() {
                    assert_eq!(p.radius < 0., reserved.contains(&(i as u32)));
                    if p.radius < 0. {
                        continue;
                    }
                    let x = Vec3::from(p.position);
                    assert!(x.is_finite() && Vec3::from(p.velocity).is_finite());
                    assert!(x.distance(liquid.position()) >= RADIUS - 0.00001);
                    highest = highest.max(x.z);
                    speed = speed.max(p.velocity[2]);
                    if x.z > 0.05 {
                        above += 1;
                        radii.push(x.truncate().length());
                    }
                }
                println!(
                    "{method:?} {tick} height {highest:.4} count {above} speed {speed:.3} max CFL {} div {} {:?}",
                    liquid.max_courant,
                    liquid.max_divergence,
                    start.elapsed()
                );
                if !radii.is_empty() {
                    let rank = radii.len() * 95 / 100;
                    let radius = *radii.select_nth_unstable_by(rank, f32::total_cmp).1;
                    println!("spread tick={tick} p95={radius:.5} markers={above}");
                }
                assert!(liquid.max_courant < 1.);
                assert!(liquid.max_divergence < 0.05);
                println!(
                    "{} retries, {} CFL splits, {} drops",
                    liquid.retries,
                    liquid.splits,
                    liquid.spray.drops.len()
                );
                println!("body {:?}, impulse {:?}", liquid.position(), liquid.body.pressure_impulse);
                assert!(liquid.position().z >= BED - 1e-6);
                if mode.adaptive() {
                    println!(
                        "capillary {:?}, unstable {}, separated {}, satellites {}",
                        liquid.peak_capillary, liquid.peak_bridges, liquid.separated, liquid.satellites
                    );
                }
                if tick == 820 {
                    println!("spray diagnostics {:?}", liquid.spray.stats);
                    assert_eq!(liquid.spray.stats.landed + liquid.spray.stats.merged, liquid.spray.stats.emitted);
                    if mode.fine() {
                        assert!(liquid.detached_markers > liquid.separated);
                        assert!(liquid.spray.stats.landing_sizes.len() > 1);
                        assert!(liquid.peak_capillary[2] > 0);
                    }
                    if mode.satellites() {
                        assert!(liquid.satellites > 0);
                        assert!(liquid.satellites <= liquid.separated);
                        let stats = &liquid.spray.stats;
                        let mut markers = 0;
                        let mut small = 0;
                        for (&volume, &count) in &stats.landing_sizes {
                            markers += volume * count;
                            small += count;
                        }
                        assert_eq!(markers, liquid.detached_markers);
                        assert_eq!(stats.landing_ages.iter().sum::<usize>(), small);
                        assert_eq!(small + 1, stats.landed);
                    }
                    if mode.adaptive() {
                        assert!(liquid.separated > 0);
                        for count in liquid.peak_capillary {
                            assert!(count > 0);
                        }
                    }
                    for peak in liquid.peak_patches {
                        assert!(peak > 0);
                    }
                    assert!(liquid.spray.returned > 0);
                    assert_eq!(liquid.spray.withdrawn, liquid.spray.returned);
                    assert!(liquid.spray.drops.is_empty());
                }
                if tick >= 300 {
                    assert!(liquid.spray.rebounded);
                }
                println!(
                    "peak patches {:?} fine divergence {} readback {}",
                    liquid.peak_patches, liquid.fine_residual, liquid.readback
                );
                assert!(liquid.fine_residual < 0.05);
                if tick == 80 {
                    assert!(liquid.body.pressure_impulse.z > 1.);
                    assert!(liquid.peak_patches[0] > 0);
                    assert!(above > 100);
                    if !mode.adaptive() {
                        assert!(!liquid.spray.drops.is_empty());
                    }
                }
            }
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn a_rejected_courant_trial_is_replaced_inside_one_output_tick() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut liquid = Liquid::new(&gpu, Method::Flip(0.94));
    liquid.grid.refine_sheets = false;
    liquid.grid.liquid_cfl_limit = 0.01;
    let before = liquid.markers(&gpu);
    let center = liquid.position();
    assert!(liquid.advance(&gpu, 1).is_err());
    assert_eq!(liquid.tick, 0);
    assert_eq!(liquid.committed_parts, 0);
    assert_eq!(liquid.position(), center);
    for (a, b) in before.iter().zip(liquid.markers(&gpu)) {
        assert_eq!(a.position, b.position);
        assert_eq!(a.velocity, b.velocity);
    }
    liquid.splits = 0;
    liquid.grid.liquid_cfl_limit = 0.3;
    liquid.advance(&gpu, 1)?;
    assert_eq!(liquid.tick, 1);
    assert_eq!(liquid.committed_parts, 0);
    assert!(liquid.splits > 0);
    assert!(liquid.max_courant <= 0.3);
    assert!(liquid.position().z < center.z);
    assert_eq!(liquid.spray.withdrawn, 0);
    Ok(())
}
