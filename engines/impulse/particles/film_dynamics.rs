//! Reduced thin shell with isothermal gas, axial shape mode and external air drag.
use super::{CapillaryShape, FilmFlow, PI, TAU, modes::Waves};
use glam::DVec3;

#[derive(Clone, Copy)]
pub struct Gas {
    pub ambient_pa: f64,
    pub density: f64,
    pub tension: f64,
    pub drag_coefficient: f64,
    pub damping: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceState {
    pub center: DVec3,
    pub axes: DVec3,
    pub pressure_pa: f64,
    pub volume: f64,
}

#[path = "film_foam.rs"]
mod foam;
pub use foam::{FoamNetwork, FoamSettings};

pub struct BubbleDynamics {
    bridge: DVec3,
    recoil: f64,
    recoil_rate: f64,
    flow: FilmFlow,
    waves: Option<Waves>,
    contact: Option<CapillaryShape>,
    gas: Gas,
    reference_pv: f64,
    gas_mass: f64,
    liquid_mass: f64,
    strain: f64,
    rate: f64,
    velocity: DVec3,
    circulation: DVec3,
    state: SurfaceState,
}

impl FilmFlow {
    // Area J divided by reference area, for unit volume ratio. Average
    // z² over each row so the discrete sphere has zero shape force.
    fn ring(&self, row: usize, radial: f64, axial: f64) -> (f64, f64) {
        let dz = 2. / self.size[1] as f64;
        let z = (row as f64 + 0.5) * dz - 1.;
        let zz = z * z + dz * dz / 12.;
        let x = radial * radial * zz;
        let y = axial * axial * (1. - zz);
        let jacobian = radial * (x + y).sqrt();
        (jacobian, (0.5 * y - x) / (x + y))
    }

    fn shape_forces(&self, strain: f64, tension: f64, scale: f64) -> (f64, f64) {
        let axial = strain.exp();
        let radial = 1. / axial.sqrt();
        let mut work = 0.;
        let mut slope = 0.;
        let e = self.parameters.elasticity;
        for (row, cells) in self.cells.chunks_exact(self.size[0]).enumerate() {
            let (ratio, derivative) = self.ring(row, radial, axial);
            let coverage = cells.iter().copied().sum::<glam::DVec2>().y;
            // Two interfaces, linear equation of state. Coverage is
            // conserved per reference area during virtual displacements.
            let force = 2. * self.area * ((tension + e) * ratio * scale * scale * cells.len() as f64
                - e * coverage);
            work += force;
            slope += force * derivative;
        }
        (work, slope)
    }

    fn set_surface(&mut self, axes: DVec3, spin: DVec3) {
        let [width, height] = self.size;
        let a = axes.x / self.parameters.radius;
        let c = axes.z / self.parameters.radius;
        let dz = 2. / height as f64;
        let mut faces = self.faces.iter_mut();
        for row in 0..height {
            let z = (row as f64 + 0.5) * dz - 1.;
            let zz = z * z + dz * dz / 12.;
            let length = (a * a * zz + c * c * (1. - zz)).sqrt();
            let edge = z + 0.5 * dz;
            let meridian = (a * a * edge * edge + c * c * (1. - edge * edge)).sqrt();
            self.inverse_area_ratio[row * width..(row + 1) * width].fill(1. / (a * length));
            for _ in 0..width {
                // Metric J g^ii relative to the spherical conductances.
                faces.next().unwrap().conductance = length / a;
                if row + 1 < height {
                    let north = faces.next().unwrap();
                    north.conductance = a / meridian;
                    north.height_scale = c;
                }
            }
        }
        // One streamfunction shared by all incident faces makes even
        // tilted circulation divergence-free across the seam and poles.
        let factor = width as f64 / (TAU * dz);
        for (value, n) in self.stream.iter_mut().zip(&self.corners) {
            *value = factor * spin.dot(*n);
        }
    }
}

impl BubbleDynamics {
    pub fn new(flow: FilmFlow, gas: Gas, center: DVec3, velocity: DVec3, strain: f64) -> Self {
        for v in [gas.ambient_pa, gas.tension, gas.density, gas.drag_coefficient] {
            assert!(v.is_finite() && v > 0.);
        }
        assert!(gas.damping.is_finite() && gas.damping >= 0.);
        assert!(center.is_finite() && velocity.is_finite() && strain.abs() <= 0.5);
        let r = flow.parameters.radius;
        let volume = 4. * PI * r.powi(3) / 3.;
        let pressure_pa = gas.ambient_pa + 4. * gas.tension / r;
        let mut body = Self {
            bridge: DVec3::ZERO,
            recoil: 0.,
            recoil_rate: 0.,
            reference_pv: pressure_pa * volume,
            gas_mass: volume * gas.density,
            liquid_mass: flow.parameters.density * flow.liquid_volume(),
            flow,
            waves: None,
            contact: None,
            gas,
            strain,
            rate: 0.,
            velocity,
            circulation: DVec3::ZERO,
            state: SurfaceState {
                center,
                axes: DVec3::splat(r),
                pressure_pa,
                volume,
            },
        };
        body.equilibrate(gas.ambient_pa);
        body.flow.set_surface(body.state.axes, body.circulation);
        body
    }

    /// Enable the degree 3, 4 and 5 modes in a fixed material frame.
    pub fn enable_waves(&mut self, axes: [DVec3; 3], amplitudes: [f64; 3]) {
        let waves = Waves::new(&self.flow, self.gas, axes, amplitudes);
        self.flow.apply_waves(self.state.axes, waves.shape);
        self.waves = Some(waves);
    }

    pub fn shape(&self) -> CapillaryShape {
        if let Some(shape) = self.contact {
            return shape;
        }
        match &self.waves {
            Some(waves) => waves.shape,
            None => CapillaryShape::default(),
        }
    }

    pub fn state(&self) -> SurfaceState {
        self.state
    }

    /// Apply evaporation after transport. Stop closed-sheet evolution on failure.
    pub fn dry(&mut self, dt: f64, air: super::Drying) -> Option<DVec3> {
        let axis = self.flow.dry(dt, self.gas.tension, air);
        self.liquid_mass = self.flow.liquid_volume() * self.flow.parameters.density;
        axis
    }

    pub fn in_contact(&self) -> bool {
        self.contact.is_some_and(CapillaryShape::has_planes)
    }

    pub fn velocity(&self) -> DVec3 {
        self.velocity
    }

    pub fn effective_mass(&self) -> f64 {
        self.gas_mass + self.liquid_mass + 0.5 * self.gas.density * self.state.volume
    }

    /// Support distance of the deformed sheet, projected onto the line of
    /// centers. Iterate the normal using the analytic radial slope.
    fn support(&self, direction: DVec3) -> f64 {
        let shape = self.shape();
        let axis = (direction * self.state.axes).normalize();
        let mut n = axis;
        let mut height = 0.0_f64;
        for _ in 0..8 {
            let (p, area) = shape.surface(n);
            height = height.max(direction.dot(p * self.state.axes));
            let slope = n - area / area.dot(n);
            n = n.lerp((axis + n.dot(axis) * slope).normalize(), 0.55).normalize();
        }
        height
    }

    fn set_contact(&mut self, direction: DVec3, distance: f64) {
        let shape = self.shape().flatten(direction * self.state.axes / distance);
        self.contact = Some(shape);
        self.flow.apply_waves(self.state.axes, shape);
    }

    /// Noncoalescing isolated pair, evaluated after both free advances.
    /// The linearized capillary spring acts through a shared slip plane.
    pub fn resolve_contact(&mut self, other: &mut Self, dt: f64, air_gap: f64) -> bool {
        assert!(dt.is_finite() && dt > 0. && air_gap.is_finite() && air_gap >= 0.);
        let delta = other.state.center - self.state.center;
        let distance = delta.length();
        let bound = self.state.axes.max_element() * self.shape().bound()
            + other.state.axes.max_element() * other.shape().bound();
        if distance >= bound + air_gap {
            return false;
        }
        let n = if distance > 1e-12 {
            delta / distance
        } else {
            DVec3::X
        };
        let a = self.support(n);
        let b = other.support(-n);
        let mut overlap = a + b + air_gap - distance;
        if overlap <= 0. {
            return false;
        }
        let ma = self.effective_mass();
        let mb = other.effective_mass();
        let reduced = ma * mb / (ma + mb);
        // Deep initial overlap lies beyond the small-cap model.
        let limit = a.min(b) * 0.32;
        if overlap > limit {
            let correction = n * (overlap - limit) * reduced;
            self.state.center -= correction / ma;
            other.state.center += correction / mb;
            overlap = limit;
        }
        let share = other.gas.tension / (self.gas.tension + other.gas.tension);
        let stiffness = 4. * PI * self.gas.tension * share;
        let damping = 0.3 * (stiffness * reduced).sqrt();
        let closing = (self.velocity - other.velocity).dot(n);
        let force = (stiffness * overlap + damping * closing).max(0.);
        let impulse = n * (dt * force / (1. + dt * (damping + dt * stiffness) / reduced));
        self.velocity -= impulse / ma;
        other.velocity += impulse / mb;
        self.set_contact(n, a - overlap * share);
        other.set_contact(-n, b - overlap * (1. - share));
        true
    }

    pub(super) fn tension(&self) -> f64 {
        self.gas.tension
    }

    pub fn film(&self) -> &FilmFlow {
        &self.flow
    }

    // Acoustic equilibration is fast compared with the shape mode.
    // For a uniform dilation, (Pinside - Poutside) 3V = 2 integral(2 gamma dA).
    fn equilibrate(&mut self, ambient: f64) {
        let r = self.flow.parameters.radius;
        let v0 = 4. * PI * r.powi(3) / 3.;
        let (work, _) = self.flow.shape_forces(self.strain, self.gas.tension, 1.);
        let offset = 2. * self.flow.parameters.elasticity * self.flow.surfactant_integral();
        let mut scale = (self.reference_pv / (ambient * v0)).cbrt();
        for _ in 0..6 {
            let surface = (work + offset) * scale * scale - offset;
            let residual = ambient * v0 * scale.powi(3) + 2. * surface / 3. - self.reference_pv;
            let slope = 3. * ambient * v0 * scale * scale + 4. * (work + offset) * scale / 3.;
            scale -= residual / slope;
        }
        self.state.volume = v0 * scale.powi(3);
        self.state.pressure_pa = self.reference_pv / self.state.volume;
        let axial = self.strain.exp();
        let radial = 1. / axial.sqrt();
        self.state.axes = DVec3::new(radial, radial, axial) * (r * scale);
    }

    /// Wind in m/s, local air angular velocity in rad/s and absolute external pressure in Pa.
    pub fn advance(&mut self, dt: f64, wind: DVec3, spin: DVec3, ambient: f64) {
        self.advance_loaded(dt, wind, spin, ambient, [0.; 3]);
    }

    /// External pressure coefficients (Pa), positive outward, in the three
    /// enabled Legendre modes. The uniform part belongs in ambient.
    pub fn advance_loaded(
        &mut self,
        dt: f64,
        wind: DVec3,
        spin: DVec3,
        ambient: f64,
        pressure: [f64; 3],
    ) {
        assert!(dt.is_finite() && dt >= 0. && ambient.is_finite() && ambient > 0.);
        assert!(wind.is_finite() && spin.is_finite());
        self.contact = None;
        let p = self.flow.parameters;
        let displaced = self.gas.density * self.state.volume;
        let mass = self.liquid_mass + self.gas_mass;
        let inertia = mass + 0.5 * displaced;
        let area = PI * self.state.axes.x.powi(2);
        let slip = wind - self.velocity;
        let drag = 0.5 * self.gas.density * self.gas.drag_coefficient * area * slip.length();
        let weight = (displaced - mass) * p.gravity * DVec3::Z;
        self.velocity += dt * (weight + drag * slip) / (inertia + drag * dt);
        self.state.center += dt * self.velocity;
        let axial_load = 0.5 * self.gas.density * area * p.radius
            * (0.5 * slip.truncate().length_squared() - slip.z * slip.z);
        let modal_inertia = 0.5 * inertia * p.radius.powi(2);
        let omega = (6.4 * PI * self.gas.tension * p.radius.powi(2) / modal_inertia).sqrt();
        let steps = (dt * omega / 0.22).ceil().max(1.) as usize;
        let h = dt / steps as f64;
        let scale = (self.state.volume * 3. / (4. * PI)).cbrt() / p.radius;
        for _ in 0..steps {
            let (_, slope) = self.flow.shape_forces(self.strain, self.gas.tension, scale);
            self.rate += h * (axial_load - slope) / modal_inertia;
            self.rate /= 1. + h * self.gas.damping;
            self.strain += h * self.rate;
        }
        self.equilibrate(ambient);
        self.circulation += (spin - self.circulation) * (1. - (-dt * 4.).exp());
        self.flow.set_surface(self.state.axes, self.circulation);
        if let Some(waves) = &mut self.waves {
            waves.advance(dt, pressure, self.gas.damping);
            self.flow.apply_waves(self.state.axes, waves.shape);
        }
        if self.bridge != DVec3::ZERO {
            let rate = (self.gas.tension / (self.gas.density * p.radius.powi(3))).sqrt();
            // The relaxing bridge drives the l=2 capillary mode. Inertia
            // gives an overshoot after the contact waist disappears.
            let omega = (8. * self.gas.tension
                / (p.radius.powi(2) * (self.liquid_mass / (4. * PI * p.radius.powi(2))
                    + self.gas.density * p.radius * (0.5 + 1. / 3.)))).sqrt();
            let steps = (omega * dt / 0.15).ceil().max(1.) as usize;
            let h = dt / steps as f64;
            for _ in 0..steps {
                let forcing = -0.16 * self.bridge.length_squared();
                self.recoil_rate += h * omega.powi(2) * (forcing - self.recoil);
                self.recoil_rate /= 1. + h * (self.gas.damping + 0.14 * omega);
                self.recoil += h * self.recoil_rate;
                self.bridge *= (-rate * h).exp();
            }
            if self.bridge.length() < 1e-5 {
                if self.recoil.abs() + self.recoil_rate.abs() / omega < 1e-5 {
                    self.bridge = DVec3::ZERO;
                    self.recoil = 0.;
                    self.recoil_rate = 0.;
                } else {
                    self.bridge = self.bridge.normalize() * 1e-5;
                }
            }
            self.set_constraints(&[]);
        }
        self.flow.advance(dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::film::FilmParameters;

    fn body(strain: f64) -> BubbleDynamics {
        let p = FilmParameters {
            radius: 0.02,
            gravity: 0.,
            density: 1000.,
            drag: 2.,
            elasticity: 1e-5,
            shear: 0.,
        };
        let flow = FilmFlow::new([32, 16], p, |_| {
            (4e-7, 1.)
        });
        let gas = Gas {
            ambient_pa: 101325.,
            density: 1.2,
            tension: 0.032,
            drag_coefficient: 0.65,
            damping: 5.,
        };
        BubbleDynamics::new(flow, gas, DVec3::ZERO, DVec3::ZERO, strain)
    }

    #[test]
    fn unequal_cells_exchange_gas_and_drain_the_contact_patch() {
        let mut a = body(0.);
        let mut b = body(0.);
        b.state.center.x = 0.037;
        a.reference_pv += 0.8 * a.state.volume;
        a.state.pressure_pa += 0.8;
        let initial = a.gas_mass;
        let gas = a.gas_mass + b.gas_mass;
        let pv = a.reference_pv + b.reference_pv;
        let volume = a.flow.liquid_volume();
        let solute = a.flow.surfactant_integral();
        let mut network = FoamNetwork::default();
        network.resolve(&mut [&mut a, &mut b], crate::DT);
        assert!(a.gas_mass < initial && b.gas_mass > initial);
        assert!(((a.gas_mass + b.gas_mass) / gas - 1.).abs() < 1e-12);
        assert!(((a.reference_pv + b.reference_pv) / pv - 1.).abs() < 1e-12);
        assert!((a.flow.liquid_volume() / volume - 1.).abs() < 1e-12);
        assert!((a.flow.surfactant_integral() / solute - 1.).abs() < 1e-12);
        assert!(a.flow.cells.iter().any(|v| {
            v.x < 4e-7
        }));
        assert!(a.flow.cells.iter().any(|v| {
            v.x > 4e-7
        }));
        let n = DVec3::new(1., 0.12, 0.).normalize();
        let axis = a.shape().surface(DVec3::X).0.x;
        let side = a.shape().surface(n).0.x;
        assert!(side < axis);
    }

    #[test]
    fn foam_preserves_simultaneous_planes_and_merger_inventories() {
        let mut first = body(0.);
        let mut second = body(0.);
        let mut third = body(0.);
        second.state.center.x = 0.037;
        third.state.center.y = 0.037;
        let mut network = FoamNetwork::default();
        let dt = crate::DT;
        assert!(network.resolve(&mut [&mut first, &mut second, &mut third], dt).is_none());
        assert_eq!(network.edges().len(), 2);
        for n in [DVec3::X, DVec3::Y] {
            let point = first.shape().surface(n).0 * first.state.axes;
            assert!((point.dot(n) - (0.037 - network.settings.gap) * 0.5).abs() < 1e-8);
        }
        let mut inventory = 0.;
        let mut coating = 0.;
        let mut gas = 0.;
        let mut pv = 0.;
        let mut momentum = DVec3::ZERO;
        for b in [&first, &second, &third] {
            inventory += b.flow.liquid_volume();
            coating += b.flow.surfactant_integral();
            gas += b.gas_mass;
            pv += b.reference_pv;
            momentum += b.velocity * (b.gas_mass + b.liquid_mass);
        }
        network.settings.mobility = 100.;
        network.settings.rupture_thickness = 340e-9;
        for b in [&mut first, &mut second, &mut third] {
            b.advance(dt, DVec3::ZERO, DVec3::ZERO, 101325.);
        }
        let pair = network.resolve(&mut [&mut first, &mut second, &mut third], dt);
        assert_eq!(pair, Some([0, 1]));
        assert!(!first.in_contact());
        assert_eq!(network.edges().len(), 1);
        assert!(network.edges().contains_key(&[0, 1]));
        assert!(((first.flow.liquid_volume() + third.flow.liquid_volume()) / inventory - 1.).abs() < 1e-12);
        assert!(((first.flow.surfactant_integral() + third.flow.surfactant_integral()) / coating - 1.).abs() < 1e-12);
        assert!(((first.gas_mass + third.gas_mass) / gas - 1.).abs() < 1e-12);
        assert!(((first.reference_pv + third.reference_pv) / pv - 1.).abs() < 1e-12);
        for b in [&first, &third] {
            momentum -= b.velocity * (b.gas_mass + b.liquid_mass);
        }
        assert!(momentum.length() < 1e-13);
        let mut low = 0.0_f64;
        let mut high = 0.0_f64;
        for _ in 0..120 {
            first.advance(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325.);
            low = low.min(first.recoil);
            high = high.max(first.recoil);
        }
        assert!(low < -0.01 && high > 0.);
        assert!(first.recoil.abs() < 0.01);
    }

    #[test]
    fn breakup_keeps_both_inventories_and_replays_events() {
        let bubble = body(0.04);
        let event = bubble.breakup(DVec3::Y, 0.001);
        let total = bubble.film().liquid_volume();
        let coating = bubble.film().surfactant_integral();
        let end = event.sample(event.duration());
        println!("{} drops, fraction shed {}", end.drops.len(), 1. - end.front.rim_volume / total);
        assert!(!end.drops.is_empty());
        assert!(end.front.rim_volume > 0.);
        for i in 0..=121 {
            let t = event.duration() * f64::from(i) / 120.;
            let state = event.sample(t);
            let mut water = state.front.rim_volume + state.front.film_volume;
            let mut soap = state.front.rim_surfactant + state.front.film_surfactant;
            for drop in state.drops {
                assert!(drop.birth <= t && drop.position(t).is_finite() && drop.radius() > 0.);
                water += drop.volume;
                soap += drop.surfactant;
            }
            assert!((water / total - 1.).abs() < 1e-10);
            assert!((soap / coating - 1.).abs() < 1e-10);
        }
        assert_eq!(event.sample(0.).drops.len(), 0);
    }

    #[test]
    fn contact_separates_caps_preserving_momentum_and_water() {
        let mut a = body(0.);
        let mut b = body(0.);
        b.state.center.x = 0.036;
        a.velocity.x = 0.1;
        b.velocity.x = -0.08;
        let momentum = a.velocity * a.effective_mass() + b.velocity * b.effective_mass();
        let v = a.film().liquid_volume();
        assert!(a.resolve_contact(&mut b, crate::DT, 1e-5));
        let left = a.state.center + a.shape().surface(DVec3::X).0 * a.state.axes;
        let right = b.state.center + b.shape().surface(-DVec3::X).0 * b.state.axes;
        assert!((right.x - left.x - 1e-5).abs() < 1e-11);
        assert!(a.velocity.x < 0.1 && b.velocity.x > -0.08);
        assert!((momentum - a.velocity * a.effective_mass() - b.velocity * b.effective_mass()).length() < 1e-15);
        assert_eq!(v, a.film().liquid_volume());
        for _ in 0..45 {
            a.advance(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325.);
            b.advance(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325.);
            a.resolve_contact(&mut b, crate::DT, 1e-5);
        }
        assert!(a.state.center.distance(b.state.center) > 0.04);
        assert!(a.contact.is_none() && b.contact.is_none());
    }

    #[test]
    fn humidity_changes_failure_time_and_surfactant_is_nonvolatile() {
        let lifetime = |relative_humidity| {
            let air = super::super::Drying {
                relative_humidity,
                transfer_velocity: 0.02,
                saturated_vapor_density: 0.017,
                seed_m: 1e-9,
                hamaker: 4e-20,
                viscosity: 1e-3,
            };
            let mut film = body(0.);
            let soap = film.film().surfactant_integral();
            let start = film.film().liquid_volume();
            for tick in 1..=960 {
                film.advance(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325.);
                if film.dry(crate::DT, air).is_some() {
                    assert!(film.film().liquid_volume() < 0.1 * start);
                    assert!((film.film().surfactant_integral() / soap - 1.).abs() < 1e-10);
                    return tick;
                }
            }
            0
        };
        let dry = lifetime(0.1);
        let humid = lifetime(0.6);
        println!("failure ticks dry {dry}, humid {humid}");
        assert!(dry > 0 && humid > dry);
        assert_eq!(lifetime(1.), 0);
    }

    #[test]
    fn local_load_changes_thickness_then_relaxes() {
        let mut b = body(0.);
        b.enable_waves([DVec3::X, DVec3::Y, DVec3::Z], [0.; 3]);
        let liquid = b.film().liquid_volume();
        let soap = b.film().surfactant_integral();
        for _ in 0..30 {
            b.advance_loaded(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325., [0.8, 0., 0.]);
        }
        let high = b.shape().surface(DVec3::X).0.length();
        let low = b.shape().surface(-DVec3::X).0.length();
        assert!(high - low > 0.01);
        assert!(b.film().thickness().any(|h| {
            h < 3.95e-7
        }));
        for _ in 0..480 {
            b.advance(crate::DT, DVec3::ZERO, DVec3::ZERO, 101325.);
        }
        assert!(b.shape().bound() < 1.001);
        assert!((b.film().liquid_volume() / liquid - 1.).abs() < 1e-12);
        assert!((b.film().surfactant_integral() / soap - 1.).abs() < 1e-12);
    }

    #[test]
    fn pressure_dilation_and_closed_circulation() {
        let mut b = body(0.);
        let start = b.state();
        assert!((start.pressure_pa - 101325. - 6.4).abs() < 1e-9);
        for _ in 0..50 {
            b.advance(crate::DT, DVec3::ZERO, DVec3::new(2., 3., 1.), 85000.);
        }
        let end = b.state();
        assert!(end.volume > start.volume * 1.18);
        assert!((end.pressure_pa * end.volume / (start.pressure_pa * start.volume) - 1.).abs() < 1e-12);
        let ratio = (start.volume / end.volume).powf(2. / 3.);
        for h in b.film().thickness() {
            assert!((h / 4e-7 - ratio).abs() < 1e-11);
        }
        let gamma = 0.032 + 1e-5 * (1. - ratio);
        assert!((end.pressure_pa - 85000. - 4. * gamma / end.axes.x).abs() < 1e-8);
    }

    #[test]
    fn capillary_restoration_preserves_both_inventories() {
        let mut b = body(0.14);
        let liquid = b.film().liquid_volume();
        let surfactant = b.film().surfactant_integral();
        let mut crossed = false;
        for _ in 0..480 {
            b.advance(crate::DT, DVec3::ZERO, DVec3::X, 101325.);
            if b.state.axes.z < b.state.axes.x {
                crossed = true;
            }
        }
        assert!(crossed);
        assert!((b.state.axes.z / b.state.axes.x - 1.).abs() < 0.003);
        assert!((b.film().liquid_volume() / liquid - 1.).abs() < 1e-12);
        assert!((b.film().surfactant_integral() / surfactant - 1.).abs() < 1e-12);
    }
}
