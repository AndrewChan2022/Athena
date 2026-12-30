//! Wet foam with persistent adhesive contacts. Call after free advancement.
//! Each edge carries the thickness of its draining separating film.
use super::{BubbleDynamics, FilmFlow, PI};
use glam::DVec3;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
pub struct FoamSettings {
    /// Equilibrium overlap in units of the smaller support radius.
    pub adhesion: f64,
    pub gap: f64,
    pub initial_thickness: f64,
    /// Effective interfacial mobility in inverse pascal seconds.
    pub mobility: f64,
    /// Effective mass flux per unit separator area and pressure difference.
    pub permeability: f64,
    /// A zero threshold disables merger.
    pub rupture_thickness: f64,
}

impl Default for FoamSettings {
    fn default() -> Self {
        Self {
            adhesion: 0.15,
            gap: 12e-6,
            initial_thickness: 350e-9,
            mobility: 1.8,
            permeability: 2e-5,
            rupture_thickness: 0.,
        }
    }
}

#[derive(Default)]
pub struct FoamNetwork {
    pub settings: FoamSettings,
    edges: BTreeMap<[usize; 2], f64>,
}

impl FilmFlow {
    // Squeeze liquid into a wet border around the contact patch. Integrate
    // weights in the world metric and carry the nonvolatile solute with it.
    fn drain_patch(&mut self, axes: DVec3, axis: DVec3, radius: f64, fraction: f64) {
        if fraction <= 0. || radius <= 0. {
            return;
        }
        let mut transfer = glam::DVec2::ZERO;
        let mut growth = 0.;
        let mut recipients = Vec::new();
        let mut total = 0.;
        let width = (radius * 0.28).max(axes.max_element() * 0.06);
        for (i, &n) in self.directions.iter().enumerate() {
            let p = axes * n;
            if axis.dot(p) <= 0. {
                continue;
            }
            let radial = p.cross(axis);
            let d = radial.length();
            if d < radius {
                let f = fraction * (1. - (d / radius).powi(2));
                let amount = self.cells[i] * f;
                transfer += amount;
                self.cells[i] -= amount;
                if !self.growth.is_empty() {
                    let carried = self.growth[i] * f;
                    self.growth[i] -= carried;
                    growth += carried;
                }
            }
            let gap = (d - radius) / width;
            if gap.abs() < 2.5 {
                let weight = (-gap * gap).exp() / self.inverse_area_ratio[i];
                recipients.push((i, weight));
                total += weight;
            }
        }
        if total > 0. {
            for (i, w) in recipients {
                self.cells[i] += transfer * (w / total);
                if !self.growth.is_empty() {
                    self.growth[i] += growth * (w / total);
                }
            }
        } else {
            // On a grid coarser than the patch, return the inventory to
            // the closest cell rather than leaking it.
            let mut nearest = 0;
            for (i, &n) in self.directions.iter().enumerate() {
                if axis.dot(n) > axis.dot(self.directions[nearest]) {
                    nearest = i;
                }
            }
            self.cells[nearest] += transfer;
            if !self.growth.is_empty() {
                self.growth[nearest] += growth;
            }
        }
    }
}

impl BubbleDynamics {
    fn diffuse_gas(&mut self, receiver: &mut Self, requested: f64) {
        // Bound transfer by the mass required to equalize the instantaneous
        // pressure at fixed volume. Update geometry on the next free step.
        let delta = (self.state.pressure_pa - receiver.state.pressure_pa).max(0.);
        let specific = self.reference_pv / self.gas_mass;
        let equilibrium = delta / (specific * (self.state.volume.recip() + receiver.state.volume.recip()));
        let mass = requested.min(0.25 * equilibrium).min(0.01 * self.gas_mass);
        let share = mass / (receiver.gas_mass + receiver.liquid_mass + mass);
        receiver.velocity = receiver.velocity.lerp(self.velocity, share);
        self.gas_mass -= mass;
        receiver.gas_mass += mass;
        self.reference_pv -= specific * mass;
        receiver.reference_pv += specific * mass;
        self.state.pressure_pa = self.reference_pv / self.state.volume;
        receiver.state.pressure_pa = receiver.reference_pv / receiver.state.volume;
    }


    pub(super) fn set_constraints(&mut self, planes: &[(DVec3, DVec3)]) {
        self.contact = None;
        let shape = self.shape().constrained(planes, self.bridge, self.recoil);
        self.contact = Some(shape);
        self.flow.apply_waves(self.state.axes, shape);
    }

    fn joined(&self, other: &Self, axis: DVec3) -> Self {
        let a = &self.flow;
        let b = &other.flow;
        assert_eq!(a.size, b.size);
        assert_eq!(a.parameters.density, b.parameters.density);
        let mut p = a.parameters;
        p.radius = (a.parameters.radius.powi(3) + b.parameters.radius.powi(3)).cbrt();
        let mut merged = FilmFlow::new(a.size, p, |_| {
            (0., 0.)
        });
        // Blend material charts across the joining equator and normalize
        // each parent's weights so both inventories survive remapping.
        let ratio =
            a.parameters.radius.min(b.parameters.radius) / a.parameters.radius.max(b.parameters.radius);
        let distance = self.state.center.distance(other.state.center);
        let span = a.parameters.radius + b.parameters.radius;
        let bridge = axis * (ratio * (distance / span).clamp(0.4, 0.96));
        let shape = super::CapillaryShape::default().constrained(&[], bridge, 0.);
        let mut weights = vec![[0.; 2]; a.cells.len()];
        let mut sums = [glam::DVec2::ZERO; 2];
        for (i, n) in merged.directions.iter().enumerate() {
            let w = 0.5 + 0.5 * (4. * axis.dot(*n)).tanh();
            // Integrate the incident physical concentrations over the
            // actual lobe area, including the small joining waist.
            let area = shape.surface(*n).1.length();
            weights[i] = [
                (1. - w) * area * a.inverse_area_ratio[i],
                w * area * b.inverse_area_ratio[i],
            ];
            sums[0] += weights[i][0] * a.cells[i];
            sums[1] += weights[i][1] * b.cells[i];
        }
        let scale = |flow: &FilmFlow, sum: glam::DVec2| {
            glam::DVec2::new(flow.liquid_volume(), flow.surfactant_integral())
                / sum.max(glam::DVec2::splat(1e-100))
                / merged.area
        };
        let left = scale(a, sums[0]);
        let right = scale(b, sums[1]);
        for (i, w) in weights.into_iter().enumerate() {
            merged.cells[i] = left * w[0] * a.cells[i] + right * w[1] * b.cells[i];
        }
        let ma = self.gas_mass + self.liquid_mass;
        let mb = other.gas_mass + other.liquid_mass;
        let center = self.state.center.lerp(other.state.center, mb / (ma + mb));
        let velocity = self.velocity.lerp(other.velocity, mb / (ma + mb));
        let mut result = Self::new(merged, self.gas, center, velocity, 0.);
        result.reference_pv = self.reference_pv + other.reference_pv;
        result.gas_mass = self.gas_mass + other.gas_mass;
        result.circulation = self.circulation.lerp(other.circulation, mb / (ma + mb));
        result.equilibrate(self.gas.ambient_pa);
        result.flow.set_surface(result.state.axes, result.circulation);
        result.bridge = bridge;
        result.set_constraints(&[]);
        result
    }
}

impl FoamNetwork {
    pub fn edges(&self) -> &BTreeMap<[usize; 2], f64> {
        &self.edges
    }

    /// Keep the slice in stable order between steps. A successful merger
    /// replaces the first parent. Remove the returned second index in order.
    /// The model supports up to twelve simultaneous neighbors per cell.
    pub fn resolve(&mut self, bodies: &mut [&mut BubbleDynamics], dt: f64) -> Option<[usize; 2]> {
        let p = self.settings;
        assert!(dt > 0. && dt.is_finite());
        assert!((0.0..=0.3).contains(&p.adhesion) && p.gap >= 0.);
        assert!(p.mobility >= 0. && p.rupture_thickness >= 0. && p.initial_thickness > 0.);
        assert!(p.permeability.is_finite() && p.permeability >= 0.);
        let mut exchanges = Vec::new();
        let mut edges = BTreeMap::new();
        let mut caps = vec![Vec::new(); bodies.len()];
        let mut impulses = vec![DVec3::ZERO; bodies.len()];
        let mut failure = None;
        for (i, a) in bodies.iter().enumerate() {
            for (j, b) in bodies.iter().enumerate().skip(i + 1) {
                let delta = b.state.center - a.state.center;
                let distance = delta.length();
                let previous = self.edges.get(&[i, j]);
                let bound = a.shape().bound() * a.state.axes.max_element()
                    + b.shape().bound() * b.state.axes.max_element();
                if distance > 1.08 * bound + p.gap {
                    continue;
                }
                let n = if distance > 1e-12 {
                    delta / distance
                } else {
                    DVec3::X
                };
                let x = a.support(n);
                let y = b.support(-n);
                let r = x.min(y);
                let compression = x + y + p.gap - distance;
                if compression <= 0. && (previous.is_none() || compression < -0.5 * p.adhesion * r) {
                    continue;
                }
                let ma = a.effective_mass();
                let mb = b.effective_mass();
                let mass = ma * mb / (ma + mb);
                let fraction = b.gas.tension / (a.gas.tension + b.gas.tension);
                let k = 4. * PI * a.gas.tension * fraction;
                let damping = 1.5 * (k * mass).sqrt();
                let load =
                    k * (compression - p.adhesion * r) + damping * (a.velocity - b.velocity).dot(n);
                let impulse = n * (dt * load / (1. + dt * (damping + dt * k) / mass));
                impulses[i] -= impulse;
                impulses[j] += impulse;
                let overlap = compression.clamp(0., 0.55 * r);
                if overlap > 0. {
                    let curvature = ((a.state.pressure_pa - b.state.pressure_pa)
                        / (2. * (a.gas.tension + b.gas.tension))).clamp(-0.35 / r, 0.35 / r);
                    let wall = |dir: DVec3, axes: DVec3, d: f64, k: f64| {
                        let scale = d * (1. - 0.5 * k * d);
                        (dir * axes * ((1. - k * d) / scale), axes * axes * (0.5 * k / scale))
                    };
                    caps[i].push(wall(n, a.state.axes, x - fraction * overlap, curvature));
                    caps[j].push(wall(-n, b.state.axes, y - (1. - fraction) * overlap, -curvature));
                }
                let pressure = k * overlap / (PI * r * r);
                // Integrate dh/dt proportional to -pressure * h³ exactly
                // over this step. Normalize mobility at the initial thickness.
                let h = previous.copied().unwrap_or(p.initial_thickness);
                let resistance = 2. * p.mobility * pressure * dt * (h / p.initial_thickness).powi(2);
                let thickness = h / (1. + resistance).sqrt();
                if overlap > 0. {
                    let contact_radius = (2. * x * y * overlap / (x + y)).sqrt();
                    let delta = a.state.pressure_pa - b.state.pressure_pa;
                    let gas = dt * p.permeability * PI * contact_radius.powi(2) * delta;
                    exchanges.push((i, j, n, contact_radius, 1. - thickness / h, gas));
                }
                edges.insert([i, j], thickness);
                if p.rupture_thickness > 0. && thickness <= p.rupture_thickness && failure.is_none() {
                    failure = Some(([i, j], n));
                }
            }
        }
        for (i, body) in bodies.iter_mut().enumerate() {
            body.velocity += impulses[i] / body.effective_mass();
            if !caps[i].is_empty() {
                assert!(caps[i].len() <= 12);
                body.set_constraints(&caps[i]);
            }
        }
        for (i, j, n, radius, fraction, gas) in exchanges {
            let (left, right) = bodies.split_at_mut(j);
            let a = &mut left[i];
            let b = &mut right[0];
            a.flow.drain_patch(a.state.axes, n, radius, fraction);
            b.flow.drain_patch(b.state.axes, -n, radius, fraction);
            if gas > 0. {
                a.diffuse_gas(b, gas);
            } else {
                b.diffuse_gas(a, -gas);
            }
        }
        if let Some(([i, j], axis)) = failure {
            *bodies[i] = bodies[i].joined(bodies[j], axis);
            // Retain unaffected films and their drainage histories.
            self.edges.clear();
            for ([u, v], h) in edges {
                let remap = |id: usize| {
                    if id == j {
                        i
                    } else {
                        id - usize::from(id > j)
                    }
                };
                let mut key = [remap(u), remap(v)];
                if key[0] != key[1] {
                    key.sort_unstable();
                    let entry = self.edges.entry(key).or_insert(h);
                    *entry = entry.min(h);
                }
            }
            return Some([i, j]);
        }
        self.edges = edges;
        None
    }
}
