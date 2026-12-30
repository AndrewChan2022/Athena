//! Secondary droplets sampled on solver ticks, independent of shutter timing.
use super::liquid::{DT, DX, HALF, KINEMATIC_VISCOSITY, RADIUS, TENSION_OVER_DENSITY};
use glam::Vec3;
use athena_prism::capture::Headless;
use impulse_fields::compute::{Kernel, download, upload};
use impulse_fields::grid::{
    Grid,
    spray::{Exchange, Parcel, Request, Sweep},
};
use wgpu::{Buffer, Device};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Candidate {
    position: [f32; 3],
    index: f32,
    velocity: [f32; 3],
    present: f32,
}

pub struct Sampler {
    candidates: Kernel,
    collect: Kernel,
    winners: Buffer,
    samples: Buffer,
}

impl Sampler {
    pub fn new(d: &Device) -> Self {
        let src = include_str!("spray.wgsl");
        Self {
            candidates: Kernel::new(d, src, "candidates"),
            collect: Kernel::new(d, src, "collect"),
            winners: upload(d, &[0u32; 20]),
            samples: upload(d, &[0u32; 160]),
        }
    }

    pub fn read(&self, gpu: &Headless, points: &Buffer) -> Vec<Candidate> {
        let d = &gpu.device;
        let mut e = d.create_command_encoder(&Default::default());
        let args = [(0, points), (1, &self.winners), (2, &self.samples)];
        let n = points.size() / 32;
        assert!(n <= 1 << 20);
        e.clear_buffer(&self.winners, 0, None);
        self.candidates.dispatch(d, &mut e, n as u32, &args[..2]);
        self.collect.dispatch(d, &mut e, 20, &args);
        gpu.queue.submit([e.finish()]);
        download(d, &gpu.queue, &self.samples, 20)
    }
}

// The same parcel slot can land and be launched again on the same tick.
// Pair it with its original launch time for the lifetime of a droplet.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DropId {
    tick: u32,
    slot: u32,
}

#[cfg(test)]
impl DropId {
    pub(super) fn fixture(tick: u32, slot: u32) -> Self {
        Self {
            tick,
            slot,
        }
    }
}

// The stretching axis is unoriented. Transport the previous ring basis by
// the shortest turn, even through an apex or a reversal at a wall.
fn transport_frame(previous: glam::Quat, velocity: Vec3) -> glam::Quat {
    let axis = previous * Vec3::Z;
    let mut next = velocity.normalize_or(axis);
    if next.dot(axis) < 0. {
        next = -next;
    }
    (glam::Quat::from_rotation_arc(axis, next) * previous).normalize()
}

#[derive(Default, Debug)]
pub struct SprayStats {
    pub emitted: usize,
    pub merged: usize,
    pub landed: usize,
    pub lifetime_ticks: u64,
    pub longest_ticks: u32,
    pub max_markers: usize,
    #[cfg(test)]
    pub landing_sizes: std::collections::BTreeMap<usize, usize>,
    #[cfg(test)]
    pub landing_ages: [usize; 5],
}

pub struct Drop {
    born: u32,
    pub id: DropId,
    pub frame: glam::Quat,
    pub center: Vec3,
    pub rest: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub parcel: Parcel,
    pub orientation: glam::Quat,
}

pub struct Spray {
    spacing: f32,
    volume: f32,
    pub capillary: bool,
    pub swept: bool,
    pub sheet: bool,
    pub cavity: Option<super::closure::Cavity>,
    pub stats: SprayStats,
    pub exchange: Exchange,
    pub withdrawn: usize,
    pub returned: usize,
    pub drops: Vec<Drop>,
    pub rebounded: bool,
}

fn hash(mut value: u32) -> f32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846ca68b);
    (value ^ (value >> 16)) as f32 / u32::MAX as f32
}

const BALL_VOLUME: f32 = 4. * std::f32::consts::PI / 3.;

fn can_merge(offset: Vec3, relative: Vec3, a: f32, b: f32, forming: bool, spacing: f32) -> bool {
    // Adjacent release supports can overlap for half a capillary time.
    // After that only approaching contacts may merge.
    let reach = if forming {
        a + b + spacing
    } else {
        a + b
    };
    if a.max(b) > 0.05 || offset.length_squared() > reach * reach || (!forming && offset.dot(relative) >= 0.) {
        return false;
    }
    let combined = (a.powi(3) + b.powi(3)).cbrt();
    let reduced = a.powi(3) * b.powi(3) / combined.powi(3);
    let saved = a * a + b * b - combined * combined;
    combined <= 0.05 && reduced * relative.length_squared() <= 6. * TENSION_OVER_DENSITY * saved
}

impl Drop {
    // Small-amplitude l=2 mode. Integrate analytically from release or merger.
    // Uniform translation alone cannot sustain a fixed prolate shape.
    pub fn stretch(&self, tick: u32) -> f32 {
        let age = (tick - self.id.tick) as f32 * DT;
        let decay = 5. * KINEMATIC_VISCOSITY / self.radius.powi(2);
        let omega = (8. * TENSION_OVER_DENSITY / self.radius.powi(3) - decay * decay).max(0.).sqrt();
        1. + 0.15 * (-decay * age).exp() * (omega * age).cos()
    }
}

fn request(source: Vec3, radius: f32, velocity: Vec3, support: f32, volume: f32) -> Request {
    let markers = (BALL_VOLUME * radius.powi(3) / volume).round().max(1.) as usize;
    Request {
        source: source.to_array(),
        velocity: velocity.to_array(),
        support,
        markers,
    }
}

fn rim(samples: &[Candidate], tick: u32) -> Vec<Request> {
    let mut requests = Vec::new();
    for p in &samples[..19] {
        let seed = (p.index as u32).wrapping_mul(31).wrapping_add(101 * tick);
        if p.present == 0. || hash(seed) > 0.22 {
            continue;
        }
        let center = Vec3::from(p.position);
        let tangent = Vec3::Z.cross(center).normalize_or_zero();
        let inherited = Vec3::from(p.velocity);
        let velocity = inherited * Vec3::new(0.81, 0.81, 0.73)
            + Vec3::Z * (0.74 + 0.97 * hash(seed + 1))
            + tangent * (0.84 * hash(seed + 2) - 0.42);
        let radius = 0.009 + 0.014 * hash(seed + 3).powi(2);
        requests.push(request(center, radius, velocity, 2.5 * DX, (0.5 * DX).powi(3)));
    }
    requests
}

impl Spray {
    pub fn new(d: &Device, grid: &Grid, spacing: f32) -> Self {
        Self {
            spacing,
            volume: spacing.powi(3),
            capillary: false,
            swept: false,
            sheet: false,
            cavity: None,
            stats: SprayStats::default(),
            exchange: Exchange::new(d, grid),
            withdrawn: 0,
            returned: 0,
            drops: Vec::new(),
            rebounded: false,
        }
    }

    // Model the unresolved axial jet from the inner wall after the
    // impactor bottoms out. The source only selects donors. Exchange
    // places the parcel at their centroid and transfers recoil and spin.
    pub fn rebound(&mut self, gpu: &Headless, grid: &Grid, rest: &[Vec3], tick: u32, work: f32, sphere: Vec3) {
        if self.rebounded || work <= 0. {
            return;
        }
        let radius = 0.081f32;
        let mass = 1000. * BALL_VOLUME * radius.powi(3);
        let speed = if let Some(cavity) = &mut self.cavity {
            if !cavity.close(-super::liquid::FLOOR - RADIUS, self.spacing) {
                return;
            }
            cavity.launch_speed(work, mass)
        } else {
            if (tick as f32) * DT < 0.5 * (RADIUS / 9.81).sqrt() {
                return;
            }
            (2. * 0.0195 * work / mass).sqrt().min(4.55)
        };
        let velocity = Vec3::new(-0.08, 0.035, speed);
        let parcels = if self.cavity.is_some() {
            let source = Vec3::Z * (RADIUS + self.spacing);
            let jet = request(source, radius, velocity, 2.5 * RADIUS, self.volume);
            let clearance = RADIUS + (jet.markers as f32 * self.volume / BALL_VOLUME).cbrt();
            self.exchange.emit_if(&gpu.device, &gpu.queue, grid, &[jet], |center| {
                Vec3::from(center).distance(sphere) >= clearance
            })
        } else {
            let jet = request(0.125 * Vec3::Z, radius, velocity, 2.1 * RADIUS, self.volume);
            self.exchange.emit(&gpu.device, &gpu.queue, grid, &[jet])
        };
        self.release(parcels.into_iter().flatten(), rest, tick);
    }

    pub fn emit(
        &mut self,
        gpu: &Headless,
        grid: &Grid,
        samples: &[Candidate],
        rest: &[Vec3],
        tick: u32,
        work: f32,
    ) {
        let mut requests = if tick <= 120 && !grid.refine_capillarity {
            rim(samples, tick)
        } else {
            Vec::new()
        };
        let core = samples[19];
        if tick >= 60 && !self.rebounded && core.present > 0. && core.position[2] >= -DX && work > 0. {
            let radius = 0.081f32;
            let mass = 1000. * BALL_VOLUME * radius.powi(3);
            let speed = (2. * 0.020 * work / mass).sqrt().min(4.55);
            let source = Vec3::from(core.position);
            requests.push(request(source, radius, Vec3::new(-0.08, 0.035, speed), 7. * DX, self.volume));
        }
        let parcels = self.exchange.emit(&gpu.device, &gpu.queue, grid, &requests);
        self.release(parcels.into_iter().flatten(), rest, tick);
    }

    pub fn release(&mut self, parcels: impl IntoIterator<Item = Parcel>, rest: &[Vec3], tick: u32) {
        for parcel in parcels {
            let radius = (parcel.count() as f32 * self.volume / BALL_VOLUME).cbrt();
            let mut label = Vec3::ZERO;
            for index in parcel.indices() {
                label += rest[index as usize];
            }
            self.withdrawn += parcel.count();
            self.rebounded |= radius > 0.05;
            let frame = if radius > 0.05 {
                glam::Quat::IDENTITY
            } else {
                transport_frame(glam::Quat::IDENTITY, Vec3::from(parcel.velocity))
            };
            let slot = parcel.indices().next().unwrap();
            self.stats.emitted += 1;
            self.drops.push(Drop {
                born: tick,
                id: DropId {
                    tick,
                    slot,
                },
                frame,
                orientation: glam::Quat::IDENTITY,
                center: Vec3::from(parcel.center),
                velocity: Vec3::from(parcel.velocity),
                rest: label / parcel.count() as f32,
                radius,
                parcel,
            });
        }
    }

    // Sweep along X and test exact separation only within possible contact.
    // Combine each parcel at most once per accepted step.
    pub fn combine(&mut self, tick: u32) {
        let mut order: Vec<_> = (0..self.drops.len()).collect();
        order.sort_by(|&i, &j| {
            self.drops[i].center.x.total_cmp(&self.drops[j].center.x)
        });
        // A forming lobe collects a half wavelength of the fastest
        // Rayleigh-Plateau mode (lambda ~ 9 radii). Bound this subgrid
        // estimate by one marker radius scale. Mature beads need contact.
        let support = if self.cavity.is_some() {
            4.5 * self.spacing
        } else if self.sheet {
            3.5 * self.spacing
        } else {
            self.spacing
        };
        let window = 0.5 * (support.powi(3) / TENSION_OVER_DENSITY).sqrt();
        let mut taken = vec![false; order.len()];
        let mut pairs = Vec::new();
        for (k, &i) in order.iter().enumerate() {
            let a = &self.drops[i];
            if taken[i] || a.radius > 0.05 {
                continue;
            }
            let mut closest = f32::INFINITY;
            let mut partner = None;
            for &j in &order[k + 1..] {
                let b = &self.drops[j];
                if b.center.x - a.center.x > a.radius + 0.05 + support {
                    break;
                }
                let offset = a.center - b.center;
                if taken[j] || offset.length_squared() >= closest {
                    continue;
                }
                let mut forming = (tick - a.born.min(b.born)) as f32 * DT <= window;
                if forming && self.cavity.is_some() {
                    // A gap that opens beyond the tracked section during
                    // drainage cannot sustain a capillary bridge.
                    let neck = a.radius.min(b.radius);
                    let drainage = (neck.powi(3) / TENSION_OVER_DENSITY).sqrt();
                    let predicted = offset + (a.velocity - b.velocity) * drainage.min(window);
                    forming = predicted.length() <= a.radius + b.radius + support;
                }
                if can_merge(offset, a.velocity - b.velocity, a.radius, b.radius, forming, support) {
                    closest = offset.length_squared();
                    partner = Some(j);
                }
            }
            if let Some(j) = partner {
                taken[j] = true;
                pairs.push((i, j));
            }
        }
        if pairs.is_empty() {
            return;
        }
        let mut slots: Vec<_> = self.drops.drain(..).map(Some).collect();
        for (i, j) in pairs {
            let mut drop = slots[i].take().unwrap();
            let other = slots[j].take().unwrap();
            let fraction = other.parcel.count() as f32 / (drop.parcel.count() + other.parcel.count()) as f32;
            drop.rest = drop.rest.lerp(other.rest, fraction);
            drop.parcel = drop.parcel.coalesce(other.parcel);
            drop.center = Vec3::from(drop.parcel.center);
            drop.velocity = Vec3::from(drop.parcel.velocity);
            drop.radius = (drop.parcel.count() as f32 * self.volume / BALL_VOLUME).cbrt();
            drop.born = drop.born.min(other.born);
            // New identity lets the shutter blend two shrinking volumes
            // with one growing volume instead of jumping the survivor.
            drop.id.tick = tick;
            drop.id.slot = drop.parcel.indices().min().unwrap();
            drop.frame = transport_frame(drop.frame, drop.velocity);
            self.stats.merged += 1;
            slots[i] = Some(drop);
        }
        self.drops.extend(slots.into_iter().flatten());
    }

    pub fn advance(&mut self, gpu: &Headless, grid: &Grid, sphere: Vec3, tick: u32, gravity: f32) {
        let mut regions = Vec::new();
        let mut sweeps = Vec::new();
        let mut ids = Vec::new();
        for (i, drop) in self.drops.iter_mut().enumerate() {
            // Uniform solid-sphere inertia, in marker-mass units. Gravity
            // and drag act through the centre and exert no torque.
            let inertia = 0.4 * drop.parcel.count() as f32 * drop.radius.powi(2);
            let rotation = glam::Quat::from_scaled_axis(drop.parcel.spin.as_vec3() * (DT / inertia));
            drop.orientation = (rotation * drop.orientation).normalize();
            let drag = 0.00065 / drop.radius;
            drop.velocity = (drop.velocity - Vec3::Z * (gravity * DT)) / (1. + drag * DT);
            let origin = drop.center;
            drop.center += DT * drop.velocity;
            // Match the lateral no-through-flow boundary of the finite tank.
            let edge = HALF - drop.radius;
            for a in 0..2 {
                if drop.center[a].abs() > edge {
                    drop.center[a] = drop.center[a].clamp(-edge, edge);
                    drop.velocity[a] = 0.;
                }
            }
            if drop.radius <= 0.05 {
                drop.frame = transport_frame(drop.frame, drop.velocity);
            }
            drop.parcel.center = drop.center.to_array();
            drop.parcel.velocity = drop.velocity.to_array();
            if self.swept && (drop.radius <= 0.05 || (self.cavity.is_some() && drop.velocity.z < 0.)) {
                sweeps.push(Sweep {
                    center: drop.center.to_array(),
                    displacement: (drop.center - origin).to_array(),
                    reach: drop.radius + (self.volume / BALL_VOLUME).cbrt(),
                });
                ids.push(i);
            } else if drop.velocity.z < 0. {
                let reach = 0.6 * drop.radius + 1.35 * self.spacing;
                regions.push(drop.center.extend(reach).to_array());
                ids.push(i);
            }
        }
        let mut overlaps = self.exchange.contacts(&gpu.device, &gpu.queue, grid, &regions).into_iter();
        let mut swept = self.exchange.swept_contacts(&gpu.device, &gpu.queue, grid, &sweeps, DT).into_iter();
        let hits: Vec<_> = ids.iter().map(|&index| {
            if self.swept && (self.drops[index].radius <= 0.05 || self.cavity.is_some()) {
                swept.next().unwrap()
            } else {
                overlaps.next().unwrap()
            }
        }).collect();
        // Descending indices preserve all unprocessed references.
        for (index, count) in ids.into_iter().zip(hits).rev() {
            let drop = &self.drops[index];
            let solid_contact = self.cavity.is_some()
                && drop.center.distance(sphere) <= RADIUS + drop.radius;
            if count == 0 && !solid_contact && drop.center.z > -2. * DX {
                continue;
            }
            let drop = self.drops.swap_remove(index);
            self.stats.landed += 1;
            if drop.radius <= 0.05 {
                let age = tick - drop.born;
                #[cfg(test)]
                {
                    let bucket = [3, 10, 25, 100].partition_point(|&end| {
                        age >= end
                    });
                    self.stats.landing_ages[bucket] += 1;
                    *self.stats.landing_sizes.entry(drop.parcel.count()).or_default() += 1;
                }
                self.stats.lifetime_ticks += u64::from(age);
                self.stats.longest_ticks = self.stats.longest_ticks.max(age);
                self.stats.max_markers = self.stats.max_markers.max(drop.parcel.count());
            }
            let positions = landing(&drop, sphere, self.spacing);
            self.returned += positions.len();
            self.exchange.deposit(&gpu.device, &gpu.queue, grid, drop.parcel, &positions);
        }
    }
}

// Restore equal-volume markers in a compact ball. Keep the original slots
// and labels even when the surface has moved since launch.
fn landing(drop: &Drop, sphere: Vec3, spacing: f32) -> Vec<[f32; 3]> {
    let n = drop.parcel.count();
    let extent = (drop.radius / spacing).ceil() as i32;
    let mut lattice = Vec::new();
    for z in -extent..=extent {
        for y in -extent..=extent {
            for x in -extent..=extent {
                lattice.push((x * x + y * y + z * z, x, y, z));
            }
        }
    }
    lattice.sort_unstable();
    let mut positions = Vec::with_capacity(n);
    let edge = HALF - 0.01 * DX;
    // A neck can break in the narrow gap under the impactor. Keep the
    // entire returned lattice inside the grid, including its bottom row.
    let floor = super::liquid::FLOOR;
    let inset = 0.5 * spacing;
    for (_, x, y, z) in lattice.into_iter().take(n) {
        let mut p = drop.center + spacing * Vec3::new(x as f32, y as f32, z as f32);
        let delta = p - sphere;
        if delta.length() < RADIUS {
            p = sphere + RADIUS * delta.normalize_or(Vec3::Z);
        }
        p.x = p.x.clamp(-edge, edge);
        p.y = p.y.clamp(-edge, edge);
        p.z = p.z.clamp(floor + inset, -3. * floor - inset);
        positions.push(p.to_array());
    }
    positions
}

#[test]
fn contact_requires_overlap_and_a_capillary_energy_budget() {
    let radius = 0.012;
    let touching = 2. * radius * Vec3::X;
    let approaching = -0.1 * Vec3::X;
    let spacing = 0.5 * DX;
    let gap = touching + 0.5 * spacing * Vec3::X;
    assert!(can_merge(touching, approaching, radius, radius, false, spacing));
    assert!(!can_merge(touching, -approaching, radius, radius, false, spacing));
    assert!(!can_merge(gap, approaching, radius, radius, false, spacing));
    assert!(can_merge(gap, approaching, radius, radius, true, spacing));
    assert!(!can_merge(touching, approaching * 50., radius, radius, true, spacing));
    assert!(!can_merge(touching, approaching, radius, 0.08, true, spacing));
}

#[test]
fn a_reversing_drop_keeps_its_ring_basis_and_relaunch_is_distinct() {
    let mut frame = glam::Quat::IDENTITY;
    for velocity in [Vec3::Z, Vec3::new(0.01, 0., 1.), Vec3::ZERO, Vec3::new(0., 0.01, -1.), -Vec3::Z] {
        let next = transport_frame(frame, velocity);
        assert!(frame.dot(next).abs() > 0.999);
        if velocity != Vec3::ZERO {
            assert!((next * Vec3::Z).dot(velocity.normalize()).abs() > 0.999);
        }
        frame = next;
    }
    let first = DropId {
        tick: 30,
        slot: 128,
    };
    let replacement = DropId {
        tick: 70,
        slot: 128,
    };
    assert!(first != replacement);
}
