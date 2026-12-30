//! Conservative exchange with equal-volume liquid markers. The slot, lifetime
//! and reference label stay in the fixed pool. A negative radius means the
//! marker belongs to a parcel and cannot participate in the liquid solve.
use super::Grid;
use crate::{
    compute::{Kernel, download, upload},
    storage,
};
use athena_impulse::DVec3;
use std::collections::BTreeMap;
use wgpu::{Buffer, Device, Queue};

#[path = "ligament.rs"]
mod ligament;
pub use ligament::Ligaments;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Record {
    position: [f32; 3],
    index: u32,
    velocity: [f32; 3],
    radius: f32,
    curl: [f32; 3],
    source: u32,
}

fn vector(v: [f32; 3]) -> DVec3 {
    DVec3::from_array(v.map(f64::from))
}

fn packed(v: DVec3) -> [f32; 3] {
    v.as_vec3().to_array()
}

pub struct Request {
    pub source: [f32; 3],
    pub support: f32,
    pub velocity: [f32; 3],
    pub markers: usize,
}

/// A parcel owns the exact set of withdrawn slots until consumed by deposit.
#[must_use]
pub struct Parcel {
    owner: Buffer,
    members: Vec<(u32, f32)>,
    /// Angular momentum about the parcel centre divided by marker mass.
    pub spin: DVec3,
    pub center: [f32; 3],
    pub velocity: [f32; 3],
}

impl Parcel {
    pub fn count(&self) -> usize {
        self.members.len()
    }

    pub fn angular_momentum(&self) -> DVec3 {
        self.spin + vector(self.center).cross(vector(self.velocity)) * self.count() as f64
    }

    /// Merge contacting parcels from the same equal-volume pool. Transfer
    /// orbital angular momentum into spin, including f32 packing residuals.
    pub fn coalesce(mut self, mut other: Self) -> Self {
        assert_eq!(self.owner, other.owner);
        let angular = self.angular_momentum() + other.angular_momentum();
        let fraction = other.count() as f64 / (self.count() + other.count()) as f64;
        self.center = packed(vector(self.center).lerp(vector(other.center), fraction));
        self.velocity = packed(vector(self.velocity).lerp(vector(other.velocity), fraction));
        self.members.append(&mut other.members);
        self.spin = angular - vector(self.center).cross(vector(self.velocity)) * self.count() as f64;
        self
    }

    pub fn indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.members.iter().map(|m| {
            m.0
        })
    }
}

// A pure couple has no linear impulse. Solve I omega = L around the
// support centroid and apply delta-v = omega cross r. The small diagonal
// handles collinear supports. Return the part the actual f32 velocities
// could not carry (including roundoff and the bounded-speed remainder).
fn couple(records: &mut [Record], moment: DVec3) -> DVec3 {
    if records.len() < 2 || moment.length_squared() < 1e-28 {
        return moment;
    }
    let mut center = DVec3::ZERO;
    for r in records.iter() {
        center += vector(r.position);
    }
    center /= records.len() as f64;
    let mut inertia = [DVec3::ZERO; 3];
    let mut scale = 0f64;
    for r in records.iter() {
        let x = vector(r.position) - center;
        scale += x.length_squared();
        for (i, column) in inertia.iter_mut().enumerate() {
            column[i] += x.length_squared();
            *column -= x[i] * x;
        }
    }
    if scale <= 1e-24 {
        return moment;
    }
    for (i, column) in inertia.iter_mut().enumerate() {
        column[i] += 1e-8 * scale;
    }
    let [a, b, c] = inertia;
    let omega = DVec3::new(moment.dot(b.cross(c)), moment.dot(c.cross(a)), moment.dot(a.cross(b)))
        / a.dot(b.cross(c));
    let mut max_speed = 0f64;
    for r in records.iter() {
        max_speed = max_speed.max(omega.cross(vector(r.position) - center).length());
    }
    let omega = omega * (1.5 / max_speed.max(1.5));
    let mut remaining = moment;
    let mut impulse = DVec3::ZERO;
    let last = records.len() - 1;
    for (i, r) in records.iter_mut().enumerate() {
        let old = vector(r.velocity);
        let delta = if i == last {
            -impulse
        } else {
            omega.cross(vector(r.position) - center)
        };
        r.velocity = packed(old + delta);
        let applied = vector(r.velocity) - old;
        impulse += applied;
        remaining -= vector(r.position).cross(applied);
    }
    remaining
}

fn withdraw(
    grid: &Grid,
    spins: &mut BTreeMap<u32, DVec3>,
    records: &mut [Record],
    request: &Request,
    accept: &impl Fn([f32; 3]) -> bool,
) -> Option<Parcel> {
    let origin = vector(request.source);
    let support = f64::from(request.support).powi(2);
    let mut near = Vec::new();
    for (id, record) in records.iter().enumerate() {
        let r2 = vector(record.position).distance_squared(origin);
        if record.radius > 0. && r2 <= support {
            near.push((r2, record.index, id));
        }
    }
    if near.len() < request.markers || request.markers == 0 {
        return None;
    }
    near.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
    });
    let n = request.markers;
    let mut position = DVec3::ZERO;
    for &(_, _, id) in &near[..n] {
        position += vector(records[id].position);
    }
    let center = packed(position / n as f64);
    if !accept(center) {
        return None;
    }
    let mut angular = DVec3::ZERO;
    let mut momentum = DVec3::ZERO;
    let mut members = Vec::with_capacity(n);
    for &(_, _, id) in &near[..n] {
        let r = &mut records[id];
        angular += vector(r.position).cross(vector(r.velocity));
        if grid.params.mode == 2 {
            // Quadratic spline second moment is h²/4 on each MAC lattice.
            angular += vector(r.curl) * (0.25 * f64::from(grid.spacing).powi(2));
        }
        angular += spins.remove(&r.index).unwrap_or_default();
        momentum += vector(r.velocity);
        members.push((r.index, r.radius));
        r.radius = -r.radius;
        r.velocity = [0.; 3];
    }
    // Unit marker masses cancel. Bound recoil where the crest has few
    // neighbours. An isolated parcel simply inherits the donor momentum.
    let recoil = &near[n..near.len().min(5 * n)];
    let inherited = momentum / n as f64;
    let kick = vector(request.velocity) - inherited;
    let velocity = packed(inherited + kick.clamp_length_max(1.5 * recoil.len() as f64 / n as f64));
    let spin = angular - vector(center).cross(momentum);
    let mut remaining = momentum - n as f64 * vector(velocity);
    let mut torque = vector(center).cross(remaining);
    let mut support = Vec::with_capacity(recoil.len());
    for (i, &(_, _, id)) in recoil.iter().enumerate() {
        let r = &mut records[id];
        let old = vector(r.velocity);
        r.velocity = packed(old + remaining / (recoil.len() - i) as f64);
        remaining -= vector(r.velocity) - old;
        torque -= vector(r.position).cross(vector(r.velocity) - old);
        support.push(*r);
    }
    let residual = couple(&mut support, torque);
    for (&(_, _, id), record) in recoil.iter().zip(support) {
        records[id] = record;
    }
    Some(Parcel {
        spin: spin + residual,
        owner: grid.pool.state().clone(),
        members,
        center,
        velocity,
    })
}

enum Probe {
    Collect,
    Overlap,
    Swept,
}

pub struct Sweep {
    pub center: [f32; 3],
    pub displacement: [f32; 3],
    pub reach: f32,
}

pub struct Exchange {
    // Intrinsic angular momentum follows stable marker slots between transfers.
    spins: BTreeMap<u32, DVec3>,
    owner: Buffer,
    neighbours: Kernel,
    contacts: Kernel,
    swept: Kernel,
    apply: Kernel,
    records: Buffer,
    pub readback: u64,
}

impl Exchange {
    pub fn new(d: &Device, grid: &Grid) -> Self {
        assert!(grid.params.mode < 3);
        let src = include_str!("spray.wgsl");
        Self {
            owner: grid.pool.state().clone(),
            spins: BTreeMap::new(),
            neighbours: Kernel::new(d, src, "neighbours"),
            contacts: Kernel::new(d, src, "contacts"),
            swept: Kernel::new(d, src, "swept_contacts"),
            apply: Kernel::new(d, src, "apply_records"),
            records: storage(d, u64::from(grid.capacity) * size_of::<Record>() as u64),
            readback: 0,
        }
    }

    fn query(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        regions: &[[f32; 4]],
        kind: Probe,
    ) -> Vec<u32> {
        if regions.is_empty() {
            return Vec::new();
        }
        assert_eq!(&self.owner, grid.pool.state());
        let probes = upload(d, regions);
        let size = match kind {
            Probe::Collect => 1,
            Probe::Overlap => regions.len(),
            Probe::Swept => regions.len() / 2,
        };
        let counts = storage(d, size as u64 * 4);
        let mut e = d.create_command_encoder(&Default::default());
        e.clear_buffer(&counts, 0, None);
        let args = [
            (0, grid.pool.state()),
            (1, grid.pool.indirect()),
            (2, &probes),
            (4, &counts),
            (3, &self.records),
            (5, &grid.history),
        ];
        match kind {
            Probe::Collect => {
                self.neighbours.dispatch(d, &mut e, grid.capacity, &args);
            }
            Probe::Overlap => {
                self.contacts.dispatch(d, &mut e, grid.capacity, &args[..4]);
            }
            Probe::Swept => {
                self.swept.dispatch(d, &mut e, grid.capacity, &args[..4]);
            }
        }
        q.submit([e.finish()]);
        self.readback += 4 * size as u64;
        download(d, q, &counts, size)
    }

    /// Live liquid marker count in each ball (xyz, radius).
    pub fn contacts(&mut self, d: &Device, q: &Queue, grid: &Grid, regions: &[[f32; 4]]) -> Vec<u32> {
        self.query(d, q, grid, regions, Probe::Overlap)
    }

    /// Count approaching contacts with live markers over the last step.
    /// Each sweep uses the end center and the sum of the contact radii.
    pub fn swept_contacts(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        sweeps: &[Sweep],
        dt: f32,
    ) -> Vec<u32> {
        assert!(dt.is_finite() && dt > 0.);
        let mut regions = Vec::with_capacity(sweeps.len() * 2);
        for sweep in sweeps {
            assert!(sweep.reach > 0. && sweep.reach.is_finite());
            assert!(vector(sweep.center).is_finite() && vector(sweep.displacement).is_finite());
            let [x, y, z] = sweep.center;
            let [dx, dy, dz] = sweep.displacement;
            regions.push([x, y, z, sweep.reach]);
            regions.push([dx, dy, dz, dt]);
        }
        self.query(d, q, grid, &regions, Probe::Swept)
    }

    fn write(&self, d: &Device, q: &Queue, grid: &Grid, changes: &[Record]) {
        if changes.is_empty() {
            return;
        }
        let values = upload(d, changes);
        let mut e = d.create_command_encoder(&Default::default());
        self.apply.dispatch(
            d,
            &mut e,
            changes.len() as u32,
            &[(0, grid.pool.state()), (3, &values), (5, &grid.history)],
        );
        q.submit([e.finish()]);
    }

    /// Requests are settled in order against one shared snapshot. Each
    /// withdrawal succeeds in full or leaves its donors untouched.
    pub fn emit(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        requests: &[Request],
    ) -> Vec<Option<Parcel>> {
        self.emit_if(d, q, grid, requests, |_| {
            true
        })
    }

    /// Reject an obstructed center of mass before reserving donor markers
    /// or transferring momentum. Rejected requests leave spin untouched.
    pub fn emit_if(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        requests: &[Request],
        accept: impl Fn([f32; 3]) -> bool,
    ) -> Vec<Option<Parcel>> {
        if requests.is_empty() {
            return Vec::new();
        }
        let mut regions = Vec::new();
        for request in requests {
            let [x, y, z] = request.source;
            assert!(request.support.is_finite() && request.support > 0.);
            assert!(vector(request.source).is_finite() && vector(request.velocity).is_finite());
            regions.push([x, y, z, request.support]);
        }
        let n = self.query(d, q, grid, &regions, Probe::Collect)[0] as usize;
        let mut records = download::<Record>(d, q, &self.records, n);
        self.readback += (size_of::<Record>() * n) as u64;
        let mut parcels = Vec::new();
        for request in requests {
            parcels.push(withdraw(grid, &mut self.spins, &mut records, request, &accept));
        }
        self.write(d, q, grid, &records);
        parcels
    }

    /// Spin in an unresolved degree of freedom, divided by marker mass.
    /// Add to orbital momentum and, for APIC, the live affine moments.
    pub fn bulk_spin(&self) -> DVec3 {
        self.spins.values().copied().sum()
    }

    /// Return owned markers with their centre-of-mass velocity and rotation.
    /// The caller supplies contact positions in the same order as indices().
    pub fn deposit(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        parcel: Parcel,
        positions: &[[f32; 3]],
    ) {
        assert_eq!(&self.owner, grid.pool.state());
        assert_eq!(parcel.owner, self.owner);
        assert_eq!(parcel.count(), positions.len());
        assert!(vector(parcel.velocity).is_finite());
        let mut torque = parcel.angular_momentum();
        let mut changes = Vec::with_capacity(positions.len());
        for (&position, (index, radius)) in positions.iter().zip(parcel.members) {
            assert!(index < grid.capacity && vector(position).is_finite());
            for (a, coordinate) in position.iter().enumerate() {
                let cell = (*coordinate - grid.origin[a]) / grid.spacing;
                assert!(cell >= 0. && cell < grid.params.cells[a] as f32);
            }
            torque -= vector(position).cross(vector(parcel.velocity));
            changes.push(Record {
                position,
                index,
                radius,
                velocity: parcel.velocity,
                curl: [0.; 3],
                source: index,
            });
        }
        let unresolved = couple(&mut changes, torque);
        if unresolved.length_squared() > 1e-18 {
            // One point or a line cannot support every rotation. Transfer
            // the rest as a pure couple to liquid around the landing site.
            let [x, y, z] = parcel.center;
            let region = [[x, y, z, 2.5 * grid.spacing]];
            let n = self.query(d, q, grid, &region, Probe::Collect)[0] as usize;
            let mut neighbours = download::<Record>(d, q, &self.records, n);
            self.readback += (size_of::<Record>() * n) as u64;
            neighbours.sort_unstable_by_key(|r| {
                r.index
            });
            let residual = couple(&mut neighbours, unresolved);
            for r in &changes {
                self.spins.insert(r.index, residual / changes.len() as f64);
            }
            changes.extend(neighbours);
        }
        self.write(d, q, grid, &changes);
    }
}
