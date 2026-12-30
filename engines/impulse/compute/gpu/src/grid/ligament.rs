//! Accepted-step, equal-volume subgrid breakup on the liquid's own marker IDs.
use super::{Exchange, Grid, Parcel, Record, vector};
use crate::{
    compute::{Kernel, download, uniform},
    storage,
};
use wgpu::{Buffer, Device, Queue};

pub struct Ligaments {
    owner: Buffer,
    state: Buffer,
    heads: Buffer,
    counters: Buffer,
    sections: Buffer,
    thin: Kernel,
    separate: Kernel,
    claims: Buffer,
    gather: Option<Kernel>,
    /// Published sections and unstable sections in the last accepted step.
    pub active: u32,
    pub unstable: u32,
    /// Number of interior satellites among the most recent cuts.
    pub satellites: u32,
    /// Interior beads with two tracked links still awaiting detachment.
    pub pending_satellites: u32,
    interior: bool,
    viscosity: f32,
    rim_flux: bool,
    dispersion: bool,
    /// Active sections receiving liquid through their moving root this step.
    pub fed_sections: u32,
}

impl Ligaments {
    pub fn new(d: &Device, grid: &Grid) -> Self {
        Self::build(d, grid, false, false)
    }

    /// Also track the two necks of an isolated, stretching interior bead.
    pub fn with_satellites(d: &Device, grid: &Grid) -> Self {
        Self::build(d, grid, true, false)
    }

    /// Withdraw a coherent neighborhood at each pinch, preserving its
    /// center of mass, linear momentum and orbital plus affine spin.
    pub fn with_beads(d: &Device, grid: &Grid) -> Self {
        assert!(grid.capacity <= 1 << 20);
        Self::build(d, grid, true, true)
    }

    /// Apply viscous resistance during neck drainage in simulation units.
    pub fn with_viscosity(mut self, kinematic_viscosity: f32) -> Self {
        assert!(kinematic_viscosity.is_finite() && kinematic_viscosity >= 0.);
        self.viscosity = kinematic_viscosity;
        self
    }

    /// Sample the advected, equal-volume markers on the inlet side of
    /// stretching sections. Does not introduce an extra particle pool.
    pub fn with_rim_flux(mut self) -> Self {
        self.rim_flux = true;
        self
    }

    /// Weight the initial drainage rate by the unstable bridge wavelength.
    pub fn with_dispersion(mut self) -> Self {
        self.dispersion = true;
        self
    }

    fn build(d: &Device, grid: &Grid, interior: bool, beads: bool) -> Self {
        assert!(grid.params.mode < 3);
        let src = concat!(
            include_str!("../bins.wgsl"),
            "\n",
            include_str!("common.wgsl"),
            "\n",
            include_str!("ligament.wgsl")
        );
        Self {
            owner: grid.pool.state().clone(),
            // WGSL Neck has a 16-byte alignment and a 32-byte Midspan tail.
            state: storage(d, u64::from(grid.capacity) * 64),
            heads: storage(d, u64::from(grid.capacity) * 4),
            counters: storage(d, 24),
            // A draining bead can expose two independently thinning sections.
            sections: storage(d, u64::from(grid.capacity) * if interior {
                64
            } else {
                32
            }),
            thin: Kernel::new(d, src, "thin"),
            separate: Kernel::new(d, src, "separate"),
            claims: storage(d, u64::from(grid.capacity) * 4),
            gather: beads.then(|| {
                Kernel::new(d, src, "gather_bead")
            }),
            active: 0,
            unstable: 0,
            satellites: 0,
            pending_satellites: 0,
            interior,
            viscosity: 0.,
            rim_flux: false,
            dispersion: false,
            fed_sections: 0,
        }
    }

    /// Read-only GPU view for surface extraction. Each active section stores
    /// (tip xyz, neck radius), (root xyz, undrained radius) in world units.
    /// The first counter is the number of cuts, the second the section count.
    pub fn sections(&self) -> (&Buffer, &Buffer) {
        (&self.sections, &self.counters)
    }

    /// Call once per accepted interval, before other transfers. A cut hands
    /// the actual tip slot, its momentum and its affine spin to the caller.
    #[must_use]
    pub fn advance(
        &mut self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        exchange: &mut Exchange,
        dt: f32,
    ) -> Vec<Parcel> {
        assert_eq!(self.owner, exchange.owner);
        assert_eq!(&self.owner, grid.pool.state());
        let volume = grid.capillary_marker_volume.expect("breakup requires an equal marker volume");
        let sigma = grid.surface_tension_over_density;
        assert!(volume.is_finite() && volume > 0.);
        assert!(dt.is_finite() && dt > 0. && sigma.is_finite() && sigma >= 0.);
        let mut params = grid.params;
        params.law[0] = volume.cbrt();
        params.law[1] = f32::from(self.interior);
        params.law[2] = self.viscosity;
        params.law[3] = f32::from(self.rim_flux);
        params.material[0] = sigma;
        params.material[2] = f32::from(self.dispersion);
        params.gravity_dt[3] = dt;
        let config = uniform(d, &params);
        let mut e = d.create_command_encoder(&Default::default());
        let live = grid.pool.indirect();
        // Positions and ownership can change after the main P2G pass.
        grid.bins.build(d, &mut e, &self.owner, live);
        e.clear_buffer(&self.counters, 0, None);
        e.clear_buffer(&self.heads, 0, None);
        let state = (10, &self.state);
        let heads = (11, &self.heads);
        let stats = (14, &self.counters);
        self.thin.dispatch(
            d,
            &mut e,
            grid.capacity,
            &[
                (0, &grid.bins.geometry),
                (1, live),
                (2, &self.owner),
                (3, &grid.bins.offsets),
                (4, &grid.bins.ids),
                (5, &config),
                (9, &self.sections),
                state,
                heads,
                stats,
            ],
        );
        let claims = (15, &self.claims);
        if let Some(kernel) = &self.gather {
            e.clear_buffer(&self.claims, 0, None);
            kernel.dispatch(
                d,
                &mut e,
                grid.capacity,
                &[
                    (0, &grid.bins.geometry),
                    (1, live),
                    (2, &self.owner),
                    (3, &grid.bins.offsets),
                    (4, &grid.bins.ids),
                    (5, &config),
                    state,
                    claims,
                ],
            );
        }
        self.separate.dispatch(
            d,
            &mut e,
            grid.capacity,
            &[
                (1, live),
                (6, &grid.history),
                state,
                heads,
                (12, &exchange.records),
                (13, &self.owner),
                claims,
                stats,
            ],
        );
        q.submit([e.finish()]);
        let counts = download::<u32>(d, q, &self.counters, 6);
        self.fed_sections = counts[5];
        self.active = counts[1];
        self.unstable = counts[2];
        self.satellites = counts[3];
        self.pending_satellites = counts[4];
        let n = counts[0] as usize;
        let mut events = download::<Record>(d, q, &exchange.records, n);
        exchange.readback += 24 + (size_of::<Record>() * n) as u64;
        events.sort_unstable_by_key(|record| {
            (record.source, record.index)
        });
        let mut drops: Vec<Parcel> = Vec::with_capacity(n);
        let mut source = None;
        for record in events {
            let mut spin = exchange.spins.remove(&record.index).unwrap_or_default();
            if grid.params.mode == 2 {
                spin += vector(record.curl) * (0.25 * f64::from(grid.spacing).powi(2));
            }
            let parcel = Parcel {
                owner: self.owner.clone(),
                members: vec![(record.index, record.radius)],
                spin,
                center: record.position,
                velocity: record.velocity,
            };
            let id = record.source;
            if source == Some(id) {
                let previous = drops.pop().unwrap();
                drops.push(previous.coalesce(parcel));
            } else {
                drops.push(parcel);
                source = Some(id);
            }
        }
        drops
    }
}
