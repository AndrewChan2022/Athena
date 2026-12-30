//! GPU poly6 reconstruction with transported material coordinates.
//! Reference positions are indexed by persistent particle slot. Use a pool
//! with fixed births so a recycled slot cannot inherit an unrelated label.
use crate::{
    bins::Bins,
    compute::{Kernel, uniform, upload},
    particles::ParticlePool,
    storage,
};
use wgpu::{Buffer, CommandEncoder, Device};

pub struct Density {
    bins: Bins,
    normalize: Kernel,
    sample: Kernel,
    reference: Buffer,
    factors: Buffer,
    layout: Buffer,
    field: Buffer,
    count: u32,
    capacity: u32,
}

impl Density {
    /// Samples include a one-point empty halo for closed contour extraction.
    pub fn new(
        device: &Device,
        reference: &[[f32; 4]],
        origin: [f32; 3],
        dims: [u32; 3],
        cell: f32,
        spacing: f32,
    ) -> Self {
        assert!(cell > 0. && cell <= spacing && spacing.is_finite());
        let mut count = 1u32;
        for n in dims {
            assert!(n >= 3);
            count = count.checked_mul(n).expect("density grid overflow");
        }
        let limit = device.limits();
        assert!(count <= limit.max_compute_workgroups_per_dimension * 256);
        assert!(u64::from(count) * 16 <= u64::from(limit.max_storage_buffer_binding_size));
        let capacity = u32::try_from(reference.len()).expect("particle count overflow");
        let pitch = 2.65 * spacing;
        let bins = dims.map(|n| {
            (n as f32 * cell / pitch).ceil() as u32
        });
        let src = concat!(include_str!("bins.wgsl"), "\n", include_str!("density.wgsl"));
        let [x, y, z] = dims;
        Self {
            bins: Bins::new(device, capacity, origin, pitch, bins),
            normalize: Kernel::new(device, src, "normalize_particles"),
            sample: Kernel::new(device, src, "sample_density"),
            reference: upload(device, reference),
            factors: storage(device, u64::from(capacity) * 4),
            layout: uniform(device, &[x, y, z, cell.to_bits()]),
            field: storage(device, u64::from(count) * 16),
            count,
            capacity,
        }
    }

    /// Returns x-major vec4(displacement to rest, relative density).
    pub fn encode(&self, d: &Device, e: &mut CommandEncoder, pool: &ParticlePool) -> &Buffer {
        self.encode_state(d, e, pool, pool.state())
    }

    /// Reconstruct an interpolated marker state in the same slot order as the pool.
    pub fn encode_state(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        pool: &ParticlePool,
        state: &Buffer,
    ) -> &Buffer {
        assert_eq!(state.size(), pool.state().size());
        let b = &self.bins;
        b.build(d, e, state, pool.indirect());
        let args = [(0, &b.geometry), (2, state), (3, &b.offsets), (4, &b.ids), (5, &self.factors)];
        self.normalize.dispatch(
            d,
            e,
            self.capacity,
            &[args[0], args[1], args[2], args[3], args[4], (1, pool.indirect())],
        );
        self.sample.dispatch(
            d,
            e,
            self.count,
            &[
                args[0],
                args[1],
                args[2],
                args[3],
                args[4],
                (6, &self.layout),
                (7, &self.reference),
                (8, pool.slots()),
                (9, &self.field),
            ],
        );
        &self.field
    }
}

/// History at fixed solver times. Preview samples never commit history,
/// so changing the camera, FPS or shutter quadrature cannot drive the filter.
pub struct TrackedDensity {
    current: Density,
    transport: Kernel,
    remember: Kernel,
    anchors: Buffer,
    previous: Buffer,
    motion: Buffer,
    time: Option<f32>,
}

impl TrackedDensity {
    pub fn new(d: &Device, current: Density) -> Self {
        let source = concat!(
            include_str!("bins.wgsl"),
            "\n",
            include_str!("density.wgsl"),
            "\n",
            include_str!("tracking.wgsl")
        );
        Self {
            transport: Kernel::new(d, source, "transport"),
            remember: Kernel::new(d, source, "remember"),
            anchors: storage(d, 16 * u64::from(current.capacity)),
            previous: storage(d, current.field.size()),
            current,
            motion: storage(d, 16),
            time: None,
        }
    }

    /// Opt into a full lattice of backward displacements in world units.
    /// The fourth component is the confidence from matching active slots.
    pub fn with_motion(mut self, d: &Device) -> Self {
        self.motion = storage(d, self.current.field.size());
        self
    }

    pub fn motion(&self) -> &Buffer {
        assert_eq!(self.motion.size(), self.current.field.size());
        &self.motion
    }

    /// Reconstruct for display. Time is in simulation seconds.
    pub fn sample(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        pool: &ParticlePool,
        state: &Buffer,
        time: f32,
    ) -> &Buffer {
        assert!(time.is_finite());
        if self.motion.size() > 16 {
            e.clear_buffer(&self.motion, 0, None);
        }
        let Some(old) = self.time else {
            return self.current.encode_state(d, e, pool, state);
        };
        assert!(time >= old);
        if time == old {
            return &self.previous;
        }
        let grid = &self.current;
        let field = grid.encode_state(d, e, pool, state);
        let b = &grid.bins;
        let age = uniform(d, &(time - old));
        self.transport.dispatch(
            d,
            e,
            grid.count,
            &[
                (0, &b.geometry),
                (2, state),
                (3, &b.offsets),
                (4, &b.ids),
                (6, &grid.layout),
                (8, pool.slots()),
                (9, field),
                (10, &self.anchors),
                (11, &self.previous),
                (12, &age),
                (13, &self.motion),
            ],
        );
        field
    }

    /// Store the accepted contour and position of each active slot.
    /// Reserve generation zero for missing or airborne markers.
    pub fn checkpoint(&mut self, d: &Device, e: &mut CommandEncoder, pool: &ParticlePool, time: f32) {
        if let Some(old) = self.time {
            assert!(time > old);
        }
        let field = self.sample(d, e, pool, pool.state(), time);
        e.copy_buffer_to_buffer(field, 0, &self.previous, 0, field.size());
        e.clear_buffer(&self.anchors, 0, None);
        self.remember.dispatch(
            d,
            e,
            self.current.capacity,
            &[(1, pool.indirect()), (2, pool.state()), (8, pool.slots()), (10, &self.anchors)],
        );
        self.time = Some(time);
    }

    /// Last committed density, paired with motion from the checkpoint
    /// dispatch until the next sample overwrites the motion lattice.
    pub fn committed(&self) -> &Buffer {
        assert!(self.time.is_some());
        &self.previous
    }
}
