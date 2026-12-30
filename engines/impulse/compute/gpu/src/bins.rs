//! Dense bin offsets with a packed live prefix. No fixed neighbor count.
//! Only integer histogram and scatter cursors use atomics.
use crate::compute::{Kernel, Scan, uniform};
use crate::storage;
use wgpu::{Buffer, CommandEncoder, Device};

pub(crate) struct Bins {
    pub geometry: Buffer,
    pub offsets: Buffer,
    pub ids: Buffer,
    counts: Buffer,
    scan: Scan,
    count: Kernel,
    scatter: Kernel,
    capacity: u32,
}

impl Bins {
    pub fn new(d: &Device, capacity: u32, origin: [f32; 3], pitch: f32, dims: [u32; 3]) -> Self {
        assert!(origin.iter().all(|x| x.is_finite()) && pitch > 0.0 && pitch.is_finite());
        let mut n = 1u32;
        for size in dims {
            assert!(size > 0);
            n = n.checked_mul(size).expect("bin count overflow");
        }
        let limit = d.limits().max_compute_workgroups_per_dimension * 256;
        assert!(n < limit && capacity > 0 && capacity <= limit);
        let [x, y, z] = origin.map(f32::to_bits);
        let [a, b, c] = dims;
        let size = u64::from(n + 1) * 4;
        let src = concat!(include_str!("bins.wgsl"), "\n", include_str!("index.wgsl"));
        Self {
            geometry: uniform(d, &[x, y, z, pitch.to_bits(), a, b, c, 0]),
            offsets: storage(d, size),
            counts: storage(d, size),
            ids: storage(d, u64::from(capacity) * 4),
            scan: Scan::new(d, n + 1),
            count: Kernel::new(d, src, "histogram"),
            scatter: Kernel::new(d, src, "scatter_ids"),
            capacity,
        }
    }

    pub fn build(&self, d: &Device, e: &mut CommandEncoder, points: &Buffer, draw: &Buffer) {
        assert_eq!(points.size(), u64::from(self.capacity) * 32);
        e.clear_buffer(&self.counts, 0, None);
        let args = [
            (0, &self.geometry),
            (1, draw),
            (2, points),
            (5, &self.counts),
            (3, &self.offsets),
            (6, &self.ids),
        ];
        self.count.dispatch(d, e, self.capacity, &args[..4]);
        self.scan.encode(d, e, &self.counts, &self.offsets);
        e.clear_buffer(&self.counts, 0, None);
        self.scatter.dispatch(d, e, self.capacity, &args);
    }
}
