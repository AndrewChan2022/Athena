//! Stable least-significant-bit radix sort over (u32 key, u32 payload).
use crate::compute::{Kernel, Scan, uniform};
use crate::storage;
use wgpu::{Buffer, CommandEncoder, Device};

pub struct RadixSort {
    count: u32,
    temp: Buffer,
    flags: Buffer,
    offsets: Buffer,
    scan: Scan,
    masks: Vec<Buffer>,
    mark: Kernel,
    scatter_bit: Kernel,
    morton: Kernel,
}

impl RadixSort {
    pub fn new(device: &Device, count: u32) -> Self {
        assert!(count > 0);
        let source = concat!(include_str!("morton.wgsl"), "\n", include_str!("sort.wgsl"));
        let mut masks = Vec::new();
        for bit in 0..32 {
            masks.push(uniform(device, &(1u32 << bit)));
        }
        Self {
            count,
            temp: storage(device, u64::from(count) * 8),
            flags: storage(device, u64::from(count) * 4),
            offsets: storage(device, u64::from(count) * 4),
            scan: Scan::new(device, count),
            masks,
            mark: Kernel::new(device, source, "mark"),
            scatter_bit: Kernel::new(device, source, "scatter_bit"),
            morton: Kernel::new(device, source, "morton"),
        }
    }

    /// Sort in place. Keys with equal values retain their original payload order.
    pub fn encode(&self, device: &Device, encoder: &mut CommandEncoder, pairs: &Buffer) {
        assert_eq!(pairs.size(), u64::from(self.count) * 8);
        let mut src = pairs;
        let mut dst = &self.temp;
        for mask in &self.masks {
            self.mark.dispatch(device, encoder, self.count, &[(0, src), (1, &self.flags), (2, mask)]);
            self.scan.encode(device, encoder, &self.flags, &self.offsets);
            self.scatter_bit.dispatch(
                device,
                encoder,
                self.count,
                &[(0, src), (1, &self.flags), (3, &self.offsets), (4, dst)],
            );
            std::mem::swap(&mut src, &mut dst);
        }
    }

    /// Build a sorted index for a ParticlePool. Coordinates clamp to 10 bits
    /// per axis. Inactive slots sort after every active particle.
    pub fn spatial_index(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        pool: &crate::particles::ParticlePool,
        origin: [f32; 3],
        cell: f32,
        pairs: &Buffer,
    ) {
        assert_eq!(pool.state().size(), u64::from(self.count) * 32);
        assert_eq!(pairs.size(), u64::from(self.count) * 8);
        assert!(origin.iter().all(|x| x.is_finite()) && cell > 0.0 && cell.is_finite());
        let grid = uniform(device, &[origin[0], origin[1], origin[2], cell]);
        self.morton.dispatch(
            device,
            encoder,
            self.count,
            &[(4, pairs), (5, pool.state()), (6, pool.indirect()), (7, &grid)],
        );
        self.encode(device, encoder, pairs);
    }
}
