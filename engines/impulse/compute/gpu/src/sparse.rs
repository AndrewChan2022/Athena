//! Single-precision matrix operators, encoded into the caller's command stream.
use crate::compute::{Kernel, uniform, upload};
use wgpu::{Buffer, CommandEncoder, Device};

pub trait GpuOperator {
    fn dimension(&self) -> u32;
    fn apply(&self, device: &Device, encoder: &mut CommandEncoder, x: &Buffer, y: &Buffer);
}

pub struct GpuCsr {
    n: u32,
    rows: Buffer,
    columns: Buffer,
    values: Buffer,
    multiply: Kernel,
}

impl GpuCsr {
    pub fn new(device: &Device, offsets: &[u32], columns: &[u32], values: &[f32]) -> Self {
        assert!(offsets.len() >= 2 && offsets[0] == 0 && offsets.is_sorted());
        let n = u32::try_from(offsets.len() - 1).unwrap();
        assert_eq!(offsets[n as usize] as usize, columns.len());
        assert_eq!(values.len(), columns.len());
        assert!(columns.iter().all(|&c| c < n) && values.iter().all(|v| v.is_finite()));
        // Storage bindings require a nonempty range even for an all-zero matrix.
        let (cols, coeffs) = if values.is_empty() {
            (&[0u32][..], &[0.0f32][..])
        } else {
            (columns, values)
        };
        Self {
            n,
            rows: upload(device, offsets),
            columns: upload(device, cols),
            values: upload(device, coeffs),
            multiply: Kernel::new(device, include_str!("sparse.wgsl"), "spmv"),
        }
    }
}

impl GpuOperator for GpuCsr {
    fn dimension(&self) -> u32 {
        self.n
    }

    fn apply(&self, device: &Device, encoder: &mut CommandEncoder, x: &Buffer, y: &Buffer) {
        assert_eq!(x.size(), u64::from(self.n) * 4);
        assert_eq!(y.size(), x.size());
        self.multiply.dispatch(
            device,
            encoder,
            self.n,
            &[(0, x), (1, y), (2, &self.rows), (3, &self.columns), (4, &self.values)],
        );
    }
}

/// Seven-point negative Laplacian with zero boundary data on a unit cube.
pub struct GpuPoisson3 {
    size: u32,
    side: Buffer,
    stencil: Kernel,
}

impl GpuPoisson3 {
    pub fn new(device: &Device, n: u32) -> Self {
        let size = n.checked_pow(3).unwrap();
        assert!(size > 0);
        Self {
            size,
            side: uniform(device, &n),
            stencil: Kernel::new(device, include_str!("sparse.wgsl"), "poisson"),
        }
    }
}

impl GpuOperator for GpuPoisson3 {
    fn dimension(&self) -> u32 {
        self.size
    }

    fn apply(&self, device: &Device, encoder: &mut CommandEncoder, x: &Buffer, y: &Buffer) {
        assert_eq!(x.size(), u64::from(self.size) * 4);
        assert_eq!(y.size(), x.size());
        self.stencil.dispatch(device, encoder, self.size, &[(0, x), (1, y), (5, &self.side)]);
    }
}
