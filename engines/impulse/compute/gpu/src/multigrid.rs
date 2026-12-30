//! Geometric V-cycle for GpuPoisson3. No CPU transfers between levels.
use crate::compute::{Kernel, uniform};
use crate::sparse::GpuOperator;
use crate::storage;
use wgpu::{Buffer, CommandEncoder, Device};

struct Level {
    size: u32,
    side: Buffer,
    tmp: Buffer,
    rhs: Buffer,
    correction: Buffer,
}

pub struct GpuMultigrid {
    levels: Vec<Level>,
    smooth: Kernel,
    residual: Kernel,
    restrict: Kernel,
    extend: Kernel,
    exact: Kernel,
}

impl GpuMultigrid {
    pub fn new(device: &Device, mut n: u32) -> Self {
        assert!(n > 0 && n.checked_pow(3).is_some() && (n + 1).is_power_of_two());
        let mut levels = Vec::new();
        while n > 0 {
            let size = n.pow(3);
            let bytes = u64::from(size) * 4;
            levels.push(Level {
                size,
                side: uniform(device, &n),
                tmp: storage(device, bytes),
                rhs: storage(device, bytes),
                correction: storage(device, bytes),
            });
            n /= 2;
        }
        let source = concat!(include_str!("sparse.wgsl"), "\n", include_str!("multigrid.wgsl"));
        Self {
            levels,
            smooth: Kernel::new(device, source, "jacobi_step"),
            residual: Kernel::new(device, source, "residual"),
            restrict: Kernel::new(device, source, "full_weighting"),
            extend: Kernel::new(device, source, "prolong"),
            exact: Kernel::new(device, source, "coarsest"),
        }
    }

    fn smooth_pair(&self, d: &Device, e: &mut CommandEncoder, l: &Level, b: &Buffer, x: &Buffer) {
        self.smooth.dispatch(d, e, l.size, &[(0, x), (1, &l.tmp), (5, &l.side), (6, b)]);
        self.smooth.dispatch(d, e, l.size, &[(0, &l.tmp), (1, x), (5, &l.side), (6, b)]);
    }

    fn visit(&self, d: &Device, e: &mut CommandEncoder, i: usize, b: &Buffer, x: &Buffer) {
        let l = &self.levels[i];
        let Some(next) = self.levels.get(i + 1) else {
            self.exact.dispatch(d, e, 1, &[(1, x), (6, b)]);
            return;
        };
        e.clear_buffer(x, 0, None);
        self.smooth_pair(d, e, l, b, x);
        self.residual.dispatch(d, e, l.size, &[(0, x), (1, &l.tmp), (5, &l.side), (6, b)]);
        self.restrict.dispatch(d, e, next.size, &[(0, &l.tmp), (1, &next.rhs), (5, &l.side)]);
        self.visit(d, e, i + 1, &next.rhs, &next.correction);
        self.extend.dispatch(d, e, l.size, &[(0, &next.correction), (1, x), (5, &l.side)]);
        self.smooth_pair(d, e, l, b, x);
    }
}

impl GpuOperator for GpuMultigrid {
    fn dimension(&self) -> u32 {
        self.levels[0].size
    }

    fn apply(&self, d: &Device, e: &mut CommandEncoder, b: &Buffer, x: &Buffer) {
        assert_eq!(b.size(), u64::from(self.dimension()) * 4);
        assert_eq!(x.size(), b.size());
        self.visit(d, e, 0, b, x);
    }
}
