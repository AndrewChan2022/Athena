//! Rebuild Galerkin coefficients from the current MAC mask each step.
//! Geometry, scratch and bind groups persist between pressure solves.
use crate::{
    compute::{Kernel, uniform},
    sparse::GpuOperator,
    storage,
};
use wgpu::{BindGroup, Buffer, CommandEncoder, Device};

struct Level {
    n: u32,
    shape: Buffer,
    rows: Buffer,
    rhs: Buffer,
    x: Buffer,
}

struct Link {
    build: BindGroup,
    down: BindGroup,
    up: BindGroup,
}

pub(super) struct Hierarchy {
    levels: Vec<Level>,
    links: Vec<Link>,
    build: Kernel,
    down: Kernel,
    exact: Kernel,
    base: BindGroup,
    up: Kernel,
}

impl Hierarchy {
    pub fn new(d: &Device, cells: [u32; 3]) -> Self {
        let src = include_str!("hierarchy.wgsl");
        let build = Kernel::new(d, src, "aggregate");
        let down = Kernel::new(d, src, "restrict_residual");
        let up = Kernel::new(d, src, "prolong_smooth");
        let exact = Kernel::new(d, src, "exact");
        let mut size = cells.map(|n| n + 1);
        let mut levels = Vec::new();
        loop {
            let n = size.iter().product::<u32>();
            let bytes = u64::from(n) * 4;
            levels.push(Level {
                n,
                shape: uniform(d, &[size[0], size[1], size[2], 0]),
                rows: storage(d, bytes * 4),
                rhs: storage(d, bytes),
                x: storage(d, bytes),
            });
            if n == 1 {
                break;
            }
            size = size.map(|v| v.div_ceil(2));
        }
        let mut links = Vec::new();
        for pair in levels.windows(2) {
            let fine = &pair[0];
            let coarse = &pair[1];
            let shape = (0, &fine.shape);
            let rows = (1, &fine.rows);
            let rhs = (3, &fine.rhs);
            let correction = (5, &coarse.x);
            links.push(Link {
                build: build.bind(d, &[shape, rows, (2, &coarse.rows)]),
                down: down.bind(d, &[shape, rows, rhs, (4, &coarse.rhs), correction]),
                up: up.bind(d, &[shape, rows, rhs, (4, &fine.x), correction]),
            });
        }
        let last = levels.last().unwrap();
        let base = exact.bind(d, &[(1, &last.rows), (3, &last.rhs), (4, &last.x)]);
        Self {
            levels,
            links,
            build,
            down,
            exact,
            base,
            up,
        }
    }

    pub fn rows(&self) -> &Buffer {
        &self.levels[0].rows
    }

    pub fn rebuild(&self, e: &mut CommandEncoder) {
        let mut pass = e.begin_compute_pass(&Default::default());
        for (i, link) in self.links.iter().enumerate() {
            self.build.run(&mut pass, &link.build, self.levels[i + 1].n);
        }
    }
}

impl GpuOperator for Hierarchy {
    fn dimension(&self) -> u32 {
        self.levels[0].n
    }

    fn apply(&self, _: &Device, e: &mut CommandEncoder, b: &Buffer, x: &Buffer) {
        let root = &self.levels[0];
        e.copy_buffer_to_buffer(b, 0, &root.rhs, 0, root.rhs.size());
        {
            let mut pass = e.begin_compute_pass(&Default::default());
            for (i, link) in self.links.iter().enumerate() {
                self.down.run(&mut pass, &link.down, self.levels[i + 1].n);
            }
            self.exact.run(&mut pass, &self.base, 1);
            for (i, link) in self.links.iter().enumerate().rev() {
                self.up.run(&mut pass, &link.up, self.levels[i].n);
            }
        }
        e.copy_buffer_to_buffer(&root.x, 0, x, 0, root.x.size());
    }
}
