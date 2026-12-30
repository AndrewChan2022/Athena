//! GPU-resident CG/PCG with a fixed dispatch budget. The shader masks updates
//! after convergence or breakdown. Only an explicit report() reads data back.
use crate::compute::{BoundDot, Dot, Kernel, download, upload};
use crate::sparse::GpuOperator;
use crate::storage;
use wgpu::{Buffer, CommandEncoder, Device, Queue};

/// Storage layout shared with the WGSL control kernels.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct State {
    rr: f32,
    bb: f32,
    rho: f32,
    curvature: f32,
    previous: f32,
    coefficient: f32,
    iterations: u32,
    stop: u32,
    relative: f32,
    absolute: f32,
}

#[derive(Debug)]
pub struct Report {
    pub iterations: u32,
    pub converged: bool,
    pub breakdown: bool,
    pub residual: f32,
    pub threshold: f32,
}

pub struct System<'a> {
    pub operator: &'a dyn GpuOperator,
    /// Action of the inverse preconditioner. None gives unpreconditioned CG.
    pub inverse: Option<&'a dyn GpuOperator>,
    pub rhs: &'a Buffer,
    pub solution: &'a Buffer,
}

pub struct GpuPcg {
    n: u32,
    dot: Dot,
    state: Buffer,
    scalar: Buffer,
    residual: Buffer,
    direction: Buffer,
    work: Buffer,
    subtract: Kernel,
    recheck: Kernel,
    restart: Kernel,
    beta: Kernel,
    search: Kernel,
    alpha: Kernel,
    update: Kernel,
}

impl GpuPcg {
    pub fn new(d: &Device, n: u32) -> Self {
        let source = concat!(include_str!("pcg_state.wgsl"), "\n", include_str!("pcg.wgsl"));
        let bytes = u64::from(n) * 4;
        Self {
            n,
            dot: Dot::new(d, n),
            state: storage(d, size_of::<State>() as u64),
            scalar: storage(d, 4),
            residual: storage(d, bytes),
            direction: storage(d, bytes),
            work: storage(d, bytes),
            subtract: Kernel::new(d, source, "subtract"),
            recheck: Kernel::new(d, source, "recheck"),
            restart: Kernel::new(d, source, "restart"),
            beta: Kernel::new(d, source, "beta"),
            search: Kernel::new(d, source, "search"),
            alpha: Kernel::new(d, source, "alpha"),
            update: Kernel::new(d, source, "update_solution"),
        }
    }

    pub(crate) fn status(&self) -> &Buffer {
        &self.state
    }

    fn product(&self, e: &mut CommandEncoder, dot: &BoundDot<'_>, offset: u64) {
        dot.encode(e);
        e.copy_buffer_to_buffer(&self.scalar, 0, &self.state, offset, 4);
    }

    fn measure(&self, d: &Device, e: &mut CommandEncoder, s: &System<'_>, rr: &BoundDot<'_>) {
        s.operator.apply(d, e, s.solution, &self.work);
        self.subtract.dispatch(d, e, self.n, &[(1, &self.work), (2, &self.residual), (3, s.rhs)]);
        self.product(e, rr, std::mem::offset_of!(State, rr) as u64);
    }

    /// Solve from the supplied initial guess. Uses max(relative*||b||, absolute).
    /// Vectors must be distinct f32 storage buffers of length n.
    pub fn encode(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        s: System<'_>,
        iterations: u32,
        relative: f32,
        absolute: f32,
    ) {
        assert!(relative >= 0.0 && relative.is_finite() && absolute >= 0.0 && absolute.is_finite());
        assert_eq!(s.operator.dimension(), self.n);
        if let Some(m) = s.inverse {
            assert_eq!(m.dimension(), self.n);
        }
        let tolerances = upload(d, &[relative, absolute]);
        e.clear_buffer(&self.state, 0, None);
        e.copy_buffer_to_buffer(
            &tolerances,
            0,
            &self.state,
            std::mem::offset_of!(State, relative) as u64,
            8,
        );
        let z = if s.inverse.is_some() {
            &self.work
        } else {
            &self.residual
        };
        let bb = self.dot.bind(d, s.rhs, s.rhs, &self.scalar);
        let rr = self.dot.bind(d, &self.residual, &self.residual, &self.scalar);
        let rho = self.dot.bind(d, &self.residual, z, &self.scalar);
        let curvature = self.dot.bind(d, &self.direction, &self.work, &self.scalar);
        let beta = self.beta.bind(d, &[(0, &self.state)]);
        let search = self.search.bind(d, &[(0, &self.state), (1, z), (4, &self.direction)]);
        let alpha = self.alpha.bind(d, &[(0, &self.state)]);
        let update = self.update.bind(
            d,
            &[
                (0, &self.state),
                (1, &self.work),
                (2, &self.residual),
                (4, &self.direction),
                (5, s.solution),
            ],
        );
        self.product(e, &bb, std::mem::offset_of!(State, bb) as u64);
        self.measure(d, e, &s, &rr);
        for i in 0..iterations {
            // Only replace a residual after a recursive stop. Active searches
            // keep their conjugate directions and breakdowns remain terminal.
            if i > 0 && i % 32 == 0 {
                s.operator.apply(d, e, s.solution, &self.work);
                self.recheck.dispatch(
                    d,
                    e,
                    self.n,
                    &[(0, &self.state), (1, &self.work), (2, &self.residual), (3, s.rhs)],
                );
                self.product(e, &rr, std::mem::offset_of!(State, rr) as u64);
                self.restart.dispatch(d, e, 1, &[(0, &self.state)]);
            }
            if let Some(m) = s.inverse {
                m.apply(d, e, &self.residual, &self.work);
            }
            self.product(e, &rho, std::mem::offset_of!(State, rho) as u64);
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                self.beta.run(&mut pass, &beta, 1);
                self.search.run(&mut pass, &search, self.n);
            }
            s.operator.apply(d, e, &self.direction, &self.work);
            self.product(e, &curvature, std::mem::offset_of!(State, curvature) as u64);
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                self.alpha.run(&mut pass, &alpha, 1);
                self.update.run(&mut pass, &update, self.n);
            }
            self.product(e, &rr, std::mem::offset_of!(State, rr) as u64);
        }
        self.measure(d, e, &s, &rr);
    }

    /// Report the measured true residual, even if the recurrence stopped earlier.
    pub fn report(&self, d: &Device, q: &Queue) -> Report {
        let state = download::<State>(d, q, &self.state, 1)[0];
        let residual = state.rr.sqrt();
        let norm = state.bb.sqrt();
        let threshold = (norm * state.relative).max(state.absolute);
        let breakdown =
            state.stop == 2 || !norm.is_finite() || !residual.is_finite() || !threshold.is_finite();
        Report {
            iterations: state.iterations,
            converged: !breakdown && residual <= threshold,
            breakdown,
            residual,
            threshold,
        }
    }
}
