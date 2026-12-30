//! Free-surface and closed-box projection using the existing GPU PCG recurrence.
use super::{Grid, hierarchy::Hierarchy};
use crate::{
    compute::Kernel,
    pcg::{GpuPcg, System},
    sparse::GpuOperator,
    storage,
};
use std::sync::OnceLock;
use wgpu::{Buffer, CommandEncoder, Device};

struct Stencil<'a> {
    grid: &'a Grid,
    parameters: &'a Buffer,
    kernel: &'a Kernel,
}

impl GpuOperator for Stencil<'_> {
    fn dimension(&self) -> u32 {
        self.grid.count
    }

    fn apply(&self, d: &Device, e: &mut CommandEncoder, x: &Buffer, y: &Buffer) {
        self.kernel.dispatch(
            d,
            e,
            self.dimension(),
            &[(5, self.parameters), (8, &self.grid.previous), (9, &self.grid.status), (10, x), (11, y)],
        );
    }
}

pub(super) struct Projection {
    pub pcg: GpuPcg,
    rhs: Buffer,
    pub(super) potential: Buffer,
    hierarchy: OnceLock<Hierarchy>,
    build_rows: Kernel,
    assemble: Kernel,
    multiply: Kernel,
    jacobi: Kernel,
    project: Kernel,
    divergence: Kernel,
    normals: Kernel,
    marker_normals: OnceLock<Kernel>,
    marker_tension: OnceLock<Kernel>,
    tension: Kernel,
    extend: Kernel,
    extended: OnceLock<Buffer>,
}

impl Projection {
    pub fn new(d: &Device, n: u32) -> Self {
        let src = concat!(
            include_str!("../bins.wgsl"),
            "\n",
            include_str!("common.wgsl"),
            "\n",
            include_str!("../pcg_state.wgsl"),
            "\n",
            include_str!("pressure.wgsl")
        );
        Self {
            pcg: GpuPcg::new(d, n),
            rhs: storage(d, u64::from(n) * 4),
            potential: storage(d, u64::from(n) * 4),
            hierarchy: OnceLock::new(),
            build_rows: Kernel::new(d, src, "build_rows"),
            assemble: Kernel::new(d, src, "rhs"),
            multiply: Kernel::new(d, src, "multiply"),
            jacobi: Kernel::new(d, src, "jacobi"),
            project: Kernel::new(d, src, "project"),
            normals: Kernel::new(d, src, "interface_normals"),
            marker_normals: OnceLock::new(),
            marker_tension: OnceLock::new(),
            tension: Kernel::new(d, src, "capillary"),
            extend: Kernel::new(d, src, "extend_velocity"),
            extended: OnceLock::new(),
            divergence: Kernel::new(d, src, "divergence"),
        }
    }

    pub fn capillary(&self, d: &Device, e: &mut CommandEncoder, g: &Grid, p: &Buffer) {
        // The face extension pass runs after projection and can reuse this storage.
        let out = self.extended.get_or_init(|| {
            storage(d, g.nodes.size())
        });
        let tension = if g.capillary_marker_volume.is_some() {
            let src = concat!(
                include_str!("../bins.wgsl"),
                "\n",
                include_str!("common.wgsl"),
                "\n",
                include_str!("capillary.wgsl")
            );
            let normals = self.marker_normals.get_or_init(|| {
                Kernel::new(d, src, "marker_normals")
            });
            normals.dispatch(d, e, g.count, &[(5, p), (7, &g.nodes), (8, &g.previous), (14, out)]);
            self.marker_tension.get_or_init(|| {
                Kernel::new(d, src, "marker_tension")
            })
        } else {
            self.normals.dispatch(d, e, g.count, &[(5, p), (8, &g.previous), (14, out)]);
            &self.tension
        };
        tension.dispatch(
            d,
            e,
            g.count,
            &[(0, &g.bins.geometry), (5, p), (7, &g.nodes), (8, &g.previous), (14, out)],
        );
    }

    pub fn extend(&self, d: &Device, e: &mut CommandEncoder, g: &Grid, p: &Buffer) {
        let out = self.extended.get_or_init(|| {
            storage(d, g.nodes.size())
        });
        self.extend.dispatch(d, e, g.count, &[(5, p), (7, &g.nodes), (8, &g.previous), (14, out)]);
        e.copy_buffer_to_buffer(out, 0, &g.nodes, 0, g.nodes.size());
    }

    pub fn solve(&self, d: &Device, e: &mut CommandEncoder, g: &Grid, p: &Buffer) {
        let args = [
            (0, &g.bins.geometry),
            (5, p),
            (7, &g.nodes),
            (8, &g.previous),
            (9, &g.status),
            (11, &self.rhs),
        ];
        self.assemble.dispatch(d, e, g.count, &args);
        let matrix = Stencil {
            grid: g,
            parameters: p,
            kernel: &self.multiply,
        };
        let inverse = Stencil {
            grid: g,
            parameters: p,
            kernel: &self.jacobi,
        };
        let preconditioner: &dyn GpuOperator = if g.pressure.multigrid {
            let hierarchy = self.hierarchy.get_or_init(|| {
                Hierarchy::new(d, g.params.cells)
            });
            self.build_rows.dispatch(
                d,
                e,
                g.count,
                &[args[1], args[3], args[4], (13, hierarchy.rows())],
            );
            hierarchy.rebuild(e);
            hierarchy
        } else {
            &inverse
        };
        e.clear_buffer(&self.potential, 0, None);
        self.pcg.encode(
            d,
            e,
            System {
                operator: &matrix,
                inverse: Some(preconditioner),
                rhs: &self.rhs,
                solution: &self.potential,
            },
            g.pressure.iterations,
            g.pressure.relative,
            g.pressure.absolute,
        );
        self.project.dispatch(
            d,
            e,
            g.count,
            &[args[1], args[2], args[3], args[4], (10, &self.potential), (12, self.pcg.status())],
        );
        self.divergence.dispatch(d, e, g.count, &args[..5]);
    }
}
