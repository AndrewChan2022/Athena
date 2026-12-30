//! Backward Euler on fixed linear Tet4/Hex8 models. Assemble once on the host.
//! Loads, predictor, PCG, commit and surface publication share one GPU queue.
use super::{
    compute::{Kernel, download, upload},
    pcg::{GpuPcg, Report, System},
    sparse::GpuCsr,
    storage,
};
use athena_impulse::fem::{Boundary, Error, Model};
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, Queue};

pub struct GpuFem {
    nodes: u32,
    matrix: GpuCsr,
    inverse: GpuCsr,
    solve: GpuPcg,
    inertia: Buffer,
    displacement: Buffer,
    velocity: Buffer,
    rhs: Buffer,
    trial: Buffer,
    predict: Kernel,
    commit: Kernel,
    failures: Buffer,
}

impl GpuFem {
    /// Only homogeneous displacement constraints are supported.
    pub fn new(device: &Device, model: &Model, fixed: &[Boundary], dt: f32) -> Result<Self, Error> {
        let limits = device.limits();
        let limit = u64::from(limits.max_storage_buffer_binding_size).min(limits.max_buffer_size);
        let nodes = u32::try_from(model.nodes().len()).map_err(|_| {
            Error::InvalidData
        })?;
        let n = nodes.checked_mul(3).ok_or(Error::InvalidData)?;
        if n.div_ceil(256) > limits.max_compute_workgroups_per_dimension || u64::from(nodes) * 16 > limit
        {
            return Err(Error::InvalidData);
        }
        let csr = model.implicit_matrix(f64::from(dt), fixed)?;
        let (offsets, columns, values) = csr.arrays();
        if values.len() as u64 * 4 > limit {
            return Err(Error::InvalidData);
        }
        let mut diagonal = vec![0f32; n as usize];
        let mut entries = Vec::with_capacity(values.len());
        let mut cols = Vec::with_capacity(values.len());
        for (i, range) in offsets.windows(2).enumerate() {
            for j in range[0]..range[1] {
                let value = values[j] as f32;
                if !value.is_finite() {
                    return Err(Error::InvalidData);
                }
                if columns[j] == i {
                    diagonal[i] = value.recip();
                }
                entries.push(value);
                cols.push(columns[j] as u32);
            }
            if !diagonal[i].is_finite() || diagonal[i] <= 0. {
                return Err(Error::InvalidData);
            }
        }
        let mut inertia = Vec::new();
        for &mass in model.masses() {
            let scale = (mass / f64::from(dt).powi(2)) as f32;
            if !scale.is_finite() || scale <= 0. {
                return Err(Error::InvalidData);
            }
            inertia.push([scale, scale, scale, dt]);
        }
        for bc in fixed {
            inertia[bc.node][bc.axis] = 0.;
        }
        let rows: Vec<_> = offsets.iter().map(|&i| {
            i as u32
        }).collect();
        let indices: Vec<_> = (0..=n).collect();
        let source = concat!(include_str!("pcg_state.wgsl"), "\n", include_str!("fem.wgsl"));
        Ok(Self {
            nodes,
            matrix: GpuCsr::new(device, &rows, &cols, &entries),
            inverse: GpuCsr::new(device, &indices, &indices[..n as usize], &diagonal),
            solve: GpuPcg::new(device, n),
            inertia: upload(device, &inertia),
            displacement: storage(device, u64::from(nodes) * 16),
            velocity: storage(device, u64::from(nodes) * 16),
            rhs: storage(device, u64::from(n) * 4),
            trial: storage(device, u64::from(n) * 4),
            predict: Kernel::new(device, source, "predict"),
            commit: Kernel::new(device, source, "commit"),
            failures: storage(device, 4),
        })
    }

    /// Encode one step. One float4 per nodal force in newtons, w ignored.
    /// A failed solve leaves both state buffers at the previous accepted step.
    pub fn step(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        loads: &Buffer,
        iterations: u32,
    ) -> Result<(), Error> {
        if loads.size() != u64::from(self.nodes) * 16
            || !loads.usage().contains(BufferUsages::STORAGE)
            || iterations == 0
        {
            return Err(Error::InvalidData);
        }
        self.predict.dispatch(
            device,
            encoder,
            self.nodes,
            &[
                (0, &self.inertia),
                (1, loads),
                (2, &self.displacement),
                (3, &self.velocity),
                (4, &self.rhs),
                (5, &self.trial),
            ],
        );
        self.solve.encode(
            device,
            encoder,
            System {
                operator: &self.matrix,
                inverse: Some(&self.inverse),
                rhs: &self.rhs,
                solution: &self.trial,
            },
            iterations,
            1e-5,
            1e-7,
        );
        self.commit.dispatch(
            device,
            encoder,
            self.nodes,
            &[
                (0, &self.inertia),
                (2, &self.displacement),
                (3, &self.velocity),
                (5, &self.trial),
                (6, self.solve.status()),
                (7, &self.failures),
            ],
        );
        Ok(())
    }

    /// Float4 per node in metres, suitable for SurfaceStream::encode_deformation.
    pub fn displacement(&self) -> &Buffer {
        &self.displacement
    }

    /// Optional synchronisation for diagnostics. Returns final PCG status and
    /// the cumulative number of rejected steps.
    pub fn report(&self, device: &Device, queue: &Queue) -> (Report, u32) {
        let status = self.solve.report(device, queue);
        let rejected = download::<u32>(device, queue, &self.failures, 1)[0];
        (status, rejected)
    }
}
