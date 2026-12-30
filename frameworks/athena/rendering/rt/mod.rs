//! Convert Impulse buffers into immutable Prism RT samples on the same device.
#[path = "../../volume/mod.rs"]
pub mod volume;
pub use volume::{Flame, Plume};
mod fem;
mod surface;
pub use fem::LiveFem;
#[cfg(test)]
mod tests;
pub use surface::{Crown, SurfaceStream};

use anyhow::{Result, ensure};
use glam::DVec3;
use athena_prism::{
    NodeId,
    raytracing::path::{ResidentMesh, ResidentVolume},
};
use impulse_fields::{CELLS, compute::upload};
use wgpu::{util::DeviceExt, *};

fn storage(device: &Device, bytes: u64, extra: BufferUsages) -> Result<Buffer> {
    ensure!(
        bytes > 0
            && bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
            && bytes <= device.limits().max_buffer_size,
        "RT field exceeds the storage limit"
    );
    Ok(device.create_buffer(&BufferDescriptor {
        label: Some("Impulse RT field"),
        size: bytes,
        usage: BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    }))
}

fn corners(device: &Device, count: u32) -> Result<Buffer> {
    storage(device, 32 * u64::from(count), BufferUsages::BLAS_INPUT | BufferUsages::COPY_SRC)
}

fn validate(buffer: &Buffer, len: u64) -> Result<()> {
    ensure!(
        buffer.usage().contains(BufferUsages::STORAGE) && buffer.size() >= len,
        "missing or undersized simulation storage"
    );
    Ok(())
}

struct Kernel(ComputePipeline);

impl Kernel {
    fn new(device: &Device, entry: &str) -> Self {
        Self::from_source(device, entry, include_str!("convert.wgsl"))
    }

    fn from_source(device: &Device, entry: &str, source: &str) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Impulse RT conversion"),
            source: ShaderSource::Wgsl(source.into()),
        });
        Self(device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        }))
    }

    fn run(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        count: u32,
        bindings: &[(u32, &Buffer)],
    ) -> Result<()> {
        let groups = count.div_ceil(128);
        ensure!(
            groups > 0 && groups <= device.limits().max_compute_workgroups_per_dimension,
            "invalid field dispatch size"
        );
        let mut entries = Vec::new();
        for &(binding, buffer) in bindings {
            ensure!(
                buffer.size() <= u64::from(device.limits().max_storage_buffer_binding_size),
                "simulation storage exceeds binding limit"
            );
            entries.push(BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
        }
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.0.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(&self.0);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
        Ok(())
    }
}

/// Pack fixed slots from (xyz, radius, velocity, lifetime) records.
/// Bind a unit sphere as the scene mesh and reserve a unique range of compositing IDs.
pub struct Spray {
    pack: Kernel,
    pool: Kernel,
    ids: Buffer,
    capacity: u32,
}

impl Spray {
    pub fn new(device: &Device, capacity: u32, first_id: u32) -> Result<Self> {
        ensure!(
            capacity > 0 && first_id > 0 && first_id.checked_add(capacity - 1).is_some(),
            "invalid spray ID range"
        );
        ensure!(
            u64::from(capacity) * 32 <= u64::from(device.limits().max_storage_buffer_binding_size),
            "spray exceeds the RT instance limit"
        );
        let ids = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Spray ID range"),
            contents: bytemuck::cast_slice(&[first_id, 0, 0, 0]),
            usage: BufferUsages::UNIFORM,
        });
        Ok(Self {
            pack: Kernel::new(device, "spray"),
            pool: Kernel::new(device, "pool_spray"),
            ids,
            capacity,
        })
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        source: &Buffer,
        node: NodeId,
        epoch: u64,
    ) -> Result<ResidentMesh> {
        validate(source, u64::from(self.capacity) * 32)?;
        let vertices = storage(device, u64::from(self.capacity) * 32, BufferUsages::COPY_SRC)?;
        self.pack.run(device, encoder, self.capacity, &[(0, source), (4, &vertices), (6, &self.ids)])?;
        Ok(ResidentMesh {
            node,
            epoch,
            vertices,
            instanced: true,
        })
    }

    /// The pool owns a stable slot permutation. Each slot's first birth uses
    /// first_id + slot, and subsequent births advance by the pool capacity.
    /// Reserve this ID range for the shot and reset before 32-bit exhaustion.
    pub fn encode_pool(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        pool: &impulse_fields::particles::ParticlePool,
        node: NodeId,
        epoch: u64,
    ) -> Result<ResidentMesh> {
        ensure!(pool.state().size() == u64::from(self.capacity) * 32, "pool capacity mismatch");
        let vertices = storage(device, u64::from(self.capacity) * 32, BufferUsages::COPY_SRC)?;
        self.pool.run(
            device,
            encoder,
            self.capacity,
            &[
                (0, pool.state()),
                (4, &vertices),
                (6, &self.ids),
                (7, pool.slots()),
                (8, pool.indirect()),
            ],
        )?;
        Ok(ResidentMesh {
            node,
            epoch,
            vertices,
            instanced: true,
        })
    }
}
