//! Vulkan instance records for solver-controlled transforms. BLAS addresses
//! and custom indices are authored here, never supplied by simulation buffers.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use wgpu::{util::DeviceExt, *};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Record {
    transform: [f32; 12],
    index_mask: u32,
    flags: u32,
    address: u64,
}

const _: () = assert!(size_of::<Record>() == 64);

impl Record {
    pub fn new(transform: [f32; 12], index: u32, blas: &Blas) -> Result<Self> {
        let Some(address) = blas.handle() else {
            anyhow::bail!("missing BLAS address");
        };
        ensure!(address != 0 && index < 1 << 24, "invalid Vulkan instance");
        Ok(Self {
            transform,
            index_mask: index | 0xff00_0000,
            flags: 0,
            address,
        })
    }
}

pub(super) struct Packer(ComputePipeline);

impl Packer {
    pub fn new(device: &Device) -> Result<Self> {
        // SAFETY: Test backend identity only. No HAL handle escapes the callback.
        let vulkan =
            unsafe { device.as_hal::<wgpu::hal::api::Vulkan, _, _>(|backend| {
                backend.is_some()
            }) };
        ensure!(vulkan && cfg!(target_endian = "little"), "GPU particle instances require Vulkan");
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("RT particle transforms"),
            source: ShaderSource::Wgsl(include_str!("instances.wgsl").into()),
        });
        Ok(Self(device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("RT particle transforms"),
            layout: None,
            module: &shader,
            entry_point: Some("pack"),
            compilation_options: Default::default(),
            cache: None,
        })))
    }

    pub fn pack(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        rows: &[Record],
        instances: &Buffer,
        attributes: &Buffer,
    ) -> Result<Buffer> {
        let groups = (rows.len() as u32).div_ceil(128);
        ensure!(
            groups <= device.limits().max_compute_workgroups_per_dimension,
            "instance dispatch limit"
        );
        let records = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Vulkan instance records"),
            contents: bytemuck::cast_slice(rows),
            usage: BufferUsages::STORAGE | BufferUsages::TLAS_INPUT,
        });
        let mut entries = Vec::new();
        for (i, buffer) in [&records, instances, attributes].iter().enumerate() {
            entries.push(BindGroupEntry {
                binding: i as u32,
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
        drop(pass);
        Ok(records)
    }
}
