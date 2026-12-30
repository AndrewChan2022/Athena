//! GPU particle packing for Prism's opaque passes. The pool and renderer must share a device.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use athena_prism::{
    Material, Scene, View,
    gpu::{INSTANCE_STRIDE, InstanceStream},
    scene::{Bounds, MeshId},
};
use impulse_fields::particles::ParticlePool;
use wgpu::{self, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    target: [f32; 3],
    vertices: u32,
    color: [f32; 4],
    surface: [f32; 4],
}

pub struct ResidentParticles {
    capacity: u32,
    pipeline: wgpu::ComputePipeline,
    instances: wgpu::Buffer,
    indirect: wgpu::Buffer,
}

impl ResidentParticles {
    pub fn new(device: &wgpu::Device, pool: &ParticlePool) -> Result<Self> {
        let capacity =
            (pool.state().size() / size_of::<impulse_fields::particles::Particle>() as u64) as u32;
        let size = u64::from(capacity) * INSTANCE_STRIDE;
        ensure!(
            size <= u64::from(device.limits().max_storage_buffer_binding_size)
                && size <= device.limits().max_buffer_size
                && capacity.div_ceil(128) <= device.limits().max_compute_workgroups_per_dimension,
            "instance stream exceeds device limits"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Impulse to Prism"),
            source: wgpu::ShaderSource::Wgsl(include_str!("resident.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Pack particle instances"),
            layout: None,
            module: &module,
            entry_point: Some("pack"),
            compilation_options: Default::default(),
            cache: None,
        });
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Impulse resident geometry"),
                size,
                usage: wgpu::BufferUsages::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        Ok(Self {
            capacity,
            pipeline,
            instances: buffer(size, wgpu::BufferUsages::VERTEX),
            indirect: buffer(16, wgpu::BufferUsages::INDIRECT),
        })
    }

    /// Encode after the simulation dispatch. Submit before calling render_instances.
    pub fn encode<'a>(
        &'a self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pool: &ParticlePool,
        scene: &Scene,
        view: &View,
        prototype: Prototype,
    ) -> Result<InstanceStream<'a>> {
        let Prototype {
            mesh,
            material,
            bounds,
        } = prototype;
        ensure!(material.opacity == 1.0, "resident particles must be opaque");
        ensure!(pool.state().size() == u64::from(self.capacity) * 32, "pool size changed");
        ensure!(mesh.index() < scene.meshes().len(), "unknown particle mesh");
        let [r, g, b] = material.color.map(|c| f32::from(c) / 255.0);
        let params = Params {
            target: view.camera.target.as_vec3().to_array(),
            vertices: scene.meshes()[mesh.index()].vertices().len().try_into()?,
            color: [r, g, b, 1.0],
            surface: [
                material.roughness.clamp(0.05, 1.0),
                material.metallic.clamp(0.0, 1.0),
                0.0,
                f32::from(material.unlit),
            ],
        };
        let constants = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Particle material and camera"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let inputs = [pool.state(), pool.indirect(), &self.instances, &self.indirect, &constants];
        let entries = std::array::from_fn::<_, 5, _>(|i| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: inputs[i].as_entire_binding(),
        });
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(self.capacity.div_ceil(128), 1, 1);
        Ok(InstanceStream {
            mesh,
            instances: &self.instances,
            indirect: &self.indirect,
            bounds,
        })
    }
}

#[derive(Clone, Copy)]
pub struct Prototype {
    pub mesh: MeshId,
    pub material: Material,
    pub bounds: Bounds,
}
