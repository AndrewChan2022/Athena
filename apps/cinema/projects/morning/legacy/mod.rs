//! Offline lens sampling and linear shutter accumulation on the Prism device.
use crate::scene::{Node, Scene};
use crate::camera::Camera;
use anyhow::Result;
use bytemuck::Zeroable;
use glam::Vec4;
use athena_prism::capture::Headless;
use impulse_fields::{Fields, SPRAY};
use wgpu::*;

pub struct Cinema {
    pipeline: ComputePipeline,
    frame: Buffer,
    nodes: Buffer,
    accumulation: Buffer,
    droplets: Buffer,
    pub image: Texture,
    pub gpu: Headless,
    pub size: [u32; 2],
}

fn buffer(device: &Device, size: u64, usage: BufferUsages) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}

impl Cinema {
    pub fn open(size: [u32; 2]) -> Result<Self> {
        let gpu = pollster::block_on(Headless::open())?;
        eprintln!("Prism device: {}", gpu.info.name);
        let device = &gpu.device;
        let source = concat!(include_str!("trace.wgsl"), "\n", include_str!("light.wgsl"));
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Impulse Cinema"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });
        let frame = buffer(device, 96, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let nodes = buffer(device, 8192 * 96, BufferUsages::STORAGE | BufferUsages::COPY_DST);
        let accumulation = buffer(device, size[0] as u64 * size[1] as u64 * 16, BufferUsages::STORAGE);
        let droplets =
            buffer(device, SPRAY as u64 * 32, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let image = device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: size[0],
                height: size[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        Ok(Self {
            pipeline,
            frame,
            nodes,
            accumulation,
            droplets,
            image,
            gpu,
            size,
        })
    }

    pub fn spray(&self, fields: &Fields) -> Vec<Vec4> {
        let device = &self.gpu.device;
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&fields.particles, 0, &self.droplets, 0, self.droplets.size());
        self.gpu.queue.submit([encoder.finish()]);
        let slice = self.droplets.slice(..);
        slice.map_async(MapMode::Read, |res| {
            res.expect("spray readback");
        });
        device.poll(Maintain::Wait);
        let mut out = Vec::new();
        {
            let mapped = slice.get_mapped_range();
            for p in bytemuck::cast_slice::<u8, [Vec4; 2]>(&mapped) {
                if p[0].w > 0.0 {
                    out.push(p[0]);
                }
            }
        }
        self.droplets.unmap();
        out
    }

    pub fn expose(&self, scene: &mut Scene, camera: Camera, fields: &Fields, sample: [u32; 3]) {
        let device = &self.gpu.device;
        let queue = &self.gpu.queue;
        let mut nodes = scene.build();
        let count = nodes.len();
        assert!(count <= 8192);
        if nodes.is_empty() {
            nodes.push(Node::zeroed());
        }
        let [sub, steps, rays] = sample;
        let data = [
            camera.eye.extend(camera.lens),
            camera.target.extend(camera.aperture),
            Vec4::new(camera.id as f32, camera.time, count as f32, rays as f32),
            Vec4::new(sub as f32, steps as f32, self.size[0] as f32, self.size[1] as f32),
            camera.light.extend(camera.power),
            camera.floor,
        ];
        queue.write_buffer(&self.nodes, 0, bytemuck::cast_slice(&nodes));
        queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&data));
        let target = self.image.create_view(&TextureViewDescriptor::default());
        let bindings = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.frame.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.nodes.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: fields.current().as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: self.accumulation.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&target),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1);
        }
        queue.submit([encoder.finish()]);
    }
}
