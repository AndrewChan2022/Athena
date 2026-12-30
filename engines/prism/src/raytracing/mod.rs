//! Native Vulkan ray queries, independent of Prism's raster frame graph.
mod acceleration;
mod instances;
pub mod path;
use crate::{Scene, View};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use wgpu::{util::DeviceExt, *};

pub const REQUIRED: Features =
    Features::EXPERIMENTAL_RAY_QUERY.union(Features::EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE);

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub triangles: usize,
    pub instances: usize,
    pub blas_builds: usize,
    pub tlas_builds: usize,
    /// Static shading vertices transferred from CPU memory in this render.
    pub uploaded_vertices: usize,
}

#[derive(Clone, Copy, Default, Debug)]
#[repr(u32)]
pub enum Pass {
    #[default]
    Beauty,
    Normals,
    Occlusion,
    Shadow,
    Reflection,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub pass: Pass,
    pub samples: u32,
    /// AO reach in units of camera radius.
    pub reach: f32,
    /// Radius of the directional source in radians.
    pub sun_radius: f32,
    pub reflections: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            pass: Pass::Beauty,
            samples: 16,
            reach: 0.22,
            sun_radius: 0.055,
            reflections: true,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    inverse: [[f32; 4]; 4],
    key: [f32; 3],
    radius: f32,
    background: [f32; 3],
    exposure: f32,
    reach: f32,
    sun: f32,
    samples: u32,
    mode: u32,
    flags: [u32; 4],
}

pub struct Renderer {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    cache: acceleration::Cache,
}

pub struct Output {
    pub image: Texture,
    pub stats: Stats,
}

impl Renderer {
    pub fn new(device: &Device, queue: &Queue) -> Result<Self> {
        ensure!(
            device.features().contains(REQUIRED),
            "device lacks RT features, use Headless::open_rt()"
        );
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Prism RT"),
            source: ShaderSource::Wgsl(
                concat!(include_str!("preview.wgsl"), "\n", include_str!("trace.wgsl"), "\n", include_str!("lighting.wgsl")).into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Prism RT"),
            layout: None,
            module: &module,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            cache: Default::default(),
        })
    }

    /// Submit one frame. The caller can sample the result directly or read it back.
    pub fn render(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
    ) -> Result<Output> {
        let device = &self.device;
        let max = device.limits().max_texture_dimension_2d;
        let [width, height] = size;
        ensure!((1..=max).contains(&width) && (1..=max).contains(&height), "invalid RT extent");
        ensure!((1..=256).contains(&settings.samples), "RT samples must be 1..=256");
        ensure!(
            settings.reach.is_finite()
                && settings.reach > 0.0
                && (0.0..=1.0).contains(&settings.sun_radius),
            "invalid RT sampling radius"
        );
        let camera = view.camera;
        let inverse = camera.matrix(width as f64 / height as f64).inverse().as_mat4();
        let key = glam::Vec3::from(view.key).normalize_or_zero();
        ensure!(
            key.is_normalized() && inverse.is_finite() && camera.radius > 0.0 && camera.zoom > 0.0,
            "invalid RT light or camera"
        );
        let frame = Frame {
            inverse: inverse.to_cols_array_2d(),
            radius: camera.radius as f32,
            key: key.to_array(),
            background: view.background.map(|x| {
                f32::from(x) / 255.0
            }),
            exposure: view.exposure,
            reach: settings.reach,
            sun: settings.sun_radius,
            samples: settings.samples,
            mode: settings.pass as u32,
            flags: [view.ao.into(), view.shadows.into(), settings.reflections.into(), 0],
        };
        let params = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("RT frame"),
            contents: bytemuck::bytes_of(&frame),
            usage: BufferUsages::UNIFORM,
        });
        let image = device.create_texture(&TextureDescriptor {
            label: Some("Prism RT output"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let world = self.cache.sync(device, &mut encoder, scene, camera.target)?;
        let target = image.create_view(&Default::default());
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("RT scene"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: world.tlas.as_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: world.instances.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: world.attributes.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::TextureView(&target),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        self.queue.submit([encoder.finish()]);
        Ok(Output {
            image,
            stats: world.stats,
        })
    }
}
