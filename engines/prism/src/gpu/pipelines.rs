use super::{schedule::Stage, studio, sync::Instance};
use crate::Vertex;
use std::collections::HashMap;
use wgpu::*;

pub(super) struct Programs {
    pub frame: BindGroup,
    pub inputs: BindGroupLayout,
    pub resolve: BindGroupLayout,
    pub segments: BindGroupLayout,
    pub pipelines: HashMap<Stage, RenderPipeline>,
}

fn layout(device: &Device, label: &str, types: &[BindingType]) -> BindGroupLayout {
    let entries: Vec<_> = types
        .iter()
        .enumerate()
        .map(|(i, ty)| BindGroupLayoutEntry {
            binding: i as u32,
            visibility: ShaderStages::VERTEX_FRAGMENT,
            ty: *ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

pub(super) fn group<'a>(
    device: &Device,
    layout: &BindGroupLayout,
    bindings: impl IntoIterator<Item = BindingResource<'a>>,
) -> BindGroup {
    let entries: Vec<_> = bindings
        .into_iter()
        .enumerate()
        .map(|(i, resource)| BindGroupEntry {
            binding: i as u32,
            resource,
        })
        .collect();
    device.create_bind_group(&BindGroupDescriptor {
        label: Some("Prism bindings"),
        layout,
        entries: &entries,
    })
}

impl Programs {
    pub fn new(device: &Device, queue: &Queue, uniform: &Buffer) -> Self {
        let image = |view_dimension| BindingType::Texture {
            sample_type: TextureSampleType::Float {
                filterable: true,
            },
            multisampled: false,
            view_dimension,
        };
        let cube = image(TextureViewDimension::Cube);
        let plane = image(TextureViewDimension::D2);
        let depth = BindingType::Texture {
            sample_type: TextureSampleType::Depth,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let global = layout(
            device,
            "Frame",
            &[
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                cube,
                cube,
                plane,
                BindingType::Sampler(SamplerBindingType::Filtering),
                BindingType::Sampler(SamplerBindingType::Comparison),
            ],
        );
        let inputs = layout(device, "Images", &[plane, plane, plane, plane, depth, depth]);
        let multi = BindingType::Texture {
            sample_type: TextureSampleType::Float {
                filterable: false,
            },
            multisampled: true,
            view_dimension: TextureViewDimension::D2,
        };
        let multi_depth = BindingType::Texture {
            sample_type: TextureSampleType::Depth,
            multisampled: true,
            view_dimension: TextureViewDimension::D2,
        };
        let resolve = layout(
            device,
            "Multisample images",
            &[plane, plane, plane, plane, depth, depth, multi, multi, multi, multi_depth, multi, multi],
        );
        let resolve_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("MSAA shading and resolve"),
            bind_group_layouts: &[&global, &resolve],
            push_constant_ranges: &[],
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            mipmap_filter: FilterMode::Linear,
            ..Default::default()
        });
        let comparison = device.create_sampler(&SamplerDescriptor {
            compare: Some(CompareFunction::LessEqual),
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let env = studio::environment(device, queue);
        let frame = group(
            device,
            &global,
            [
                uniform.as_entire_binding(),
                BindingResource::TextureView(&env[0]),
                BindingResource::TextureView(&env[1]),
                BindingResource::TextureView(&env[2]),
                BindingResource::Sampler(&sampler),
                BindingResource::Sampler(&comparison),
            ],
        );
        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Prism"),
            bind_group_layouts: &[&global, &inputs],
            push_constant_ranges: &[],
        });
        let segments = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Line adjacency"),
            entries: &[BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let line_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("Prism lines"),
            bind_group_layouts: &[&global, &inputs, &segments],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Prism studio shaders"),
            source: ShaderSource::Wgsl(
                concat!(
                    include_str!("../shaders/common.wgsl"),
                    include_str!("../shaders/geometry.wgsl"),
                    include_str!("../shaders/lighting.wgsl"),
                    include_str!("../shaders/display.wgsl"),
                    include_str!("../shaders/lines.wgsl"),
                    include_str!("../shaders/msaa.wgsl")
                )
                .into(),
            ),
        });
        use Stage::*;
        let mut pipelines = HashMap::new();
        for stage in [
            Shadow, Opaque, OpaqueIds, Scalar, ScalarIds, Occlusion, Lighting, Ghosts,
            Composite, Finish, Fxaa, Resolve, Ink, Prepass, PrepassIds, Forward, MultiOpaque, MultiGhosts,
        ] {
            pipelines.insert(stage, pipeline(device, &shader, &layout, stage));
        }
        for stage in [ForwardResolve, FullResolve, SelectiveResolve, MultiOcclusion] {
            pipelines.insert(stage, pipeline(device, &shader, &resolve_layout, stage));
        }
        pipelines.insert(Strokes, pipeline(device, &shader, &line_layout, Strokes));
        Self {
            frame,
            segments,
            inputs,
            resolve,
            pipelines,
        }
    }
}

fn pipeline(
    device: &Device,
    module: &ShaderModule,
    layout: &PipelineLayout,
    stage: Stage,
) -> RenderPipeline {
    let buffers = [
        VertexBufferLayout {
            array_stride: size_of::<Vertex>() as u64,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x3,2=>Float32x3,3=>Float32,4=>Unorm8x4],
        },
        VertexBufferLayout {
            array_stride: size_of::<Instance>() as u64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![5=>Float32x4,6=>Float32x4,7=>Float32x4,8=>Float32x4,9=>Float32x4,10=>Float32x4],
        },
    ];
    let targets: Vec<_> = stage
        .colors()
        .iter()
        .enumerate()
        .map(|(i, &format)| {
            let blend = if stage == Stage::Strokes {
                let maximum = BlendComponent {
                    src_factor: BlendFactor::One,
                    dst_factor: BlendFactor::One,
                    operation: BlendOperation::Max,
                };
                Some(BlendState {
                    color: maximum,
                    alpha: maximum,
                })
            } else if stage.ghosts() {
                let part = if i == 0 {
                    BlendComponent {
                        src_factor: BlendFactor::One,
                        dst_factor: BlendFactor::One,
                        operation: BlendOperation::Add,
                    }
                } else {
                    BlendComponent {
                        src_factor: BlendFactor::Zero,
                        dst_factor: BlendFactor::OneMinusSrc,
                        operation: BlendOperation::Add,
                    }
                };
                Some(BlendState {
                    color: part,
                    alpha: part,
                })
            } else {
                None
            };
            Some(ColorTargetState {
                format,
                blend,
                write_mask: ColorWrites::ALL,
            })
        })
        .collect();
    let shadow = stage == Stage::Shadow;
    let vertex = if stage == Stage::Strokes {
        "expand_edge"
    } else if shadow {
        "shadow"
    } else if stage.geometry() {
        "surface"
    } else {
        "screen"
    };
    let bias = if shadow {
        DepthBiasState {
            constant: 2,
            slope_scale: 1.5,
            clamp: 0.,
        }
    } else {
        DepthBiasState::default()
    };
    device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some(stage.entry()),
        layout: Some(layout),
        vertex: VertexState {
            module,
            entry_point: Some(vertex),
            compilation_options: Default::default(),
            buffers: if stage == Stage::Strokes {
                &buffers[1..]
            } else if stage.geometry() {
                &buffers
            } else {
                &[]
            },
        },
        primitive: PrimitiveState::default(),
        depth_stencil: stage.geometry().then_some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: !stage.ghosts(),
            depth_compare: CompareFunction::LessEqual,
            stencil: Default::default(),
            bias,
        }),
        multisample: MultisampleState {
            count: stage.samples(),
            ..Default::default()
        },
        fragment: (!shadow).then_some(FragmentState {
            module,
            entry_point: Some(stage.entry()),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        cache: None,
        multiview: None,
    })
}
