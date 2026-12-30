//! Inspection only. Multisample textures cannot be copied directly to a buffer.
//! Export each pixel's four hardware samples in index order as a 2x2 tile.
use super::readback::Pending;
use anyhow::{Result, ensure};
use wgpu::*;

pub(super) fn samples(
    device: &Device,
    encoder: &mut CommandEncoder,
    source: &Texture,
) -> Result<Pending> {
    let width = 2 * source.width();
    let height = 2 * source.height();
    ensure!(
        width.max(height) <= device.limits().max_texture_dimension_2d,
        "MSAA inspection needs space for a 2x2 sample tile per pixel"
    );
    let depth = source.format() == TextureFormat::Depth32Float;
    let (entry, format, binding) = if depth {
        ("unpack_depth", TextureFormat::R32Float, 1)
    } else {
        ("unpack_color", source.format(), 0)
    };
    let staging = device.create_texture(&TextureDescriptor {
        label: Some("Sample tiles"),
        size: Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let shader = device.create_shader_module(include_wgsl!("../shaders/unpack.wgsl"));
    let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
        label: Some("Extract MSAA samples"),
        layout: None,
        vertex: VertexState {
            module: &shader,
            entry_point: Some("fullscreen"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(FragmentState {
            module: &shader,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        cache: None,
        multiview: None,
    });
    let src = source.create_view(&Default::default());
    let dst = staging.create_view(&Default::default());
    let group = device.create_bind_group(&BindGroupDescriptor {
        label: Some("Multisample source"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[BindGroupEntry {
            binding,
            resource: BindingResource::TextureView(&src),
        }],
    });
    let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
        label: Some("Extract samples"),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &dst,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(Color::TRANSPARENT),
                store: StoreOp::Store,
            },
        })],
        ..Default::default()
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.draw(0..3, 0..1);
    drop(pass);
    Pending::encode(device, encoder, &staging)
}
