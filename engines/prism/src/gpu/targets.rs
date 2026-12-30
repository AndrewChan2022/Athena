use super::{
    pipelines::{Programs, group},
    schedule::{Stage, Target, Variant},
};
use crate::graph::Plan;
use anyhow::Result;
use wgpu::*;

pub(super) struct Image {
    pub texture: Texture,
    pub view: TextureView,
}

impl Image {
    fn new(device: &Device, desc: Target) -> Self {
        let [width, height] = desc.size;
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Prism attachment"),
            format: desc.format,
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            dimension: TextureDimension::D2,
            mip_level_count: 1,
            sample_count: desc.samples,
            usage: TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | if desc.samples == 1 {
                    TextureUsages::COPY_SRC
                } else {
                    TextureUsages::empty()
                },
            view_formats: if desc.format == TextureFormat::Rgba8Unorm {
                &[TextureFormat::Rgba8UnormSrgb]
            } else {
                &[]
            },
        });
        let view = texture.create_view(&TextureViewDescriptor::default());
        Self {
            texture,
            view,
        }
    }
}

pub(super) struct Targets {
    pub variant: Variant,
    pub plan: Plan<Stage, Target>,
    pub groups: Vec<BindGroup>,
    images: Vec<Image>,
}

impl Targets {
    pub fn new(device: &Device, programs: &Programs, variant: Variant) -> Result<Self> {
        let plan = variant.compile()?;
        let images: Vec<_> = plan
            .slots
            .iter()
            .map(|desc| {
                Image::new(device, *desc)
            })
            .collect();
        let blank = Image::new(
            device,
            Target {
                size: [1, 1],
                format: TextureFormat::Rgba8Unorm,
                samples: 1,
            },
        );
        let depth = Image::new(
            device,
            Target {
                size: [1, 1],
                format: TextureFormat::Depth32Float,
                samples: 1,
            },
        );
        let mut groups = Vec::new();
        for pass in &plan.passes {
            let mut inputs = vec![
                &blank.view, &blank.view, &blank.view, &blank.view, &depth.view, &depth.view,
            ];
            let padding;
            let layout = if pass.op.reads_samples() {
                padding = Image::new(device, Target {
                    size: [1, 1],
                    format: TextureFormat::Rgba8Unorm,
                    samples: 4,
                });
                inputs.extend([&padding.view; 6]);
                &programs.resolve
            } else {
                &programs.inputs
            };
            for &key in &pass.inputs {
                let binding = match key {
                    "normal" | "weighted" | "lines" => 1,
                    "flags" | "reveal" => 2,
                    "ao" => 3,
                    "ms_color" | "ms_paint" => 6,
                    "ms_normal" => 7,
                    "ms_flags" => 8,
                    "ms_depth" if !pass.op.ghosts() => 9,
                    "ms_weight" => 10,
                    "ms_reveal" => 11,
                    "depth" | "ms_depth" if pass.op.ghosts() => {
                        // Bound as a read-only depth attachment, not sampled.
                        continue;
                    }
                    "depth" => 4,
                    "sun" => 5,
                    "paint" | "base" | "blend" | "display" | "supersampled" | "surface" => 0,
                    _ => anyhow::bail!("unbound input {key}"),
                };
                inputs[binding] = &images[plan.resources[key].slot].view;
            }
            groups.push(group(device, layout, inputs.into_iter().map(BindingResource::TextureView)));
        }
        Ok(Self {
            variant,
            plan,
            groups,
            images,
        })
    }

    pub fn get(&self, name: &str) -> &Image {
        &self.images[self.plan.resources[name].slot]
    }

    pub fn begin<'a>(
        &self,
        encoder: &'a mut CommandEncoder,
        index: usize,
        clear: Color,
        queries: Option<&QuerySet>,
    ) -> RenderPass<'a> {
        let pass = &self.plan.passes[index];
        let mut colors = Vec::new();
        let mut depth = None;
        for (key, desc) in &pass.outputs {
            let view = &self.get(key).view;
            if desc.format == TextureFormat::Depth32Float {
                depth = Some(RenderPassDepthStencilAttachment {
                    view,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                });
            } else {
                let color = match *key {
                    "reveal" | "ms_reveal" => Color::WHITE,
                    "base" if matches!(pass.op, Stage::Scalar | Stage::ScalarIds) => clear,
                    _ => Color::TRANSPARENT,
                };
                colors.push(Some(RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(color),
                        store: StoreOp::Store,
                    },
                }));
            }
        }
        if pass.op.ghosts() {
            depth = Some(RenderPassDepthStencilAttachment {
                view: &self.get(pass.inputs[0]).view,
                depth_ops: None,
                stencil_ops: None,
            });
        }
        encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some(pass.name),
            color_attachments: &colors,
            depth_stencil_attachment: depth,
            timestamp_writes: queries.map(|set| RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: Some(2 * index as u32),
                end_of_pass_write_index: Some(2 * index as u32 + 1),
            }),
            occlusion_query_set: None,
        })
    }
}
