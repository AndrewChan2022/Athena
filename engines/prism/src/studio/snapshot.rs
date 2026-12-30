//! Render the same desktop controls without a window, including native viewport textures.
use super::{
    demo::Model,
    ui::{Host, Studio},
};
use anyhow::Result;
use eframe::{
    egui::{self, epaint::mutex::RwLock},
    egui_wgpu,
};
use athena_prism::capture::{Headless, read_texture};
use std::sync::Arc;
use wgpu::*;

pub fn capture(
    gpu: &Headless,
    id: &str,
    model: Model,
    compare: bool,
    output: &str,
    frames: usize,
) -> Result<()> {
    let format = TextureFormat::Rgba8Unorm;
    let painter = Arc::new(RwLock::new(egui_wgpu::Renderer::new(&gpu.device, format, None, 1, false)));
    let host = Host {
        device: gpu.device.clone(),
        queue: gpu.queue.clone(),
        painter: painter.clone(),
        adapter: gpu.info.name.clone(),
    };
    let mut studio = Studio::new(host, id, model, compare);
    studio.play = false;
    let ctx = egui::Context::default();
    let target = gpu.device.create_texture(&TextureDescriptor {
        label: Some("Desktop snapshot"),
        size: Extent3d {
            width: 1440,
            height: 920,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::COPY_SRC | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    // Settle panel sizes and previous-frame counters before reading back.
    if frames > 1 {
        std::fs::create_dir_all(output)?;
    }
    let clock = std::time::Instant::now();
    for frame in 0..frames + 2 {
        if frames > 1 {
            studio.model.seek(frame.saturating_sub(2) as f64 / frames as f64);
        }
        let out = ctx.run(
            egui::RawInput {
                // Use the real export clock for sequences. Let a still advance
                // past the idle delay instead of reporting egui's synthetic 60 Hz.
                time: Some(if frames > 1 {
                    clock.elapsed().as_secs_f64()
                } else {
                    frame as f64
                }),
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440., 920.))),
                ..Default::default()
            },
            |ctx| {
                studio.show(ctx);
            },
        );
        let jobs = ctx.tessellate(out.shapes, out.pixels_per_point);
        let screen = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [1440, 920],
            pixels_per_point: out.pixels_per_point,
        };
        let mut renderer = painter.write();
        for (id, delta) in &out.textures_delta.set {
            renderer.update_texture(&gpu.device, &gpu.queue, *id, delta);
        }
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let cmds = renderer.update_buffers(&gpu.device, &gpu.queue, &mut encoder, &jobs, &screen);
        {
            let mut pass = encoder
                .begin_render_pass(&RenderPassDescriptor {
                    label: Some("Studio UI"),
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::WHITE),
                            store: StoreOp::Store,
                        },
                    })],
                    ..Default::default()
                })
                .forget_lifetime();
            renderer.render(&mut pass, &jobs, &screen);
        }
        gpu.queue.submit(cmds.into_iter().chain([encoder.finish()]));
        for id in &out.textures_delta.free {
            renderer.free_texture(id);
        }
        drop(renderer);
        if frame >= 2 {
            let image = read_texture(&gpu.device, &gpu.queue, &target)?;
            if frames > 1 {
                image.save(std::path::Path::new(output).join(format!("frame-{:05}.png", frame - 2)))?;
            } else {
                image.save(output)?;
            }
        }
    }
    Ok(())
}
