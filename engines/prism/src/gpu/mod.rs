//! One device and pipeline library can render multiple independent viewports.
//! Each render submits before the shared frame constants are written again.
mod lines;
mod msaa;
mod pipelines;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub(crate) mod readback;
pub mod schedule;
mod studio;
mod sync;
mod targets;
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
mod unpack;

use crate::{Mode, Scene, View, view::RAMP};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use pipelines::Programs;
use schedule::{Stage, Variant};
pub use sync::Upload;
use targets::Targets;
use wgpu::*;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Frame {
    vp: [[f32; 4]; 4],
    inverse_vp: [[f32; 4]; 4],
    light_vp: [[f32; 4]; 4],
    eye: [f32; 4],
    key: [f32; 4],
    size: [f32; 4],
    field: [f32; 4],
    settings: [f32; 4],
    background: [f32; 4],
    options: [f32; 4],
    ramp: [[f32; 4]; 6],
    stroke: [f32; 4],
    ink: [f32; 4],
    line_detail: [f32; 4],
}

fn rgb(color: [u8; 3], alpha: f32) -> [f32; 4] {
    let [r, g, b] = color.map(|c| c as f32 / 255.);
    [r, g, b, alpha]
}

impl Frame {
    fn new(bounds: crate::scene::Bounds, v: &View, variant: Variant) -> Self {
        let cam = v.camera;
        let [w, h] = variant.raster_size().map(|x| x as f32);
        let vp = cam.matrix((w / h) as f64);

        let center = bounds.center() - cam.target;
        let key = DVec3::from(v.key.map(f64::from)).normalize();
        let r = bounds.radius().max(1e-6) * 1.025;
        let up = if key.z.abs() > 0.99 {
            DVec3::Y
        } else {
            DVec3::Z
        };
        let light = DMat4::orthographic_rh(-r, r, -r, r, 0.1 * r, 4. * r)
            * DMat4::look_at_rh(center + key * 2. * r, center, up);
        let eye = cam.axis() * cam.radius * 3.6;
        let mode = match v.mode {
            Mode::Studio => 0.,
            Mode::MatCap => 1.,
            Mode::Scalar => 2.,
            Mode::Normals => 3.,
        };
        let radius = v.edges * variant.scale() as f32;
        let legacy = if variant.lines {
            0.
        } else {
            radius
        };
        let angle = if v.lines.mode == crate::LineMode::Features {
            v.lines.crease_degrees.to_radians().cos()
        } else {
            2.
        };
        Self {
            stroke: [
                radius,
                angle,
                f32::from(v.lines.hidden) * variant.scale() as f32,
                v.lines.depth_bias,
            ],
            ink: rgb(v.lines.color, v.lines.opacity),
            line_detail: [
                v.lines.fade_below_px * variant.scale() as f32,
                v.lines.crease_degrees.to_radians().cos(),
                0.,
                0.,
            ],
            vp: vp.as_mat4().to_cols_array_2d(),
            inverse_vp: vp.inverse().as_mat4().to_cols_array_2d(),
            light_vp: light.as_mat4().to_cols_array_2d(),
            eye: eye.as_vec3().extend(f32::from(cam.perspective)).to_array(),
            key: key.as_vec3().extend(r as f32).to_array(),
            size: [w, h, 1. / w, 1. / h],
            field: [
                v.field.range[0],
                v.field.range[1],
                f32::from(v.field.logarithmic),
                v.field.bands as f32,
            ],
            settings: [legacy, mode, f32::from(variant.ao), f32::from(variant.shadows)],
            background: rgb(v.background, v.exposure),
            options: [
                v.field.threshold,
                f32::from(v.field.invalid),
                f32::from(variant.ghosts),
                f32::from(v.selection.is_some()) * variant.scale() as f32,
            ],
            ramp: RAMP.map(|c| rgb(c, 1.)),
        }
    }
}

#[derive(PartialEq)]
struct ShadowState {
    light: [[f32; 4]; 4],
    origin: DVec3,
    casters: Vec<(usize, DMat4)>,
}

#[derive(Default)]
pub struct Viewport {
    #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
    pub(crate) copies: Option<std::collections::BTreeMap<&'static str, readback::Pending>>,
    cache: sync::Cache,
    shadow: Option<ShadowState>,
    targets: Option<Targets>,
    pub generation: u64,
    pub upload: Upload,
}

impl Viewport {
    pub fn texture(&self) -> Option<&Texture> {
        self.targets.as_ref().map(|t| &t.get("output").texture)
    }

    pub fn output(&self) -> Option<&TextureView> {
        self.targets.as_ref().map(|t| &t.get("output").view)
    }

    pub fn plan(&self) -> Option<&crate::graph::Plan<Stage, schedule::Target>> {
        self.targets.as_ref().map(|t| &t.plan)
    }
}

/// One opaque instance stream written by a GPU producer on this device.
/// Layout matches the geometry pipeline: camera-relative column-major mat4,
/// RGBA, then roughness/metallic/selected/unlit, all f32. The indirect record
/// is [mesh vertex count, live count, 0, 0]. Bounds are in world coordinates.
/// External instances participate in depth and shadows but have no Scene nodes.
pub struct InstanceStream<'a> {
    pub mesh: crate::scene::MeshId,
    pub instances: &'a Buffer,
    pub indirect: &'a Buffer,
    pub bounds: crate::scene::Bounds,
}

pub const INSTANCE_STRIDE: u64 = size_of::<sync::Instance>() as u64;

pub struct Renderer {
    device: Device,
    queue: Queue,
    programs: Programs,
    uniform: Buffer,
    submit: std::sync::Mutex<()>,
}

impl Renderer {
    pub fn new(device: &Device, queue: &Queue) -> Self {
        let uniform = device.create_buffer(&BufferDescriptor {
            label: Some("Frame constants"),
            size: size_of::<Frame>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let programs = Programs::new(device, queue, &uniform);
        Self {
            device: device.clone(),
            queue: queue.clone(),
            programs,
            uniform,
            submit: std::sync::Mutex::new(()),
        }
    }

    pub fn render(&self, scene: &Scene, view: &View, size: [u32; 2], port: &mut Viewport) -> Result<()> {
        self.render_with_timestamps(scene, view, size, port, None)
    }

    /// Supply a timestamp query set with two entries per pass for asynchronous host profiling.
    pub fn render_with_timestamps(
        &self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        port: &mut Viewport,
        queries: Option<&QuerySet>,
    ) -> Result<()> {
        self.render_frame(scene, view, size, port, queries, None)
    }

    pub fn render_instances(
        &self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        port: &mut Viewport,
        stream: &InstanceStream<'_>,
    ) -> Result<()> {
        ensure!(stream.mesh.index() < scene.meshes().len(), "unknown instance mesh");
        ensure!(
            stream.instances.usage().contains(BufferUsages::VERTEX)
                && stream.instances.size() >= INSTANCE_STRIDE,
            "invalid instance buffer"
        );
        ensure!(
            stream.indirect.usage().contains(BufferUsages::INDIRECT) && stream.indirect.size() >= 16,
            "invalid draw command"
        );
        ensure!(
            stream.bounds.min.is_finite()
                && stream.bounds.max.is_finite()
                && stream.bounds.min.cmple(stream.bounds.max).all(),
            "invalid stream bounds"
        );
        self.render_frame(scene, view, size, port, None, Some(stream))
    }

    fn render_frame(
        &self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        port: &mut Viewport,
        queries: Option<&QuerySet>,
        stream: Option<&InstanceStream<'_>>,
    ) -> Result<()> {
        let limits = self.device.limits();
        ensure!(
            size.iter().all(|&x| { x > 0 && x <= limits.max_texture_dimension_2d }),
            "unsupported target size"
        );
        ensure!(
            scene
                .meshes()
                .iter()
                .all(|m| { std::mem::size_of_val(m.vertices()) as u64 <= limits.max_buffer_size }),
            "mesh exceeds device buffer size"
        );
        ensure!(
            (0.0..=8.0).contains(&view.edges)
                && view.lines.fade_below_px.is_finite()
                && view.lines.fade_below_px >= 0.
                && (0.0..=180.0).contains(&view.lines.crease_degrees)
                && (0.0..=1.0).contains(&view.lines.opacity)
                && (0.0..=1.0).contains(&view.lines.depth_bias),
            "invalid line settings"
        );
        let field = &view.field;
        ensure!(
            field.range[1] > field.range[0] && (!field.logarithmic || field.range[0] > 0.),
            "invalid field range"
        );
        ensure!(
            view.camera.radius > 0.
                && view.camera.zoom > 0.
                && glam::Vec3::from(view.key).length_squared() > 1e-10,
            "invalid camera or key"
        );
        let draws = scene.draws();
        let variant = Variant::new(size, view, draws.iter().any(|d| d.material.opacity < 1.));
        #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
        let variant = Variant {
            object_ids: port.copies.is_some(),
            ..variant
        };
        ensure!(
            variant.raster_size().into_iter().max().unwrap() <= limits.max_texture_dimension_2d,
            "supersampled target exceeds device limit"
        );
        if port.targets.as_ref().is_none_or(|t| t.variant != variant) {
            port.targets = Some(Targets::new(&self.device, &self.programs, variant)?);
            port.shadow = None;
            port.generation += 1;
        }
        let targets = port.targets.as_ref().unwrap();
        let mut bounds = scene.draw_bounds(&draws);
        if let Some(batch) = stream {
            if draws.is_empty() {
                bounds = batch.bounds;
            } else {
                bounds.include(batch.bounds.min);
                bounds.include(batch.bounds.max);
            }
        }
        let frame = Frame::new(bounds, view, variant);
        let shadow = variant.shadows.then(|| {
            let mut casters = Vec::new();
            for draw in &draws {
                if draw.material.opacity >= 1. {
                    casters.push((scene.meshes()[draw.mesh.index()].revision, draw.transform));
                }
            }
            ShadowState {
                light: frame.light_vp,
                origin: view.camera.target,
                casters,
            }
        });

        port.upload = port.cache.sync(&self.device, &self.queue, scene, &draws, view);
        if variant.lines {
            port.cache.prepare_lines(&self.device, &self.programs.segments, scene, &mut port.upload)?;
        }
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Prism"),
        });
        let [r, g, b, _] = frame.background.map(f64::from);
        for (index, step) in targets.plan.passes.iter().enumerate() {
            if step.op == Stage::Shadow
                && queries.is_none()
                && !variant.object_ids
                && stream.is_none()
                && shadow == port.shadow
            {
                port.upload.shadow_reused = true;
                continue;
            }
            let mut pass = targets.begin(
                &mut encoder,
                index,
                Color {
                    r,
                    g,
                    b,
                    a: 1.,
                },
                queries,
            );
            pass.set_pipeline(&self.programs.pipelines[&step.op]);
            pass.set_bind_group(0, &self.programs.frame, &[]);
            pass.set_bind_group(1, &targets.groups[index], &[]);
            if step.op == Stage::Strokes {
                port.cache.draw_lines(&mut pass, &draws);
            } else if step.op.geometry() {
                port.cache.draw(&mut pass, &draws, step.op.ghosts());
                if !step.op.ghosts()
                    && let Some(batch) = stream
                {
                    port.cache.draw_stream(&mut pass, batch);
                }
            } else {
                pass.draw(0..3, 0..1);
            }
            #[cfg(all(feature = "native", not(target_arch = "wasm32")))]
            if let Some(copies) = &mut port.copies {
                drop(pass);
                for &(name, _) in &step.outputs {
                    let texture = &targets.get(name).texture;
                    let copy = readback::Pending::encode(&self.device, &mut encoder, texture)?;
                    copies.insert(name, copy);
                }
            }
        }
        let commands = encoder.finish();
        // The per-device frame binding is shared. Keep each uniform write paired with its submission.
        let _guard = self.submit.lock().map_err(|_| anyhow::anyhow!("submission failed"))?;
        self.queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&frame));
        self.queue.submit([commands]);
        port.shadow = shadow.filter(|_| stream.is_none());
        Ok(())
    }
}
