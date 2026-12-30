//! Canvas presentation. All scene construction and drawing use the native renderer's code.
use crate::{
    Mode, Renderer, Viewport,
    samples::{cad, cadence::Cadence, demo},
};
use glam::DVec2;
use wasm_bindgen::prelude::*;
use wgpu::{util::TextureBlitter, *};

fn js(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

#[wasm_bindgen]
pub struct Player {
    surface: Surface<'static>,
    config: SurfaceConfiguration,
    device: Device,
    queue: Queue,
    renderer: Renderer,
    blit: TextureBlitter,
    port: Viewport,
    model: demo::Model,
    lane: usize,
    cadence: Cadence,
}

#[wasm_bindgen]
pub async fn start(canvas: web_sys::HtmlCanvasElement) -> Result<Player, JsValue> {
    console_error_panic_hook::set_once();
    let instance = Instance::new(&InstanceDescriptor {
        backends: Backends::BROWSER_WEBGPU,
        ..Default::default()
    });
    let surface = instance.create_surface(SurfaceTarget::Canvas(canvas)).map_err(js)?;
    let adapter = instance
        .request_adapter(&RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        })
        .await
        .ok_or_else(|| {
            js("WebGPU adapter unavailable")
        })?;
    let (device, queue) =
        adapter.request_device(&DeviceDescriptor::default(), None).await.map_err(js)?;
    let mut config =
        surface.get_default_config(&adapter, 1, 1).ok_or_else(|| {
            js("No canvas configuration")
        })?;
    // Prism has already encoded display RGB.
    config.format = config.format.remove_srgb_suffix();
    config.width = 0;
    let blit = TextureBlitter::new(&device, config.format);
    let renderer = Renderer::new(&device, &queue);
    Ok(Player {
        surface,
        device,
        queue,
        config,
        renderer,
        blit,
        lane: 0,
        cadence: Cadence::default(),
        port: Viewport::default(),
        model: demo::build("coupling").map_err(js)?,
    })
}

#[wasm_bindgen]
impl Player {
    pub fn load(&mut self, id: &str) -> Result<(), JsValue> {
        self.model = demo::build(id).map_err(js)?;
        self.lane = 0;
        self.cadence = Cadence::default();
        Ok(())
    }

    pub fn animated(&self) -> bool {
        self.model.animated()
    }

    pub fn time(&self) -> f64 {
        self.model.time
    }

    pub fn mode(&self) -> String {
        format!("{:?}", self.model.view.mode)
    }

    pub fn line_mode(&self) -> String {
        format!("{:?}", self.model.view.lines.mode).to_lowercase()
    }

    pub fn sampling(&self) -> String {
        self.model.quality.name().to_owned()
    }

    pub fn record_frame(&mut self, now_ms: f64) -> String {
        self.cadence.record(now_ms);
        self.cadence.label(now_ms)
    }

    pub fn idle_ms(&self) -> u32 {
        Cadence::IDLE_MS
    }

    pub fn settle_ms(&self) -> u32 {
        crate::QualityPreset::SETTLE_MS
    }

    pub fn set_lines(&mut self, mode: &str, hidden: bool, angle: f32, bias: f32, opacity: f32) -> Result<(), JsValue> {
        let lines = &mut self.model.view.lines;
        lines.mode = mode.parse().map_err(js)?;
        lines.hidden = hidden;
        lines.crease_degrees = angle;
        lines.depth_bias = bias;
        lines.opacity = opacity;
        Ok(())
    }

    pub fn edges(&self) -> f32 {
        self.model.view.edges
    }

    pub fn shadows(&self) -> bool {
        self.model.view.shadows
    }

    pub fn legend(&self) -> String {
        let [low, high] = self.model.view.field.range;
        format!("{}   ·   {low:.3} to {high:.3}", self.model.legend)
    }

    pub fn ramp(&self) -> Vec<u8> {
        let mut values = Vec::with_capacity(270);
        for i in 0..90 {
            let t = (i as f32 + 0.5) / 90.;
            values.extend(crate::view::palette(t, self.model.view.field.bands));
        }
        values
    }

    pub fn configure(
        &mut self,
        mode: &str,
        aa: &str,
        edges: f32,
        ao: bool,
        shadows: bool,
    ) -> Result<(), JsValue> {
        self.model.quality = match aa.parse() {
            Ok(preset) => preset,
            Err(_) => crate::QualityPreset::Fixed(aa.parse().map_err(js)?),
        };
        let v = &mut self.model.view;
        v.mode = match mode {
            "Studio" => Mode::Studio,
            "Scalar" => Mode::Scalar,
            "Normals" => Mode::Normals,
            "MatCap" => Mode::MatCap,
            _ => return Err(js("Unknown view")),
        };
        v.edges = edges;
        v.ao = ao;
        v.shadows = shadows;
        Ok(())
    }

    pub fn section(&mut self, offset: f32) -> Result<(), JsValue> {
        self.model.scene = cad::section(offset).map_err(js)?.scene;
        self.model.view.selection = None;
        Ok(())
    }

    pub fn orbit(&mut self, dx: f64, dy: f64) {
        self.model.view.camera.orbit(DVec2::new(dx, dy));
    }

    pub fn pan(&mut self, dx: f64, dy: f64, w: f64, h: f64) {
        self.model.view.camera.pan(DVec2::new(dx, dy), DVec2::new(w, h));
    }

    pub fn zoom(&mut self, delta: f64) {
        let camera = &mut self.model.view.camera;
        camera.zoom = (camera.zoom * (-delta * 0.001).exp()).clamp(0.07, 100.);
    }

    pub fn pick(&mut self, x: f64, y: f64, w: f64, h: f64) -> String {
        let scene = self.model.lane(self.lane);
        let view = &self.model.view;
        let hit = scene.pick(view, DVec2::new(x, y), DVec2::new(w, h), false);
        if let Some(hit) = hit {
            let name = scene.node(hit.object).name.clone();
            self.model.view.selection = Some(hit.object);
            if self.model.view.mode == Mode::Scalar {
                return format!(
                    "{} · element {} · {} {:.5}",
                    name, hit.element, self.model.legend, hit.value
                );
            }
            format!("{} · triangle {}", name, hit.triangle)
        } else {
            self.model.view.selection = None;
            String::new()
        }
    }

    pub fn graph(&self) -> String {
        self.port.plan().map(|plan| {
            plan.describe()
        }).unwrap_or_default()
    }

    pub fn resources(&self) -> String {
        use std::fmt::Write;
        let mut text = String::new();
        if let Some(plan) = self.port.plan() {
            for (slot, target) in plan.slots.iter().enumerate() {
                let [w, h] = target.size;
                let _ = writeln!(text, "@{slot}  {w}×{h}  {:?}  {}x", target.format, target.samples);
                for (name, life) in &plan.resources {
                    if life.slot == slot {
                        let _ = writeln!(text, "    {name}  [{}..{}]", life.first, life.last);
                    }
                }
            }
        }
        text
    }

    pub fn render(
        &mut self,
        width: u32,
        height: u32,
        time: f64,
        lane: usize,
        moving: bool,
    ) -> Result<String, JsValue> {
        if width == 0 || height == 0 || lane > 3 {
            return Err(js("Invalid viewport or lane"));
        }
        if self.model.animated() && time != self.model.time {
            self.model.seek(time);
        }
        if self.lane != lane {
            self.model.view.selection = None;
            self.lane = lane;
        }
        self.model.prepare_frame([width, height], moving);
        let scene = self.model.lane(lane);
        self.renderer.render(scene, &self.model.view, [width, height], &mut self.port).map_err(js)?;
        if self.config.width != width || self.config.height != height {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
        }
        let frame = self.surface.get_current_texture().map_err(js)?;
        let target = frame.texture.create_view(&TextureViewDescriptor::default());
        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor::default());
        self.blit.copy(&self.device, &mut encoder, self.port.output().unwrap(), &target);
        self.queue.submit([encoder.finish()]);
        frame.present();
        let u = &self.port.upload;
        Ok(format!(
            "{} triangles   ·   {} B geometry   ·   {} B instances   ·   {} B lines",
            u.triangles, u.geometry_bytes, u.instance_bytes, u.line_bytes
        ))
    }
}
