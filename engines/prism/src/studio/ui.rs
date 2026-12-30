//! Egui host only. Scene geometry stays on the same wgpu device as the UI.
use super::{
    cad,
    catalog::{self, CATALOG},
    demo::{self, Model},
};
use anyhow::{Context, Result};
use eframe::{
    egui::{self, epaint::mutex::RwLock, *},
    egui_wgpu,
};
use glam::{DVec2, DVec3};
use athena_prism::{Mode, QualityPreset, Renderer, View, Viewport, interaction::Hit, view::palette};
use athena_prism::{Scene, samples::cadence::Cadence};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

const NAVY: Color32 = Color32::from_rgb(16, 29, 47);
const INK: Color32 = Color32::from_rgb(24, 46, 69);
const MUTED: Color32 = Color32::from_rgb(87, 109, 128);
const TEAL: Color32 = Color32::from_rgb(8, 116, 124);
const MINT: Color32 = Color32::from_rgb(107, 232, 205);

pub struct Host {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub painter: Arc<RwLock<egui_wgpu::Renderer>>,
    pub adapter: String,
}

#[derive(Default)]
struct Tile {
    port: Viewport,
    texture: Option<TextureId>,
    displayed: Option<(usize, View, [u32; 2])>,
}

impl Tile {
    /// UI-only paints can present the last texture without another scene submission.
    fn submit(
        &mut self,
        renderer: &Renderer,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
    ) -> Result<Option<Duration>> {
        let key = (scene.revision(), *view, size);
        if self.displayed == Some(key) {
            return Ok(None);
        }
        self.displayed = None;
        let start = Instant::now();
        renderer.render(scene, view, size, &mut self.port)?;
        let elapsed = start.elapsed();
        self.displayed = Some(key);
        Ok(Some(elapsed))
    }
}

pub struct Studio {
    host: Host,
    renderer: Renderer,
    tiles: [Tile; 4],
    cadence: Cadence,
    submit_ms: f64,
    pub(super) model: Model,
    initial: View,
    initial_quality: QualityPreset,
    settle_at: f64,
    current: String,
    filter: String,
    compare: bool,
    pub(super) play: bool,
    speed: f64,
    section: f32,
    hit: Option<Hit>,
    anchor: Option<DVec3>,
    hover: Option<Hit>,
    error: String,
    drag_start: Option<Pos2>,
    ghost_pick: bool,
    hidden: Vec<athena_prism::NodeId>,
    layout_initialized: bool,
    window_test: bool,
}

fn label(ui: &mut Ui, s: &str) {
    ui.add_space(13.);
    ui.label(RichText::new(s).size(11.).strong().color(MUTED));
    ui.add_space(3.);
}

fn logo(ui: &mut Ui) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(vec2(32., 32.), Sense::hover());
        let a = r.left_bottom();
        let b = r.right_bottom();
        let c = r.center_top();
        let m = r.center() + vec2(0., 4.);
        for (tri, color) in [
            ([a, c, m], MINT),
            ([m, c, b], Color32::from_rgb(67, 157, 255)),
            ([a, m, b], Color32::from_rgb(63, 115, 190)),
        ] {
            ui.painter().add(Shape::convex_polygon(tri.to_vec(), color, Stroke::NONE));
        }
        ui.add_space(3.);
        ui.label(RichText::new("Prism").strong().size(27.).color(Color32::WHITE));
        ui.label(RichText::new("  /  01").monospace().size(12.).color(MINT));
    });
}

fn legend(ui: &mut Ui, model: &Model) {
    let field = model.view.field;
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 12.), Sense::hover());
    for i in 0..128 {
        let [r, g, b] = palette((i as f32 + 0.5) / 128., field.bands);
        let x = rect.left() + rect.width() * i as f32 / 128.;
        ui.painter().rect_filled(
            Rect::from_min_size(pos2(x, rect.top()), vec2(rect.width() / 128. + 0.5, 12.)),
            0.,
            Color32::from_rgb(r, g, b),
        );
    }
    ui.horizontal(|ui| {
        ui.monospace(format!("{:.3}", field.range[0]));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.monospace(format!("{:.3}", field.range[1]));
        });
    });
}

impl Studio {
    pub fn new(host: Host, id: &str, model: Model, compare: bool) -> Self {
        let renderer = Renderer::new(&host.device, &host.queue);
        let initial = model.view;
        let play = model.animated();
        Self {
            host,
            renderer,
            tiles: Default::default(),
            cadence: Cadence::default(),
            submit_ms: 0.,
            initial_quality: model.quality,
            settle_at: 0.,
            model,
            initial,
            current: id.to_owned(),
            filter: String::new(),
            compare,
            play,
            speed: 1.,
            section: 0.082,
            hit: None,
            anchor: None,
            hover: None,
            error: String::new(),
            drag_start: None,
            ghost_pick: false,
            hidden: Vec::new(),
            layout_initialized: false,
            window_test: std::env::var_os("PRISM_WINDOW_TEST").is_some(),
        }
    }

    fn switch(&mut self, id: &str) {
        match demo::build(id) {
            Ok(model) => {
                self.initial = model.view;
                self.initial_quality = model.quality;
                self.settle_at = 0.;
                self.play = model.animated();
                self.model = model;
                self.current = id.to_owned();
                self.cadence = Cadence::default();
                self.hidden.clear();
                self.hit = None;
                self.hover = None;
                self.anchor = None;
                self.section = 0.082;
                self.error.clear();
            }
            Err(err) => {
                self.error = format!("{err:#}");
            }
        }
    }

    fn sidebar(&mut self, ctx: &egui::Context) {
        SidePanel::left("catalog")
            .exact_width(222.)
            .resizable(false)
            .frame(Frame::new().fill(NAVY).inner_margin(Margin::symmetric(16, 18)))
            .show(ctx, |ui| {
                logo(ui);
                ui.add_space(16.);
                ui.add(
                    TextEdit::singleline(&mut self.filter)
                        .hint_text("Search examples")
                        .desired_width(185.)
                        .margin(Margin::symmetric(9, 6)),
                );
                ui.add_space(8.);
                let search = self.filter.trim().to_lowercase();
                ScrollArea::vertical().show(ui, |ui| {
                    let mut group = "";
                    for item in CATALOG {
                        if !format!("{} {} {}", item.title, item.group, item.id)
                            .to_lowercase()
                            .contains(&search)
                        {
                            continue;
                        }
                        if item.group != group {
                            group = item.group;
                            ui.add_space(10.);
                            ui.label(RichText::new(group.to_uppercase()).size(11.).strong().color(MINT));
                            ui.add_space(3.);
                        }
                        let selected = self.current == item.id;
                        let available = item.available();
                        let text = RichText::new(item.title).size(14.).color(if available {
                            Color32::from_rgb(224, 236, 247)
                        } else {
                            Color32::GRAY
                        });
                        let fill = if selected {
                            Color32::from_rgb(38, 71, 93)
                        } else {
                            NAVY
                        };
                        let button = Button::new(text)
                            .fill(fill)
                            .stroke(Stroke::NONE)
                            .min_size(vec2(ui.available_width() - 2., 26.));
                        if ui.add_enabled(available, button).on_hover_text(item.note).clicked() {
                            self.switch(item.id);
                        }
                    }
                });
            });
    }

    fn inspector(&mut self, ctx: &egui::Context) {
        SidePanel::right("Inspector")
            .exact_width(244.)
            .resizable(false)
            .frame(Frame::new().fill(Color32::WHITE).inner_margin(Margin::symmetric(16, 10)))
            .show(ctx, |ui| {
                ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 7.;
                    label(ui, "VIEWPORT");
                    let view = &mut self.model.view;
                    ui.horizontal_wrapped(|ui| {
                        for (mode, title) in [
                            (Mode::Studio, "Lit"),
                            (Mode::MatCap, "MatCap"),
                            (Mode::Normals, "Normals"),
                            (Mode::Scalar, "Field"),
                        ] {
                            ui.selectable_value(&mut view.mode, mode, title);
                        }
                    });
                    ui.checkbox(&mut view.camera.perspective, "Perspective");
                    let mut width = view.edges * 2.;
                    if ui.add(Slider::new(&mut width, 0.0..=4.).text("Line width (px)")).changed() {
                        view.edges = width * 0.5;
                    }
                    if view.edges > 0. {
                        use athena_prism::LineMode;
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(&mut view.lines.mode, LineMode::Mesh, "Mesh");
                            ui.selectable_value(&mut view.lines.mode, LineMode::Features, "Features");
                            ui.selectable_value(&mut view.lines.mode, LineMode::Legacy, "Legacy");
                        });
                        if view.lines.mode == LineMode::Features {
                            ui.add(Slider::new(&mut view.lines.crease_degrees, 1.0..=120.).text("Crease °"));
                        }
                        if view.lines.mode != LineMode::Legacy {
                            ui.checkbox(&mut view.lines.hidden, "Dashed hidden lines");
                            ui.add(Slider::new(&mut view.lines.opacity, 0.0..=1.).text("Line opacity"));
                            let mut bias = view.lines.depth_bias * 1e6;
                            if ui.add(Slider::new(&mut bias, 0.0..=50.).text("Bias × 1e−6")).changed() {
                                view.lines.depth_bias = bias * 1e-6;
                            }
                        }
                    }
                    if view.mode == Mode::Studio {
                        ui.add(Slider::new(&mut view.exposure, 0.25..=2.).text("Exposure"));
                        ui.checkbox(&mut view.ao, "Ambient occlusion");
                        ui.checkbox(&mut view.shadows, "Key shadow");
                    }
                    if view.mode != Mode::Scalar {
                        use athena_prism::AntiAliasing::*;
                        use QualityPreset::*;
                        let preset = &mut self.model.quality;
                        let options = [
                            (Performance, "Performance"),
                            (Balanced, "Balanced"),
                            (Quality, "Quality"),
                            (Ultra, "Ultra"),
                            (Fixed(Off), "Fixed · Off"),
                            (Fixed(Fxaa), "Fixed · FXAA"),
                            (Fixed(Ssaa4), "Fixed · 4× SSAA"),
                            (Fixed(Msaa4), "Forward MSAA"),
                            (Fixed(Deferred4), "Deferred MSAA"),
                            (Fixed(Selective4), "Selective MSAA"),
                        ];
                        ui.horizontal_wrapped(|ui| {
                            ComboBox::from_id_salt("quality")
                                .selected_text(options.iter().find(|(value, _)| {
                                    value == preset
                                }).unwrap().1)
                                .show_ui(ui, |ui| {
                                    for (value, name) in options {
                                        ui.selectable_value(preset, value, name);
                                    }
                                });
                            ui.label(match view.aa {
                                Off => "AA off",
                                Fxaa => "FXAA",
                                Ssaa4 => "4× SSAA",
                                Msaa4 => "Forward 4×",
                                Deferred4 => "Deferred 4×",
                                Selective4 => "Selective 4×",
                            });
                        });
                    } else {
                        let field = &mut view.field;
                        label(ui, self.model.legend);
                        ui.horizontal(|ui| {
                            let [a, b] = &mut field.range;
                            let low = if field.logarithmic {
                                0.0001
                            } else {
                                -1e6
                            };
                            ui.add(DragValue::new(a).speed(0.005).range(low..=(*b - 0.001)));
                            ui.label("to");
                            ui.add(DragValue::new(b).speed(0.005).range((*a + 0.001)..=1e6));
                        });
                        ui.add(Slider::new(&mut field.bands, 0..=24).text("Bands"));
                        ui.add_enabled(
                            field.range[0] > 0.,
                            Checkbox::new(&mut field.logarithmic, "Logarithmic"),
                        );
                        ui.checkbox(&mut field.invalid, "Mark nonpositive");
                        let mut enabled = field.threshold != f32::MAX;
                        if ui.checkbox(&mut enabled, "Upper threshold").changed() {
                            field.threshold = if enabled {
                                field.range[1]
                            } else {
                                f32::MAX
                            };
                        }
                        if enabled {
                            ui.add(Slider::new(&mut field.threshold, field.range[0]..=field.range[1]));
                        }
                        legend(ui, &self.model);
                    }
                    if self.current == "section" {
                        label(ui, "CLIP PLANE");
                        let previous = self.section;
                        if ui.add(Slider::new(&mut self.section, -1.39..=1.39).text("Offset")).changed()
                        {
                            self.mark_motion(ui.ctx());
                            match cad::section(self.section) {
                                Ok(m) => {
                                    self.model.scene = m.scene;
                                    self.hidden.clear();
                                    self.hover = None;
                                    self.hit = None;
                                    self.anchor = None;
                                    self.error.clear();
                                }
                                Err(err) => {
                                    self.section = previous;
                                    self.error = err.to_string();
                                }
                            }
                        }
                    }
                    ui.add_space(4.);
                    ui.separator();
                    label(ui, "INSPECT");
                    ui.checkbox(&mut self.ghost_pick, "Pick ghost surfaces");
                    if let Some(hit) = self.hit.or(self.hover) {
                        ui.label(
                            RichText::new(&self.model.scene.node(hit.object).name).strong().color(TEAL),
                        );
                        if hit.element != 0 {
                            ui.monospace(format!("Hex {}   Node {}", hit.element, hit.nearest_point));
                            ui.monospace(format!("Field  {:.5}", hit.value));
                        }
                        ui.monospace(format!("Face triangle  {}", hit.triangle));
                        ui.monospace(format!(
                            "XYZ  {:.2}  {:.2}  {:.2}",
                            hit.position.x, hit.position.y, hit.position.z
                        ));
                        if let Some(anchor) = self.anchor {
                            ui.label(
                                RichText::new(format!("Distance  {:.5}", anchor.distance(hit.position)))
                                    .strong(),
                            );
                        }
                        if self.hit.is_some() && !self.model.animated() {
                            ui.horizontal(|ui| {
                                if ui.small_button("Hide").clicked() {
                                    self.model.scene.node_mut(hit.object).visible = false;
                                    self.hidden.push(hit.object);
                                    self.hit = None;
                                    self.anchor = None;
                                    self.hover = None;
                                }
                                if ui.small_button("Isolate").clicked() {
                                    self.isolate(&[hit.object]);
                                }
                            });
                        }
                        if ui.small_button("Clear selection").clicked() {
                            self.hit = None;
                            self.anchor = None;
                        }
                    } else {
                        ui.label("Click a surface to inspect. Shift-click a second point to measure.");
                    }
                    ui.add_space(6.);
                    ui.separator();
                    if !self.hidden.is_empty() && ui.button("Show all").clicked() {
                        self.restore();
                    }
                    label(ui, "FRAME GRAPH");
                    let port = &self.tiles[0].port;
                    if let Some(plan) = port.plan() {
                        for (i, step) in plan.passes.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{:02}", i + 1))
                                        .monospace()
                                        .color(TEAL)
                                        .size(11.),
                                );
                                ui.label(step.name);
                            })
                            .response
                            .on_hover_text(format!(
                                "Inputs  {}\nOutputs  {}",
                                step.inputs.join(", "),
                                step.outputs
                                    .iter()
                                    .map(|(key, _)| {
                                        *key
                                    })
                                    .collect::<Vec<_>>()
                                    .join(", ")
                            ));
                        }
                        ui.add_space(6.);
                        let bytes: u64 = plan.slots.iter().map(|slot| {
                            slot.bytes()
                        }).sum();
                        ui.small(format!("{} texture slots · {:.1} MiB", plan.slots.len(),
                            bytes as f64 / 1048576.));
                        ui.small(format!(
                            "{} B mesh / {} B instances / {} B lines",
                            port.upload.geometry_bytes, port.upload.instance_bytes, port.upload.line_bytes
                        ));
                    }
                    if !self.error.is_empty() {
                        ui.colored_label(Color32::DARK_RED, &self.error);
                    }
                });
            });
    }

    fn restore(&mut self) {
        for id in self.hidden.drain(..) {
            self.model.scene.node_mut(id).visible = true;
        }
    }

    fn isolate(&mut self, keep: &[athena_prism::NodeId]) {
        if keep.is_empty() {
            return;
        }
        let scene = &mut self.model.scene;
        let mut visible = std::collections::BTreeSet::new();
        for &id in keep {
            let mut next = Some(id);
            while let Some(node) = next {
                visible.insert(node);
                next = scene.parent(node);
            }
        }
        for draw in scene.draws() {
            if !visible.contains(&draw.id) {
                scene.node_mut(draw.id).visible = false;
                self.hidden.push(draw.id);
            }
        }
        self.hit = None;
        self.hover = None;
        self.anchor = None;
    }

    fn mark_motion(&mut self, ctx: &egui::Context) {
        let delay = std::time::Duration::from_millis(u64::from(QualityPreset::SETTLE_MS));
        self.settle_at = ctx.input(|input| {
            input.time
        }) + delay.as_secs_f64();
    }

    fn interact(&mut self, ui: &Ui, response: &Response, index: usize) {
        let rect = response.rect;
        let size = DVec2::new(rect.width() as f64, rect.height() as f64);
        let delta = ui.input(|i| {
            i.pointer.delta()
        });
        let d = DVec2::new(delta.x as f64, delta.y as f64);
        if !self.model.animated()
            && ui.input(|i| {
                i.modifiers.command
            })
            && (response.dragged_by(PointerButton::Primary)
                || response.drag_stopped_by(PointerButton::Primary))
            && let Some(start) = ui
                .input(|i| {
                    i.pointer.press_origin()
                })
                .or(self.drag_start)
            && let Some(end) = response.interact_pointer_pos()
        {
            let box_rect = Rect::from_two_pos(start, end).intersect(rect);
            self.drag_start = Some(start);
            if response.drag_stopped_by(PointerButton::Primary) {
                let polygon = [
                    box_rect.left_top(),
                    box_rect.right_top(),
                    box_rect.right_bottom(),
                    box_rect.left_bottom(),
                ]
                .map(|p| {
                    DVec2::new((p.x - rect.left()) as f64, (p.y - rect.top()) as f64)
                });
                let selected = self.model.scene.lasso(&self.model.view, &polygon, size);
                self.isolate(&selected.into_iter().collect::<Vec<_>>());
                self.drag_start = None;
            }
            return;
        }
        self.drag_start = None;
        let cam = &mut self.model.view.camera;
        let previous = (cam.azimuth, cam.elevation, cam.target, cam.zoom);
        if response.dragged_by(PointerButton::Primary) {
            cam.orbit(d);
        }
        if response.dragged_by(PointerButton::Secondary) || response.dragged_by(PointerButton::Middle) {
            cam.pan(d, size);
        }
        if response.hovered() {
            let wheel = ui.input(|i| {
                i.smooth_scroll_delta.y
            });
            cam.zoom = (cam.zoom * (wheel as f64 * 0.003).exp()).clamp(0.07, 100.);
        }
        if previous != (cam.azimuth, cam.elevation, cam.target, cam.zoom) {
            self.mark_motion(ui.ctx());
        }
        let clicked = response.clicked() || response.double_clicked();
        if let Some(p) = response.hover_pos()
            && (clicked || (!response.dragged() && d != DVec2::ZERO))
        {
            let point = DVec2::new((p.x - rect.left()) as f64, (p.y - rect.top()) as f64);
            let (view, _) = self.display(index);
            self.hover = self.model.lane(index).pick(&view, point, size, self.ghost_pick);
            if clicked {
                if ui.input(|i| {
                    i.modifiers.shift
                }) {
                    self.anchor = self.hit.map(|h| {
                        h.position
                    });
                } else {
                    self.anchor = None;
                }
                self.hit = self.hover;
                if self.hit.is_some() {
                    self.play = false;
                }
                if response.double_clicked()
                    && let Some(hit) = self.hit
                {
                    self.model.view.camera.target = hit.position;
                }
            }
            ui.ctx().request_repaint();
        }
    }

    fn display(&self, index: usize) -> (View, &'static str) {
        let mut view = self.model.view;
        view.selection = self.hit.or(self.hover).map(|h| {
            h.object
        });
        let label = if self.compare && self.current == "sequence" {
            ["Forward sweep", "Reverse sweep", "Both ends", "Alternating sectors"][index]
        } else if self.compare {
            match index {
                1 => {
                    view.mode = Mode::MatCap;
                    view.edges = 0.;
                    "MatCap"
                }
                2 => {
                    view.mode = Mode::Studio;
                    view.edges = 0.65;
                    "Edges"
                }
                3 => {
                    view.mode = if self.model.cells != 0 {
                        Mode::Scalar
                    } else {
                        Mode::Normals
                    };
                    view.edges = 0.;
                    if self.model.cells != 0 {
                        "Field"
                    } else {
                        "Normals"
                    }
                }
                _ => "Active view",
            }
        } else {
            ""
        };
        (view, label)
    }

    fn tile(&mut self, ui: &mut Ui, rect: Rect, index: usize) -> Option<Duration> {
        let (view, label) = self.display(index);
        let scene = self.model.lane(index);
        let t = &mut self.tiles[index];
        let scale = ui.ctx().pixels_per_point();
        let size = [
            (rect.width() * scale).round().max(1.) as u32,
            (rect.height() * scale).round().max(1.) as u32,
        ];
        let generation = t.port.generation;
        let submitted = match t.submit(&self.renderer, scene, &view, size) {
            Ok(elapsed) => elapsed,
            Err(err) => {
                self.error = err.to_string();
                return None;
            }
        };
        if t.port.generation != generation {
            let mut painter = self.host.painter.write();
            // egui decodes a sampled linear value to display RGB. Use a view that linearizes on read.
            let texture = &t.port.texture().unwrap().create_view(&wgpu::TextureViewDescriptor {
                format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
                ..Default::default()
            });
            if let Some(id) = t.texture {
                painter.update_egui_texture_from_wgpu_texture(
                    &self.host.device,
                    texture,
                    wgpu::FilterMode::Linear,
                    id,
                );
            } else {
                t.texture = Some(painter.register_native_texture(
                    &self.host.device,
                    texture,
                    wgpu::FilterMode::Linear,
                ));
                ui.ctx().request_repaint();
            }
        }
        let painter = ui.painter_at(rect);
        painter.image(
            t.texture.unwrap(),
            rect,
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color32::WHITE,
        );
        if let Some(a) = self.drag_start
            && rect.contains(a)
            && let Some(b) = ui.input(|i| {
                i.pointer.interact_pos()
            })
        {
            let area = Rect::from_two_pos(a, b);
            painter.rect_filled(area, 0., TEAL.gamma_multiply(0.15));
            painter.rect_stroke(area, 0., Stroke::new(1_f32, TEAL), StrokeKind::Inside);
        }
        if self.compare {
            let label = if self.current == "sequence" {
                let amount = scene.draws().len();
                let progress = Rect::from_min_size(
                    rect.left_bottom() + vec2(16., -16.),
                    vec2(rect.width() - 32., 4.),
                );
                painter.rect_filled(progress, 2., Color32::from_rgb(189, 205, 219));
                painter.rect_filled(
                    Rect::from_min_size(progress.min, vec2(progress.width() * amount as f32 / 12., 4.)),
                    2.,
                    TEAL,
                );
                format!("{label}    {amount} / 12")
            } else {
                label.to_owned()
            };
            painter.text(
                rect.left_top() + vec2(14., 12.),
                Align2::LEFT_TOP,
                label,
                FontId::proportional(14.),
                INK,
            );
        }
        if let Some(hit) = self.hit
            && scene.node(hit.object).visible
        {
            let position = |p| {
                let pixel =
                    view.camera.project(p, DVec2::new(rect.width() as f64, rect.height() as f64));
                rect.min + vec2(pixel.x as f32, pixel.y as f32)
            };
            let b = position(hit.position);
            painter.circle_filled(b, 4., Color32::from_rgb(255, 169, 52));
            painter.circle_stroke(b, 5., Stroke::new(1.5_f32, NAVY));
            if let Some(anchor) = self.anchor {
                let a = position(anchor);
                painter.line_segment([a, b], Stroke::new(2_f32, TEAL));
                painter.circle_filled(a, 4., TEAL);
                painter.text(
                    a.lerp(b, 0.5),
                    Align2::CENTER_BOTTOM,
                    format!("{:.4}", anchor.distance(hit.position)),
                    FontId::monospace(14.),
                    NAVY,
                );
            }
        }
        submitted
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        let now_ms = ctx.input(|input| {
            input.time * 1000.
        });
        if !self.layout_initialized {
            ctx.set_visuals(Visuals::light());
            ctx.style_mut(|style| {
                style.visuals.override_text_color = Some(INK);
                style.visuals.selection.bg_fill = Color32::from_rgb(141, 226, 219);
                style.visuals.selection.stroke = Stroke::new(1_f32, Color32::WHITE);
                style.spacing.slider_width = 82.;
                style.spacing.interact_size.y = 22.;
            });
            self.layout_initialized = true;
        }
        if !ctx.wants_keyboard_input() {
            if ctx.input(|i| {
                i.key_pressed(Key::F)
            }) {
                self.model.view.camera = self.initial.camera;
            }
            if ctx.input(|i| {
                i.key_pressed(Key::Space)
            }) {
                self.play = !self.play;
            }
            if ctx.input(|i| {
                i.key_pressed(Key::W)
            }) {
                let v = &mut self.model.view;
                v.edges = if v.edges > 0. {
                    0.
                } else {
                    0.6
                };
            }
        }
        if self.model.animated() && self.play {
            self.hit = None;
            self.hover = None;
            self.anchor = None;
            let dt = ctx.input(|i| {
                i.stable_dt.min(0.1)
            }) as f64;
            self.model.seek((self.model.time + dt * self.speed / 8.).rem_euclid(1.));
            ctx.request_repaint();
        }
        self.sidebar(ctx);
        self.inspector(ctx);
        let entry = catalog::find(&self.current);
        TopBottomPanel::top("title")
            .exact_height(72.)
            .frame(Frame::new().fill(Color32::WHITE).inner_margin(Margin::symmetric(18, 12)))
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.heading(entry.map_or("Imported mesh", |x| {
                        x.title
                    }));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        ui.toggle_value(&mut self.compare, "Compare");
                        if ui.button("Reset").clicked() {
                            self.restore();
                            self.model.view = self.initial;
                            self.model.quality = self.initial_quality;
                            self.settle_at = 0.;
                            self.hit = None;
                            self.anchor = None;
                        }
                    });
                });
                ui.label(
                    RichText::new(entry.map_or(
                        "Gmsh binary Hex8 / original node and element IDs",
                        |x| {
                            x.note
                        },
                    ))
                    .size(13.)
                    .color(MUTED),
                );
            });
        TopBottomPanel::bottom("status")
            .frame(Frame::new().fill(Color32::WHITE).inner_margin(Margin::symmetric(14, 10)))
            .show(ctx, |ui| {
                if self.model.animated() {
                    ui.horizontal(|ui| {
                        if ui
                            .button(if self.play {
                                "Pause"
                            } else {
                                "Play"
                            })
                            .clicked()
                        {
                            self.play = !self.play;
                        }
                        let mut t = self.model.time;
                        ui.spacing_mut().slider_width = (ui.available_width() - 210.).max(64.);
                        if ui.add(Slider::new(&mut t, 0.0..=1.0).show_value(false)).changed() {
                            self.play = false;
                            self.hit = None;
                            self.hover = None;
                            self.anchor = None;
                            self.mark_motion(ctx);
                            self.model.seek(t);
                        }
                        ui.monospace(format!("{:.1} s", t * 8.));
                        ui.add(DragValue::new(&mut self.speed).range(0.1..=5.).speed(0.1).suffix("x"));
                    });
                    ui.separator();
                }
                // Changing the FPS text must never resize the viewport and trigger another draw.
                ui.horizontal(|ui| {
                    ui.set_min_height(22.);
                    let metric = if self.model.cells > 0 {
                        format!("{} Hex8", self.model.cells)
                    } else {
                        format!("{} triangles", self.tiles[0].port.upload.triangles)
                    };
                    ui.label(RichText::new(metric).strong().color(TEAL));
                    ui.separator();
                    let idle_in = self.cadence.idle_in(now_ms);
                    if idle_in > 0. {
                        ctx.request_repaint_after(Duration::from_secs_f64(idle_in / 1000.));
                    }
                    ui.add_sized([92., 22.], Label::new(RichText::new(self.cadence.label(now_ms)).monospace()).truncate())
                        .on_hover_text("Scene frames per second over the last half second. Linked panels count once.");
                    ui.separator();
                    let cost = format!("{:.2} ms CPU submit (last)", self.submit_ms);
                    ui.add_sized([194., 22.], Label::new(RichText::new(cost).monospace()).truncate())
                        .on_hover_text("CPU time submitting the latest scene frame across changed panels. Use --profile for GPU pass times.");
                    if ui.available_width() > 510. {
                        ui.separator();
                        ui.small("Drag to orbit   /   Right drag to pan   /   Scroll to zoom   /   F to fit");
                    }
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        let adapter = RichText::new(&self.host.adapter).size(11.).color(MUTED);
                        ui.add(Label::new(adapter).truncate());
                    });
                });
            });
        CentralPanel::default().frame(Frame::new().fill(Color32::from_rgb(194, 206, 220))).show(
            ctx,
            |ui| {
                let r = ui.max_rect();
                let mut rects = Vec::new();
                if self.compare {
                    for i in 0..4 {
                        let extent = r.size() * 0.5;
                        let origin = r.min + extent * vec2((i % 2) as f32, (i / 2) as f32);
                        rects.push(Rect::from_min_size(origin, extent).shrink(1.));
                    }
                } else {
                    rects.push(r);
                }
                let mut inside = false;
                for (index, &rect) in rects.iter().enumerate() {
                    let response = ui.interact(rect, ui.id().with(index), Sense::click_and_drag());
                    if response.hovered() || response.dragged() || response.drag_stopped() {
                        self.interact(ui, &response, index);
                        inside = true;
                    }
                }
                if !inside {
                    self.hover = None;
                    self.drag_start = None;
                }
                let remaining = self.settle_at - ctx.input(|input| {
                    input.time
                });
                if remaining > 0. {
                    ctx.request_repaint_after(std::time::Duration::from_secs_f64(remaining));
                }
                let moving = (self.model.animated() && self.play) || remaining > 0.;
                let pixels = rects[0].size() * ctx.pixels_per_point();
                let previous_aa = self.model.view.aa;
                self.model.prepare_frame(
                    [pixels.x.round() as u32, pixels.y.round() as u32],
                    moving,
                );
                if previous_aa != self.model.view.aa {
                    ctx.request_repaint();
                }
                let mut elapsed = None;
                for (index, &rect) in rects.iter().enumerate() {
                    if let Some(cost) = self.tile(ui, rect, index) {
                        *elapsed.get_or_insert(Duration::ZERO) += cost;
                    }
                }
                if let Some(total) = elapsed {
                    self.submit_ms = total.as_secs_f64() * 1000.;
                    self.cadence.record(now_ms);
                    // The status bar and graph were drawn before the new frame.
                    // The follow-up paint reuses the viewport textures.
                    ctx.request_repaint();
                }
            },
        );
    }
}

impl eframe::App for Studio {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.show(ctx);
        if self.window_test {
            if ctx.cumulative_pass_nr() >= 4 {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
            ctx.request_repaint();
        }
    }
}

pub fn open(id: String, model: Model, compare: bool) -> Result<()> {
    let options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_inner_size([1440., 920.])
            .with_min_inner_size([1024., 680.]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    eframe::run_native(
        "Prism  /  Athena",
        options,
        Box::new(move |cc| {
            let state = cc.wgpu_render_state.as_ref().context("wgpu required")?;
            let host = Host {
                device: state.device.clone(),
                queue: state.queue.clone(),
                painter: state.renderer.clone(),
                adapter: state.adapter.get_info().name,
            };
            Ok(Box::new(Studio::new(host, &id, model, compare)))
        }),
    )
    .map_err(|err| {
        anyhow::anyhow!("{err}")
    })
}

#[cfg(test)]
mod redraw_tests {
    use super::*;
    use athena_prism::capture::Headless;

    #[test]
    #[ignore = "requires a wgpu adapter"]
    fn status_repaints_do_not_keep_rendering() -> Result<()> {
        let gpu = pollster::block_on(Headless::open())?;
        let painter = egui_wgpu::Renderer::new(
            &gpu.device,
            wgpu::TextureFormat::Rgba8Unorm,
            None,
            1,
            false,
        );
        let host = Host {
            device: gpu.device.clone(),
            queue: gpu.queue.clone(),
            painter: Arc::new(RwLock::new(painter)),
            adapter: gpu.info.name.clone(),
        };
        let mut studio = Studio::new(host, "coupling", demo::build("coupling")?, false);
        let context = egui::Context::default();
        let paint = |studio: &mut Studio, time| {
            let input = egui::RawInput {
                time: Some(time),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1100., 700.))),
                ..Default::default()
            };
            let _ = context.run(input, |ctx| {
                studio.show(ctx);
            });
        };
        for time in [0., 0.02, 0.04, 0.55, 1., 2.] {
            paint(&mut studio, time);
        }
        assert!(studio.error.is_empty());
        assert!(studio.tiles[0].texture.is_some());
        assert_eq!(studio.cadence.label(2000.), "Idle · 0 FPS");
        studio.model.view.exposure = 1.4;
        paint(&mut studio, 2.1);
        assert!(studio.cadence.idle_in(2100.) > 0.);
        paint(&mut studio, 3.);
        assert_eq!(studio.cadence.label(3000.), "Idle · 0 FPS");
        Ok(())
    }

    #[test]
    #[ignore = "requires a wgpu adapter"]
    fn studio_reuses_static_textures_and_invalidates_on_edits() -> Result<()> {
        let gpu = pollster::block_on(Headless::open())?;
        let renderer = Renderer::new(&gpu.device, &gpu.queue);
        let mut tile = Tile::default();
        let mut model = demo::build("coupling")?;
        let size = [320, 240];
        model.prepare_frame(size, false);
        let submit = |tile: &mut Tile, model: &Model, size| {
            tile.submit(&renderer, &model.scene, &model.view, size)
        };
        assert!(submit(&mut tile, &model, size)?.is_some());
        for _ in 0..10 {
            model.prepare_frame(size, false);
            assert!(submit(&mut tile, &model, size)?.is_none());
        }
        model.view.camera.azimuth += 0.1;
        model.prepare_frame(size, true);
        assert!(submit(&mut tile, &model, size)?.is_some());
        model.prepare_frame(size, false);
        assert!(submit(&mut tile, &model, size)?.is_some());
        let draw = model.scene.draws()[0];
        model.view.selection = Some(draw.id);
        assert!(submit(&mut tile, &model, size)?.is_some());
        let snapshot = model.scene.clone();
        model.scene.node_mut(draw.id).visible = false;
        assert!(submit(&mut tile, &model, size)?.is_some());
        model.scene = snapshot;
        assert!(submit(&mut tile, &model, size)?.is_some());
        let mesh = model.scene.mesh_mut(draw.mesh);
        let mut vertex = mesh.vertices()[0];
        vertex.color = [100, 70, 40, 255];
        mesh.patch(0, &[vertex])?;
        assert!(submit(&mut tile, &model, size)?.is_some());
        assert!(submit(&mut tile, &model, [322, 240])?.is_some());
        assert!(submit(&mut tile, &model, [322, 240])?.is_none());
        Ok(())
    }
}
