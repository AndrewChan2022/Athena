use super::{cad, cae};
#[cfg(not(target_arch = "wasm32"))]
use super::catalog;
use anyhow::{Context, Result};
use glam::{DMat4, DVec3};
use crate::{Camera, Mode, NodeId, Scene, View, animation::ease, geometry::hex::Volume};
use std::{f64::consts::TAU, path::Path};

pub enum Motion {
    Static,
    Turn(Vec<(NodeId, f64)>),
    Lift(Vec<(NodeId, f64)>),
    Reveal(Vec<NodeId>),
}

pub struct Model {
    pub scene: Scene,
    pub view: View,
    pub quality: crate::QualityPreset,
    pub motion: Motion,
    pub cells: usize,
    pub legend: &'static str,
    pub time: f64,
    initial: Scene,
    lanes: Vec<Scene>,
}

impl Model {
    pub fn new(scene: Scene) -> Self {
        let view = View::new(Camera::fit(scene.bounds()));
        Self {
            initial: scene.clone(),
            scene,
            view,
            quality: crate::QualityPreset::default(),
            motion: Motion::Static,
            cells: 0,
            legend: "Field",
            time: 0.,
            lanes: Vec::new(),
        }
    }

    pub fn prepare_frame(&mut self, size: [u32; 2], moving: bool) {
        if !moving && self.view.mode != Mode::Scalar {
            self.scene.refine_curves(self.view.camera, size, self.quality.tolerance());
        }
        self.view.aa = self.quality.for_scene(&self.scene, &self.view, size, moving);
    }

    pub fn animated(&self) -> bool {
        !matches!(self.motion, Motion::Static)
    }

    pub fn lane(&self, index: usize) -> &Scene {
        if index == 0 || self.lanes.is_empty() {
            return &self.scene;
        }
        &self.lanes[index - 1]
    }

    pub fn seek(&mut self, time: f64) {
        self.time = time.clamp(0., 1.);
        let t = self.time;
        match &self.motion {
            Motion::Static => {}
            Motion::Lift(parts) => {
                let factor = ease(1. - (2. * t - 1.).abs());
                for &(id, amount) in parts {
                    self.scene.node_mut(id).local =
                        DMat4::from_translation(DVec3::Z * (factor * amount))
                            * self.initial.node(id).local;
                }
            }
            Motion::Turn(parts) => {
                for &(id, rate) in parts {
                    self.scene.node_mut(id).local =
                        self.initial.node(id).local * DMat4::from_rotation_z(TAU * t * rate);
                }
            }
            Motion::Reveal(ids) => {
                self.lanes.resize_with(3, || {
                    self.initial.clone()
                });
                let scenes = std::iter::once(&mut self.scene).chain(self.lanes.iter_mut());
                for (lane, scene) in scenes.enumerate() {
                    let elapsed = t * [1., 1.22, 1.49, 1.09][lane];
                    for (i, &id) in ids.iter().enumerate() {
                        let rank = match lane {
                            1 => ids.len() - 1 - i,
                            2 => 2 * i.min(ids.len() - 1 - i),
                            3 => i / 2 + (i % 2) * ids.len().div_ceil(2),
                            _ => i,
                        };
                        let progress = elapsed * ids.len() as f64 - rank as f64;
                        let n = scene.node_mut(id);
                        n.visible = progress > 0.;
                        n.local = DMat4::from_translation(DVec3::Z * 0.6 * (1. - ease(progress)))
                            * self.initial.node(id).local;
                    }
                }
            }
        }
    }
}

pub fn load(path: &Path, id: &str) -> Result<Model> {
    let bytes = std::fs::read(path).with_context(|| {
        format!("reading {}", path.display())
    })?;
    let volume = Volume::read(&bytes)?;
    let mut model = cae::volume_model(&volume, id, id == "saddle")?;
    if id == "saddle" {
        model.view.camera.elevation = 0.98;
        model.view.camera.azimuth = -1.30;
        model.view.edges = 0.21;
    }
    if id == "hub" {
        model.view.mode = Mode::Studio;
        model.view.camera.zoom = 1.12;
        model.view.camera.target.z -= 2.0;
        model.view.camera.azimuth = -0.78;
        model.view.edges = 0.31;
    }
    if id == "ligament" {
        model.view.field.range = [0.70, 1.];
        model.view.camera.elevation = 1.05;
    }
    Ok(model)
}

pub fn build(id: &str) -> Result<Model> {
    let model = match id {
        "coupling" => cad::coupling(false),
        "contours" => {
            let mut m = cad::coupling(false);
            m.view.edges = 0.62;
            m
        }
        "grid" => {
            let mut m = cae::annulus(false)?;
            m.view.camera.azimuth = -0.48;
            m.view.camera.elevation = 0.43;
            m.view.edges = 0.36;
            m
        }
        "explode" => cad::coupling(true),
        "gears" | "shadow" => cad::gears(id == "shadow"),
        "bearing" | "ghost" => cad::bearing(id == "ghost"),
        "section" => cad::section(0.082)?,
        "materials" => cad::materials(),
        "beam" | "bands" => cae::beam(id == "bands")?,
        "annulus" | "sequence" => cae::annulus(id == "sequence")?,
        "vortex" => cae::arrows(),
        "matcap" | "normals" => {
            let mut m = cad::coupling(false);
            m.view.mode = if id == "matcap" {
                Mode::MatCap
            } else {
                Mode::Normals
            };
            m
        }
        #[cfg(target_arch = "wasm32")]
        _ => anyhow::bail!("unknown procedural example"),
        #[cfg(not(target_arch = "wasm32"))]
        _ => {
            let source = catalog::find(id)
                .and_then(|entry| {
                    entry.source()
                })
                .context("unknown scene")?;
            load(&source, id)?
        }
    };
    Ok(model)
}
