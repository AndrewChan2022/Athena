//! Assign shared optical finishes to Morning meshes and animated sample slots.
use athena::materials::assets;
pub(super) use athena::materials::{Finish, candle_wax};
mod board;
mod wax;
pub(super) use wax::{candle, pool};
#[cfg(test)]
mod tests;

use super::{Production, bridge::Role};
use anyhow::Result;
pub(super) use board::Board;
use glam::Vec4;
use athena_prism::{
    NodeId,
    raytracing::path::{PathTracer, ResidentSample},
};
use std::path::{Path, PathBuf};

pub(super) fn primitive(paint: Vec4, shot: u32) -> Option<Finish> {
    use crate::scene::{EGG, METAL, PAINT, WOOD};
    match paint.w {
        EGG => Some(Finish::Egg),
        WOOD => Some(Finish::Wood),
        METAL => Some(Finish::Metal),
        PAINT if paint == crate::shots::CERAMIC || shot == 1 => Some(Finish::Ceramic),
        _ => None,
    }
}

impl Production {
    fn finish(&self, id: NodeId, name: &str) -> Option<Finish> {
        match self {
            Self::TeaLight(_) => None,
            Self::Materials(board) => board.finishes.get(&id).copied(),
            Self::Liquid(_) => match name {
                "stoneware" | "handle" => Some(Finish::Ceramic),
                "egg" => Some(Finish::Egg),
                _ => None,
            },
            Self::Standard {
                stage,
                ..
            } => match stage.bindings.get(&id) {
                Some(Role::Finish(finish)) => Some(*finish),
                _ => None,
            },
        }
    }
}

pub(super) struct Library {
    mapped: std::collections::BTreeSet<NodeId>,
}

impl Library {
    pub(super) fn upload(
        root: &Path,
        production: &Production,
        first: &ResidentSample,
        tracer: &mut PathTracer,
    ) -> Result<Self> {
        let mut atlas = assets::Atlas::new(root);
        let mut mapped = std::collections::BTreeSet::new();
        let scene = &first.sample.scene;
        for draw in scene.draws() {
            let name = &scene.node(draw.id).name;
            let Some(finish) = production.finish(draw.id, name) else {
                continue;
            };
            let streamed = first.meshes.iter().any(|mesh| {
                mesh.node == draw.id
            });
            // The wax deformation keeps the exact prototype corner order.
            if name == "fracture" || name == "lacquer" || (streamed && name != "beeswax") {
                continue;
            }
            let imported = match production {
                Production::Materials(board) => board.coordinates.get(&draw.id),
                _ => None,
            };
            let mesh = &scene.meshes()[draw.mesh.index()];
            let uv = match imported {
                Some(values) => values.clone(),
                // Each fragment keeps its UVs in the intact object's frame.
                None if name == "forged steel" || name == "inlay" => {
                    assets::project_range(mesh, -0.55, 0.55)
                }
                None if name == "shell exterior" => assets::project_range(mesh, -0.49, 0.49),
                None => assets::project(mesh),
            };
            atlas.bind(draw.id, finish, uv)?;
            mapped.insert(draw.id);
        }
        if !mapped.is_empty() {
            tracer.set_textures(&atlas.set)?;
        }
        Ok(Self {
            mapped,
        })
    }

    pub(super) fn apply(&self, production: &Production, sample: &mut ResidentSample) {
        let scene = &mut sample.sample.scene;
        let lighting = &mut sample.sample.lighting;
        for draw in scene.draws() {
            let Some(finish) = production.finish(draw.id, &scene.node(draw.id).name) else {
                continue;
            };
            let (mut paint, optics) = finish.surface(draw.material, self.mapped.contains(&draw.id));
            if let Production::Standard { stage, .. } = production
                && stage.morning
            {
                match scene.node(draw.id).name.as_str() {
                    "inlay" => paint.roughness = 0.195,
                    "forged steel" => paint.roughness = 0.235,
                    "porcelain egg cup" | "celadon bowl" => paint.roughness = 0.22,
                    _ => {}
                }
            }
            scene.node_mut(draw.id).material = paint;
            if finish != Finish::Wax || !lighting.materials.contains_key(&draw.id) {
                lighting.materials.insert(draw.id, optics);
            }
        }
    }
}

pub(super) fn directory(study: bool) -> Option<PathBuf> {
    match std::env::var_os("PRISM_MATERIALS") {
        Some(path) if path == "off" => None,
        Some(path) => Some(path.into()),
        None if study => Some(bundled()),
        None => None,
    }
}

pub(super) fn bundled() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/studio")
}
