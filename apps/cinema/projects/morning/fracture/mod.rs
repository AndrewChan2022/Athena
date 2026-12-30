//! Persistent rigid meshes for the two fracture shots. The original motion
//! cache still supplies the camera, handle, failure event and light tracks.
mod hammer;
mod motion;
mod shell;
#[cfg(test)]
mod tests;

use super::{bridge::Role, cache::Sample, materials::Finish};
use anyhow::Result;
use glam::{DMat4, DVec3};
use athena_prism::{Material, NodeId, Scene, Vertex, geometry::Surface};
use athena::Bridge;
use std::collections::BTreeMap;

struct Builder<'a> {
    bridge: &'a mut Bridge,
    bindings: &'a mut BTreeMap<NodeId, Role>,
}

impl Builder<'_> {
    fn add(&mut self, name: &str, geometry: Surface, paint: Material, finish: Option<Finish>) -> NodeId {
        let node = self.bridge.add_static(name, geometry.finish(), DMat4::IDENTITY, paint);
        if let Some(finish) = finish {
            self.bindings.insert(node, Role::Finish(finish));
        }
        node
    }
}

pub(super) enum Study {
    Hammer(hammer::Head),
    Dawn(shell::Egg),
}

impl Study {
    pub(super) fn new(shot: u32, bridge: &mut Bridge, bindings: &mut BTreeMap<NodeId, Role>) -> Self {
        let mut builder = Builder {
            bridge,
            bindings,
        };
        match shot {
            2 => Self::Hammer(hammer::Head::build(&mut builder)),
            7 => Self::Dawn(shell::Egg::build(&mut builder)),
            _ => unreachable!(),
        }
    }

    pub(super) fn pose(&self, scene: &mut Scene, sample: &Sample, floor: f64) -> Result<()> {
        match self {
            Self::Hammer(head) => head.pose(scene, sample)?,
            Self::Dawn(shell) => shell.pose(scene, sample.camera.seconds.into(), floor),
        }
        Ok(())
    }
}

fn flat(surface: &mut Surface, [a, b, c]: [DVec3; 3]) {
    let n = (b - a).cross(c - a).normalize().as_vec3();
    surface.triangle([a, b, c].map(|p| {
        Vertex::new(p.as_vec3(), n)
    }), [false; 3]);
}
