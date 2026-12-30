//! Read named map sets once, sharing mip chains between equal finishes.
use super::Finish;
use anyhow::{Context, Result};
use glam::Vec3;
use athena_prism::{
    Mesh, NodeId,
    raytracing::path::{MaterialMaps, TextureEncoding, TextureSet},
};
use std::{collections::BTreeMap, path::Path};

pub struct Atlas<'a> {
    root: &'a Path,
    loaded: BTreeMap<Finish, MaterialMaps>,
    pub set: TextureSet,
}

impl<'a> Atlas<'a> {
    pub fn new(root: &'a Path) -> Self {
        Self {
            root,
            loaded: BTreeMap::new(),
            set: TextureSet::default(),
        }
    }

    pub fn bind(&mut self, node: NodeId, finish: Finish, uv: Vec<[f32; 2]>) -> Result<()> {
        let (stem, scale, tint) = match finish {
            Finish::Wood => ("wood", 0.0018, true),
            Finish::Ceramic => ("ceramic", 0.00044, true),
            Finish::Egg => ("egg", 0.00026, true),
            Finish::Metal => ("metal", 0.00011, false),
            Finish::Wax => ("wax", 0.0009, false),
        };
        if let std::collections::btree_map::Entry::Vacant(slot) = self.loaded.entry(finish) {
            let mut load = |key: &str, encoding| {
                let path = self.root.join(format!("{stem}-{key}.png"));
                self.set.load(&path, encoding).with_context(|| {
                    format!("loading {}", path.display())
                })
            };
            let color = if tint {
                Some(load("color", TextureEncoding::Srgb)?)
            } else {
                None
            };
            let maps = MaterialMaps {
                color,
                roughness: Some(load("roughness", TextureEncoding::Linear)?),
                bump: Some((load("height", TextureEncoding::Linear)?, scale)),
                ..Default::default()
            };
            slot.insert(maps);
        }
        self.set.bind(node, uv, self.loaded[&finish])
    }
}

// Object coordinates keep detail attached during rigid transforms. Unwrap
// across the longitude seam locally so a triangle never samples the full tile.
pub fn project(mesh: &Mesh) -> Vec<[f32; 2]> {
    let points = mesh.vertices();
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for v in points {
        lo = lo.min(v.position[2]);
        hi = hi.max(v.position[2]);
    }
    project_range(mesh, lo, hi)
}

pub fn project_range(mesh: &Mesh, lo: f32, hi: f32) -> Vec<[f32; 2]> {
    let points = mesh.vertices();
    let mut result = Vec::with_capacity(points.len());
    let height = (hi - lo).max(1e-6);
    for triangle in points.as_chunks::<3>().0 {
        let positions = triangle.map(|v| {
            Vec3::from(v.position)
        });
        if triangle.iter().all(|v| {
            v.normal[2].abs() > 0.9999
        }) {
            for p in positions {
                result.push([p.x / height, p.y / height]);
            }
            continue;
        }
        // Longitude is undefined at a pole. Ignore these corners while
        // finding the seam, then assign the mean of the valid longitudes.
        let mut u = [0.; 3];
        let mut count = 0;
        let mut sum = 0.;
        let mut anchor = None;
        let pole = positions.map(|p| {
            p.truncate().length_squared() < 1e-12 * height * height
        });
        for (i, p) in positions.iter().enumerate() {
            if !pole[i] {
                let value = p.y.atan2(p.x) / std::f32::consts::TAU + 0.5;
                let origin = *anchor.get_or_insert(value);
                u[i] = value - (value - origin).round();
                sum += u[i];
                count += 1;
            }
        }
        for (i, p) in positions.iter().enumerate() {
            if pole[i] {
                u[i] = sum / count.max(1) as f32;
            }
            result.push([u[i] * 3., (hi - p.z) / height]);
        }
    }
    result
}
