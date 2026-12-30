//! Gmsh 2.2 binary Hex8 import. Locations stay in f64 until rebased around the part.
use super::Surface;
use crate::{Mesh, Vertex};
use anyhow::{Context, Result, ensure};
use glam::{DVec3, Vec3};
use std::collections::HashMap;
use std::io::{BufRead, Cursor, Read};

pub const FACES: [[usize; 4]; 6] =
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]];

#[derive(Clone, Debug)]
pub struct Cell {
    pub id: u32,
    pub group: u32,
    pub nodes: [u32; 8],
}

pub struct Volume {
    pub points: Vec<DVec3>,
    pub labels: Vec<u32>,
    pub cells: Vec<Cell>,
}

fn number(r: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut bytes = [0; 4];
    r.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn line(r: &mut Cursor<&[u8]>) -> Result<String> {
    let mut s = String::new();
    ensure!(r.read_line(&mut s)? > 0, "unexpected end of MSH");
    Ok(s.trim().to_string())
}

#[derive(Clone, Copy)]
pub enum Attribute {
    Corner,
    Height,
    Region,
}

impl Volume {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        let mut r = Cursor::new(bytes);
        ensure!(
            line(&mut r)? == "$MeshFormat" && line(&mut r)? == "2.2 1 8" && number(&mut r)? == 1,
            "expected little-endian binary MSH 2.2 with f64 coordinates"
        );
        while line(&mut r)? != "$Nodes" {
            // Skip the format trailer and optional physical names.
        }
        let count = line(&mut r)?.parse::<usize>()?;
        ensure!(count > 0 && count <= bytes.len() / 28, "bad node count");
        let mut ids = HashMap::with_capacity(count);
        let mut labels = Vec::with_capacity(count);
        let mut points = Vec::with_capacity(count);
        for i in 0..count {
            let id = number(&mut r)?;
            ensure!(id > 0 && ids.insert(id, i as u32).is_none(), "invalid or duplicate node ID");
            let mut data = [0; 24];
            r.read_exact(&mut data)?;
            let p = DVec3::from_array(std::array::from_fn(|j| {
                f64::from_le_bytes(data[j * 8..j * 8 + 8].try_into().unwrap())
            }));
            ensure!(p.is_finite(), "nonfinite coordinates");
            points.push(p);
            labels.push(id);
        }
        while line(&mut r)? != "$Elements" {
            // Skip the node section trailer.
        }
        let total = line(&mut r)?.parse::<usize>()?;
        ensure!(total > 0 && total <= bytes.len() / 36, "bad element count");
        let mut labels_seen = std::collections::HashSet::with_capacity(total);
        let mut cells = Vec::with_capacity(total);
        while cells.len() < total {
            ensure!(number(&mut r)? == 5, "only pure Hex8 exports are supported");
            let n = number(&mut r)? as usize;
            let tags = number(&mut r)?;
            ensure!(n > 0 && n <= total - cells.len() && tags < 128, "invalid MSH block");
            for _ in 0..n {
                let id = number(&mut r)?;
                ensure!(id > 0 && labels_seen.insert(id), "invalid or duplicate element ID");
                let mut group = 0;
                for i in 0..tags {
                    let tag = number(&mut r)?;
                    if i == 0 {
                        group = tag;
                    }
                }
                let mut nodes = [0; 8];
                for node in &mut nodes {
                    *node = *ids.get(&number(&mut r)?).context("unknown node")?;
                }
                cells.push(Cell {
                    id,
                    group,
                    nodes,
                });
            }
        }
        ensure!(line(&mut r)?.is_empty() && line(&mut r)? == "$EndElements", "missing end marker");
        Ok(Self {
            points,
            labels,
            cells,
        })
    }

    pub fn corners(&self, cell: &Cell) -> [DVec3; 8] {
        cell.nodes.map(|i| {
            self.points[i as usize]
        })
    }

    pub fn min_corner(&self, cell: &Cell) -> f32 {
        let p = self.corners(cell);
        let mut result = 1.0_f64;
        for i in 0..8 {
            let [u, v, w] = [1, 3, 4].map(|mask| {
                (p[i ^ mask] - p[i]).normalize_or_zero()
            });
            let sign = if (i % 2 + i / 4) % 2 == 0 {
                1.
            } else {
                -1.
            };
            result = result.min(sign * u.cross(v).dot(w));
        }
        result as f32
    }

    /// Cancel shared faces after filtering. A section follows original cell boundaries.
    pub fn skin(&self, attribute: Attribute, keep: impl Fn(&Cell) -> bool) -> Result<(DVec3, Mesh)> {
        let mut faces = HashMap::new();
        for (i, c) in self.cells.iter().enumerate() {
            if !keep(c) {
                continue;
            }
            for (j, face) in FACES.iter().enumerate() {
                let mut key = face.map(|k| {
                    c.nodes[k]
                });
                key.sort_unstable();
                match faces.entry(key) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(Some((i, j)));
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        ensure!(e.get().is_some(), "nonmanifold Hex8 face");
                        e.insert(None);
                    }
                }
            }
        }
        let mut exterior: Vec<_> = faces.into_values().flatten().collect();
        exterior.sort_unstable();
        let mut bounds = crate::scene::Bounds::default();
        for &p in &self.points {
            bounds.include(p);
        }
        let origin = bounds.center();
        let mut out = Surface::default();
        let mut last = None;
        let mut quality = 0.;
        for (i, j) in exterior {
            let c = &self.cells[i];
            if last != Some(i) && matches!(attribute, Attribute::Corner) {
                quality = self.min_corner(c);
                last = Some(i);
            }
            let ids = FACES[j].map(|k| {
                c.nodes[k] as usize
            });
            let p = ids.map(|k| {
                (self.points[k] - origin).as_vec3()
            });
            let normal = (p[2] - p[0]).cross(p[3] - p[1]).normalize_or_zero();
            let vertices = std::array::from_fn(|k| {
                let mut v = Vertex::new(p[k], normal);
                v.point = self.labels[ids[k]];
                v.element = c.id;
                v.value = match attribute {
                    Attribute::Corner => quality,
                    Attribute::Height => p[k].z,
                    Attribute::Region => c.group as f32,
                };
                v
            });
            out.quad(vertices);
        }
        Ok((origin, Mesh::new(out.vertices)?))
    }
}

/// Analytic displacement example with a known parametric field.
pub fn beam(nx: u32, ny: u32, nz: u32, bend: f32) -> Volume {
    let mut points = Vec::new();
    let mut cells = Vec::new();
    let index = |i, j, k| {
        i + (nx + 1) * (j + (ny + 1) * k)
    };
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let u = i as f32 / nx as f32;
                let v = j as f32 / ny as f32;
                let w = k as f32 / nz as f32;
                let z = (w - 0.5) * 0.95 + bend * u * u * (3. - u) * 0.5;
                points.push(Vec3::new((u - 0.5) * 4.8, (v - 0.5) * 0.84, z).as_dvec3());
                if i > 0 && j > 0 && k > 0 {
                    let a = index(i - 1, j - 1, k - 1);
                    let b = a + nx + 1;
                    let h = (nx + 1) * (ny + 1);
                    cells.push(Cell {
                        id: cells.len() as u32 + 1,
                        group: i,
                        nodes: [a, a + 1, b + 1, b, a + h, a + 1 + h, b + 1 + h, b + h],
                    });
                }
            }
        }
    }
    Volume {
        labels: (1..=points.len() as u32).collect(),
        points,
        cells,
    }
}
