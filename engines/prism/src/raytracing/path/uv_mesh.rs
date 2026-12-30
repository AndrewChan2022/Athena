//! CPU geometry preparation before BLAS construction.
use crate::{Mesh, Vertex};
use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3};
use image::GrayImage;
use std::{collections::HashMap, path::Path};

pub struct UvMesh {
    pub mesh: Mesh,
    pub uv: Vec<[f32; 2]>,
}

fn lookup<T: Copy>(values: &[T], token: &str) -> Result<T> {
    let raw: i64 = token.parse()?;
    let index = if raw < 0 {
        values.len() as i64 + raw
    } else {
        raw - 1
    };
    values.get(usize::try_from(index)?).copied().context("OBJ index outside list")
}

fn vector(tokens: &mut std::str::SplitWhitespace<'_>) -> Result<Vec3> {
    let x = tokens.next().context("missing x")?.parse()?;
    let y = tokens.next().context("missing y")?.parse()?;
    let z = tokens.next().context("missing z")?.parse()?;
    let value = Vec3::new(x, y, z);
    ensure!(value.is_finite(), "non-finite OBJ vector");
    Ok(value)
}

impl UvMesh {
    /// Load OBJ face-corner UVs and optional normals. OBJ V increases
    /// upwards, whereas texture row zero is at the top in Prism.
    pub fn load_obj(path: &Path) -> Result<Self> {
        Self::from_obj(&std::fs::read_to_string(path)?)
    }

    pub fn from_obj(text: &str) -> Result<Self> {
        let mut positions = Vec::new();
        let mut coordinates = Vec::new();
        let mut normals = Vec::new();
        let mut vertices = Vec::new();
        let mut uv = Vec::new();
        for line in text.lines() {
            let mut tokens = line.split('#').next().unwrap_or_default().split_whitespace();
            match tokens.next() {
                Some("v") => {
                    positions.push(vector(&mut tokens)?);
                }
                Some("vn") => {
                    normals.push(vector(&mut tokens)?.try_normalize().context("zero OBJ normal")?);
                }
                Some("vt") => {
                    let u: f32 = tokens.next().context("missing u")?.parse()?;
                    let v: f32 = tokens.next().context("missing v")?.parse()?;
                    ensure!(u.is_finite() && v.is_finite(), "non-finite OBJ UV");
                    coordinates.push([u, 1. - v]);
                }
                Some("f") => {
                    let mut face = Vec::new();
                    for token in tokens {
                        let mut parts = token.split('/');
                        let p = lookup(&positions, parts.next().context("missing vertex")?)?;
                        let t = lookup(&coordinates, parts.next().context("missing face UV")?)?;
                        let n = match parts.next() {
                            Some(key) => Some(lookup(&normals, key)?),
                            None => None,
                        };
                        face.push((p, t, n));
                    }
                    ensure!(face.len() >= 3, "incomplete OBJ face");
                    let mut area = Vec3::ZERO;
                    for i in 1..face.len() - 1 {
                        area += (face[i].0 - face[0].0).cross(face[i + 1].0 - face[0].0);
                    }
                    let normal = area.try_normalize().context("degenerate OBJ face")?;
                    let axis = normal.abs().max_position();
                    let mut polygon = Vec::new();
                    for &(p, _, _) in &face {
                        polygon.push(f64::from(p[(axis + 1) % 3]));
                        polygon.push(f64::from(p[(axis + 2) % 3]));
                    }
                    let indices = earcutr::earcut(&polygon, &[], 2)?;
                    ensure!(indices.len() == (face.len() - 2) * 3, "invalid OBJ polygon");
                    for tri in indices.as_chunks::<3>().0 {
                        let mut ids = *tri;
                        let a = face[ids[0]].0;
                        let b = face[ids[1]].0;
                        let c = face[ids[2]].0;
                        if (b - a).cross(c - a).dot(normal) < 0. {
                            ids.swap(1, 2);
                        }
                        for i in ids {
                            let (p, t, n) = face[i];
                            vertices.push(Vertex::new(p, n.unwrap_or(normal)));
                            uv.push(t);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(Self {
            mesh: Mesh::new(vertices)?,
            uv,
        })
    }

    /// Uniform dyadic subdivision. Equal shared-edge inputs give bitwise
    /// equal endpoints. Height and normals should be continuous at seams.
    pub fn displace(&self, height: &GrayImage, levels: u32, scale: f32, zero: f32) -> Result<Self> {
        ensure!(levels <= 10 && scale.is_finite() && zero.is_finite(), "invalid displacement");
        ensure!(height.width() > 0 && height.height() > 0, "empty height map");
        let vertices = self.mesh.vertices();
        ensure!(vertices.len() == self.uv.len(), "missing corner UV");
        let count = vertices.len().checked_mul(4usize.pow(levels)).context("subdivision overflow")?;
        ensure!(count <= 6_000_000, "displaced mesh exceeds two million triangles");
        let mut output = Vec::with_capacity(count);
        let mut uv = Vec::with_capacity(count);
        for (tri, coords) in vertices.as_chunks::<3>().0.iter().zip(self.uv.as_chunks::<3>().0) {
            let mut stack = vec![(*tri, *coords, levels)];
            while let Some(([a, b, c], [u, v, w], level)) = stack.pop() {
                if level != 0 {
                    let (ab, i) = midpoint(a, b, u, v);
                    let (bc, j) = midpoint(b, c, v, w);
                    let (ca, k) = midpoint(c, a, w, u);
                    stack.push(([a, ab, ca], [u, i, k], level - 1));
                    stack.push(([ab, b, bc], [i, v, j], level - 1));
                    stack.push(([ca, bc, c], [k, j, w], level - 1));
                    stack.push(([ab, bc, ca], [i, j, k], level - 1));
                    continue;
                }
                for (mut corner, t) in [(a, u), (b, v), (c, w)] {
                    let dir = Vec3::from(corner.normal)
                        .try_normalize()
                        .context("undefined displacement normal")?;
                    let delta = scale * (sample_height(height, Vec2::from(t))? - zero);
                    corner.position = (Vec3::from(corner.position) + dir * delta).to_array();
                    output.push(corner);
                    uv.push(t);
                }
            }
        }
        // Smooth across duplicated corners while preserving authored hard edges.
        let mut normals = HashMap::new();
        for [a, b, c] in output.as_chunks::<3>().0 {
            let p = Vec3::from(a.position);
            let area = (Vec3::from(b.position) - p).cross(Vec3::from(c.position) - p);
            ensure!(area.is_finite() && area.length_squared() > 0., "collapsed displacement triangle");
            for v in [a, b, c] {
                *normals.entry(key(v)).or_insert(Vec3::ZERO) += area;
            }
        }
        for v in &mut output {
            v.normal =
                normals[&key(v)].try_normalize().context("folded displacement surface")?.to_array();
        }
        Ok(Self {
            mesh: Mesh::new(output)?,
            uv,
        })
    }
}

fn key(v: &Vertex) -> ([u32; 3], [u32; 3]) {
    (v.position.map(f32::to_bits), v.normal.map(f32::to_bits))
}

fn midpoint(mut a: Vertex, b: Vertex, u: [f32; 2], v: [f32; 2]) -> (Vertex, [f32; 2]) {
    a.position = ((Vec3::from(a.position) + Vec3::from(b.position)) * 0.5).to_array();
    a.normal = ((Vec3::from(a.normal) + Vec3::from(b.normal)) * 0.5).to_array();
    a.value = (a.value + b.value) * 0.5;
    for (channel, other) in a.color.iter_mut().zip(b.color) {
        *channel = channel.midpoint(other);
    }
    (a, ((Vec2::from(u) + Vec2::from(v)) * 0.5).to_array())
}

fn sample_height(image: &GrayImage, uv: Vec2) -> Result<f32> {
    ensure!(uv.is_finite(), "non-finite displacement UV");
    let size = Vec2::new(image.width() as f32, image.height() as f32);
    let p = uv.fract_gl() * size - 0.5;
    let f = p.fract_gl();
    let fetch = |x: i32, y: i32| {
        let i = (p.x.floor() as i32 + x).rem_euclid(image.width() as i32);
        let j = (p.y.floor() as i32 + y).rem_euclid(image.height() as i32);
        f32::from(image.get_pixel(i as u32, j as u32)[0]) / 255.
    };
    let top = fetch(0, 0) * (1. - f.x) + fetch(1, 0) * f.x;
    let bottom = fetch(0, 1) * (1. - f.x) + fetch(1, 1) * f.x;
    Ok(top * (1. - f.y) + bottom * f.y)
}
