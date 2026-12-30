//! Picking operates on current CPU geometry without a GPU readback.
use crate::{Mode, NodeId, Scene, View};
use glam::{DVec2, DVec3, Vec3};
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug)]
pub struct Hit {
    pub object: NodeId,
    pub triangle: usize,
    pub element: u32,
    pub nearest_vertex: usize,
    pub nearest_point: u32,
    pub edge: [usize; 2],
    pub position: DVec3,
    pub value: f32,
}

impl Scene {
    pub fn pick(&self, view: &View, pixel: DVec2, size: DVec2, include_ghosts: bool) -> Option<Hit> {
        let (eye, ray) = view.camera.ray(pixel, size);
        let mut hit = None;
        let mut best = f64::INFINITY;
        for d in self.draws() {
            if !include_ghosts && d.material.opacity < 1. {
                continue;
            }
            let inverse = d.transform.inverse();
            let o = inverse.transform_point3(eye);
            let dir = inverse.transform_vector3(ray);
            let mesh = &self.meshes()[d.mesh.index()];
            let bounds = mesh.bounds();
            let inv = dir.recip();
            let near = (bounds.min - o) * inv;
            let far = (bounds.max - o) * inv;
            if near.min(far).max_element() > near.max(far).min_element().min(best) {
                continue;
            }
            for (i, v) in mesh.vertices().as_chunks::<3>().0.iter().enumerate() {
                let [a, b, c] = [0, 1, 2].map(|k| {
                    Vec3::from(v[k].position).as_dvec3()
                });
                let e = b - a;
                let f = c - a;
                let h = dir.cross(f);
                let det = e.dot(h);
                if det.abs() < 1e-14 * e.length() * h.length() || det == 0. {
                    continue;
                }
                let s = o - a;
                let u = s.dot(h) / det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e);
                let w = dir.dot(q) / det;
                let t = f.dot(q) / det;
                if w < 0. || u + w > 1. || t < 0. || t >= best {
                    continue;
                }
                let bary = [1. - u - w, u, w];
                let value = (0..3)
                    .map(|k| {
                        v[k].value * bary[k] as f32
                    })
                    .sum::<f32>();
                if view.mode == Mode::Scalar && value > view.field.threshold {
                    continue;
                }
                let position = eye + t * ray;
                let corners = [a, b, c].map(|p| {
                    d.transform.transform_point3(p)
                });
                let mut vertex = 0;
                let mut edge = 0;
                let mut distance = f64::INFINITY;
                for k in 0..3 {
                    if corners[k].distance(position) < corners[vertex].distance(position) {
                        vertex = k;
                    }
                    let x = corners[(k + 1) % 3];
                    let y = corners[(k + 2) % 3];
                    let segment = y - x;
                    let alpha = ((position - x).dot(segment) / segment.length_squared()).clamp(0., 1.);
                    let gap = x.lerp(y, alpha).distance(position);
                    if gap < distance && v[(k + 1) % 3].edge[k] == 0. {
                        distance = gap;
                        edge = k;
                    }
                }
                best = t;
                hit = Some(Hit {
                    object: d.id,
                    triangle: i,
                    element: v[0].element,
                    nearest_vertex: 3 * i + vertex,
                    nearest_point: v[vertex].point,
                    edge: [3 * i + (edge + 1) % 3, 3 * i + (edge + 2) % 3],
                    position,
                    value,
                });
            }
        }
        hit
    }

    /// Through-selection by projected object center. A rectangle is a four-point polygon.
    pub fn lasso(&self, view: &View, polygon: &[DVec2], size: DVec2) -> BTreeSet<NodeId> {
        let mut picked = BTreeSet::new();
        for d in self.draws() {
            let center = self.meshes()[d.mesh.index()].bounds().center();
            let p = view.camera.project(d.transform.transform_point3(center), size);
            let mut inside = false;
            for i in 0..polygon.len() {
                let a = polygon[i];
                let b = polygon[(i + 1) % polygon.len()];
                if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) {
                    inside = !inside;
                }
            }
            if inside {
                picked.insert(d.id);
            }
        }
        picked
    }
}
