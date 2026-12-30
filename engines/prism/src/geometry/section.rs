//! Local-space plane cut on a closed manifold. Build caps from nested contours.
use super::Surface;
use crate::{Mesh, Vertex};
use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3};
use std::collections::BTreeMap;

type Key = [i64; 3];

pub struct Cut {
    pub body: Mesh,
    pub cap: Option<Mesh>,
}

fn inside(ring: &[Vec2], p: Vec2) -> bool {
    let mut result = false;
    for i in 0..ring.len() {
        let a = ring[i];
        let b = ring[(i + 1) % ring.len()];
        if (a.y > p.y) != (b.y > p.y) && p.x < a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y) {
            result = !result;
        }
    }
    result
}

fn intersection(mut a: Vertex, mut b: Vertex, da: f32, db: f32) -> Vertex {
    let d = da / (da - db);
    a.position = Vec3::from(a.position).lerp(b.position.into(), d).to_array();
    a.edge = Vec3::from(a.edge).lerp(b.edge.into(), d).to_array();
    a.normal = Vec3::from(a.normal).lerp(b.normal.into(), d).normalize_or_zero().to_array();
    a.value += (b.value - a.value) * d;
    for (x, y) in a.color.iter_mut().zip(&mut b.color) {
        *x = (*x as f32 * (1. - d) + *y as f32 * d).round() as u8;
    }
    // A new intersection is not one of the original solver nodes.
    a.point = 0;
    a
}

pub fn clip(mesh: &Mesh, normal: Vec3, offset: f32) -> Result<Cut> {
    ensure!(normal.is_normalized() && offset.is_finite(), "invalid plane");
    let mut body = Surface::default();
    let mut cap = Surface::default();
    let mut links = BTreeMap::<Key, Vec<Key>>::new();
    let mut positions = BTreeMap::new();
    let epsilon = mesh.bounds().radius() as f32 * 2e-6;
    ensure!(epsilon > 0., "degenerate surface");
    let mut segments = Vec::new();
    for tri in mesh.vertices().as_chunks::<3>().0 {
        let distances = [0, 1, 2].map(|i| {
            normal.dot(tri[i].position.into()) - offset
        });
        let count = distances
            .iter()
            .filter(|&&d| {
                d <= 0.
            })
            .count();
        if count == 3 {
            body.vertices.extend_from_slice(tri);
            continue;
        }
        if count == 0 {
            continue;
        }
        let mut polygon = Vec::with_capacity(4);
        let mut cut = Vec::with_capacity(2);
        for i in 0..3 {
            let j = (i + 1) % 3;
            if distances[i] <= 0. {
                polygon.push(tri[i]);
            }
            if (distances[i] <= 0.) != (distances[j] <= 0.) {
                let (a, b) = if distances[i] <= 0. {
                    (i, j)
                } else {
                    (j, i)
                };
                let point = intersection(tri[a], tri[b], distances[a], distances[b]);
                let key = point.position.map(|x| {
                    (x / epsilon).round() as i64
                });
                positions.insert(key, Vec3::from(point.position));
                cut.push(key);
                polygon.push(point);
            }
        }
        if cut[0] != cut[1] {
            segments.push((cut[0], cut[1]));
        }
        for k in 1..polygon.len() - 1 {
            body.vertices.extend([polygon[0], polygon[k], polygon[k + 1]]);
        }
    }
    for (a, b) in segments {
        links.entry(a).or_default().push(b);
        links.entry(b).or_default().push(a);
    }
    let (u, v) = normal.any_orthonormal_pair();
    let mut contours = Vec::new();
    while let Some(&key) = links.keys().next() {
        let mut ring = Vec::new();
        let mut current = key;
        let mut previous = key;
        loop {
            let p = positions[&current];
            ring.push(Vec2::new(u.dot(p), v.dot(p)));
            let neighbors = links.remove(&current).context("open section")?;
            ensure!(neighbors.len() == 2, "section touches a singular edge, move the plane slightly");
            let next = if neighbors[0] == previous {
                neighbors[1]
            } else {
                neighbors[0]
            };
            previous = current;
            current = next;
            if current == key {
                break;
            }
        }
        if ring.len() >= 3 {
            contours.push(ring);
        }
    }
    let depths: Vec<_> = contours
        .iter()
        .enumerate()
        .map(|(i, a)| {
            contours
                .iter()
                .enumerate()
                .filter(|(j, b)| {
                    i != *j && inside(b, a[0])
                })
                .count()
        })
        .collect();
    for (i, outer) in contours.iter().enumerate() {
        if depths[i] % 2 != 0 {
            continue;
        }
        let mut points = outer.clone();
        let mut holes = Vec::new();
        for (j, inner) in contours.iter().enumerate() {
            if depths[j] == depths[i] + 1 && inside(outer, inner[0]) {
                holes.push(points.len());
                points.extend_from_slice(inner);
            }
        }
        let xy: Vec<_> = points
            .iter()
            .flat_map(|p| {
                [p.x as f64, p.y as f64]
            })
            .collect();
        for tri in earcutr::earcut(&xy, &holes, 2)?.as_chunks::<3>().0 {
            let mut verts = [0, 1, 2].map(|k| {
                let p = points[tri[k]];
                Vertex::new(u * p.x + v * p.y + normal * offset, normal)
            });
            let [a, b, c] = verts.map(|e| {
                Vec3::from(e.position)
            });
            if (b - a).cross(c - a).dot(normal) < 0. {
                verts.swap(1, 2);
            }
            cap.triangle(verts, [false; 3]);
        }
    }
    let cap = if cap.vertices.is_empty() {
        None
    } else {
        Some(cap.finish())
    };
    Ok(Cut {
        body: Mesh::new(body.vertices)?,
        cap,
    })
}
