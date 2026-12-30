//! Parametric CAD primitives. Profiles are expressed in local units, with Z up.
use super::Surface;
use crate::{Mesh, Vertex};
use glam::{Vec2, Vec3};
use std::f32::consts::TAU;

pub fn circle(radius: f32, count: usize) -> Vec<Vec2> {
    (0..count)
        .map(|i| {
            Vec2::from_angle(TAU * i as f32 / count as f32) * radius
        })
        .collect()
}

pub fn rounded_rect(half: Vec2, r: f32) -> Vec<Vec2> {
    let mut path = Vec::new();
    for i in 0..4 {
        let center = Vec2::from_angle((i as f32 + 0.5) * TAU / 4.).signum() * (half - r);
        for j in 0..=12 {
            let angle = (i as f32 + j as f32 / 12.) * TAU / 4.;
            path.push(center + r * Vec2::from_angle(angle));
        }
    }
    path
}

/// A CCW profile with CCW hole contours. Smooth side normals can be enabled
/// for machined circles. End faces suppress internal triangulation edges.
pub fn extrude(boundary: &[Vec2], holes: &[Vec<Vec2>], height: f32, smooth: bool) -> Mesh {
    let mut surface = Surface::default();
    let mut points = Vec::new();
    let mut starts = Vec::new();
    let mut next = Vec::new();
    let z = height * 0.5;
    for (ring, path) in std::iter::once(boundary).chain(holes.iter().map(Vec::as_slice)).enumerate() {
        let base = points.len();
        if ring > 0 {
            starts.push(base);
        }
        points.extend_from_slice(path);
        for (i, &a) in path.iter().enumerate() {
            let j = (i + 1) % path.len();
            next.push(base + j);
            let b = path[j];
            let sign = if ring == 0 {
                1.
            } else {
                -1.
            };
            let outward = |k: usize| {
                let p = path[k];
                let q = path[(k + 1) % path.len()];
                (p - q).perp().normalize_or_zero().extend(0.) * sign
            };
            let normal = |k: usize| {
                if smooth || ring > 0 {
                    let prev = outward((k + path.len() - 1) % path.len());
                    let current = outward(k);
                    if prev.dot(current) > 0.8 {
                        return (prev + current).normalize();
                    }
                }
                outward(i)
            };
            let mut v = [
                Vertex::new(a.extend(-z), normal(i)),
                Vertex::new(b.extend(-z), normal(j)),
                Vertex::new(b.extend(z), normal(j)),
                Vertex::new(a.extend(z), normal(i)),
            ];
            if ring > 0 {
                v.reverse();
            }
            let show = !(smooth || ring > 0);
            surface.triangle([v[0], v[1], v[2]], [show, false, true]);
            surface.triangle([v[0], v[2], v[3]], [true, show, false]);
        }
    }
    let flat: Vec<_> = points
        .iter()
        .flat_map(|p| {
            [p.x, p.y]
        })
        .collect();
    let tris = earcutr::earcut(&flat, &starts, 2).expect("valid profile");
    for tri in tris.as_chunks::<3>().0 {
        for side in [-1., 1.] {
            let mut ids = [tri[0], tri[1], tri[2]];
            if side < 0. {
                ids.reverse();
            }
            let edges = std::array::from_fn(|i| {
                let a = ids[(i + 1) % 3];
                let b = ids[(i + 2) % 3];
                next[a] == b || next[b] == a
            });
            surface.triangle(
                ids.map(|k| {
                    Vertex::new(points[k].extend(z * side), Vec3::Z * side)
                }),
                edges,
            );
        }
    }
    surface.finish()
}

pub fn ring(inner: f32, outer: f32, height: f32) -> Mesh {
    let r = ((outer - inner) * 0.13).min(height * 0.16);
    let z = height * 0.5;
    let profile = [
        (inner + r, -z),
        (outer - r, -z),
        (outer, -z + r),
        (outer, z - r),
        (outer - r, z),
        (inner + r, z),
        (inner, z - r),
        (inner, -z + r),
    ];
    lathe(&profile, 96)
}

pub fn lathe(profile: &[(f32, f32)], n: usize) -> Mesh {
    let radius = profile.iter().fold(0.0_f32, |r, point| {
        r.max(point.0.abs())
    });
    let points = profile.to_vec();
    lathe_mesh(profile, n).curved(radius, n, 768, move |segments| {
        lathe_mesh(&points, segments)
    })
}

fn lathe_mesh(profile: &[(f32, f32)], n: usize) -> Mesh {
    let mut out = Surface::default();
    let unit = circle(1., n);
    for (j, &(r, z)) in profile.iter().enumerate() {
        let (s, t) = profile[(j + 1) % profile.len()];
        let v = |i: usize, radius: f32, height: f32| {
            let dir = unit[i % n];
            Vertex::new((dir * radius).extend(height), (dir * (t - z)).extend(r - s).normalize())
        };
        for i in 0..n {
            let a = v(i, r, z);
            let b = v(i + 1, r, z);
            let c = v(i + 1, s, t);
            let d = v(i, s, t);
            out.triangle([a, b, c], [false, false, true]);
            out.triangle([a, c, d], [true, false, false]);
        }
    }
    out.finish()
}

pub fn sphere(radius: f32) -> Mesh {
    sphere_mesh(radius, 64).curved(radius, 64, 192, move |n| {
        sphere_mesh(radius, n)
    })
}

/// Fixed resolution for specular silhouettes where curvature LOD is insufficient.
pub fn sphere_mesh(radius: f32, n: usize) -> Mesh {
    let mut surface = Surface::default();
    let sample = |i: usize, j: usize| {
        let a = TAU * i as f32 / n as f32;
        let b = TAU * (j as f32 / n as f32 - 0.25);
        let v = Vec3::new(a.cos() * b.cos(), a.sin() * b.cos(), b.sin());
        Vertex::new(v * radius, v)
    };
    for i in 0..n {
        for j in 0..n / 2 {
            surface.quad([sample(i, j), sample(i + 1, j), sample(i + 1, j + 1), sample(i, j + 1)]);
        }
    }
    surface.finish()
}

pub fn flange() -> Mesh {
    flange_mesh(128).curved(1.55, 128, 768, flange_mesh)
}

fn flange_mesh(n: usize) -> Mesh {
    let mut holes = vec![circle(0.54, n * 3 / 4)];
    let bolt_segments = if n == 128 {
        32
    } else {
        n.div_ceil(3)
    };
    for p in circle(1.19, 8) {
        holes.push(
            circle(0.14, bolt_segments)
                .into_iter()
                .map(|v| {
                    v + p
                })
                .collect(),
        );
    }
    extrude(&circle(1.55, n), &holes, 0.30, true)
}

pub fn gear(teeth: usize) -> Mesh {
    let mut outer = Vec::new();
    for i in 0..teeth {
        for (phase, r) in
            [(0., 1.), (0.17, 1.), (0.25, 1.06), (0.37, 1.17), (0.65, 1.17), (0.78, 1.06), (0.85, 1.)]
        {
            outer.push(Vec2::from_angle((i as f32 + phase) * TAU / teeth as f32) * r);
        }
    }
    let mut holes = vec![circle(0.27, 64)];
    for p in circle(0.65, 6) {
        holes.push(
            circle(0.185, 32)
                .into_iter()
                .map(|v| {
                    v + p
                })
                .collect(),
        );
    }
    extrude(&outer, &holes, 0.28, false)
}
