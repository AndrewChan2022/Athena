//! Two hollow halves with matching outer, fracture and inner edges.
use super::{Builder, Finish, flat};
use crate::shots::EGG_CENTER;
use glam::{DMat4, DQuat, DVec3};
use athena_prism::{Material, NodeId, Scene, Vertex, geometry::Surface};
use std::f64::consts::{FRAC_PI_2, TAU};

const SEGMENTS: usize = 256;
const ROWS: usize = 36;

fn ease(t: f64) -> f64 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

// Periodic midpoint displacement. The same fracture path is used for
// both halves, including the offset ridge inside the wall.
fn seam() -> [f64; SEGMENTS] {
    let mut heights = [0.; SEGMENTS];
    let mut span = SEGMENTS / 4;
    let mut amplitude = 0.178;
    let mut seed = 731u32;
    while span >= 2 {
        for i in (0..SEGMENTS).step_by(span) {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let offset = (2. * f64::from(seed) / f64::from(u32::MAX) - 1.) * amplitude;
            heights[i + span / 2] = (heights[i] + heights[(i + span) % SEGMENTS]) * 0.5 + offset;
        }
        span /= 2;
        amplitude *= 0.71;
    }
    heights
}

fn point(i: usize, j: usize, seam: f64, upper: bool) -> (DVec3, DVec3) {
    let sign = if upper {
        1.
    } else {
        -1.
    };
    if j == ROWS {
        return (DVec3::Z * (sign * 0.49), DVec3::Z * sign);
    }
    let t = j as f64 / ROWS as f64;
    let a = TAU * i as f64 / SEGMENTS as f64;
    let b = sign * FRAC_PI_2 * t + seam * (1. - ease(t * 2.4));
    let radial = DVec3::new(a.cos(), a.sin(), 0.);
    let radius = 0.383 * (1. - 0.105 * b.sin());
    let p = radial * (radius * b.cos()) + DVec3::Z * (0.49 * b.sin());
    let n = radial * (0.49 * b.cos()) + DVec3::Z * (radius * b.sin() + 0.383 * 0.105 * b.cos().powi(2));
    (p, n.normalize())
}

pub(super) fn geometry(upper: bool) -> [Surface; 3] {
    let heights = seam();
    let mut outside = Surface::default();
    let mut inside = Surface::default();
    let mut rim = Surface::default();
    let thickness = 0.009;
    for i in 0..SEGMENTS {
        let k = (i + 1) % SEGMENTS;
        let lip = |x: usize| {
            let (p, n) = point(x, 0, heights[x], upper);
            let ridge = p - n * (0.52 * thickness) + DVec3::Z * (0.0026 * (x as f64 * 49.4).cos());
            [p, ridge, p - n * thickness]
        };
        let a = lip(i);
        let b = lip(k);
        for h in 0..2 {
            for mut tri in [[b[h], a[h], a[h + 1]], [b[h], a[h + 1], b[h + 1]]] {
                if !upper {
                    tri.swap(0, 1);
                }
                flat(&mut rim, tri);
            }
        }
        for j in 0..ROWS {
            let a = point(i, j, heights[i], upper);
            let b = point(k, j, heights[k], upper);
            let c = point(k, j + 1, heights[k], upper);
            let d = point(i, j + 1, heights[i], upper);
            for (index, mut tri) in [[a, b, d], [b, c, d]].into_iter().enumerate() {
                if j + 1 == ROWS && index == 1 {
                    continue;
                }
                if !upper {
                    tri.swap(0, 1);
                }
                outside.triangle(tri.map(|(p, n)| {
                    Vertex::new(p.as_vec3(), n.as_vec3())
                }), [false; 3]);
                tri.swap(0, 1);
                inside.triangle(
                    tri.map(|(p, n)| {
                        Vertex::new((p - n * thickness).as_vec3(), (-n).as_vec3())
                    }),
                    [false; 3],
                );
            }
        }
    }
    [outside, inside, rim]
}

pub(in crate::offline) struct Egg {
    halves: Vec<[NodeId; 3]>,
    support: Vec<DVec3>,
}

impl Egg {
    pub(super) fn build(builder: &mut Builder) -> Self {
        let mut halves = Vec::new();
        let mut support = Vec::new();
        for upper in [false, true] {
            let [outer, inner, rim] = geometry(upper);
            if upper {
                for v in &outer.vertices {
                    support.push(glam::Vec3::from(v.position).as_dvec3());
                }
            }
            halves.push([
                builder.add(
                    "shell exterior",
                    outer,
                    Material::paint([230, 183, 144]),
                    Some(Finish::Egg),
                ),
                builder.add(
                    "shell membrane",
                    inner,
                    Material {
                        roughness: 0.61,
                        ..Material::paint([247, 224, 202])
                    },
                    None,
                ),
                builder.add(
                    "shell edge",
                    rim,
                    Material {
                        roughness: 0.82,
                        ..Material::paint([255, 235, 215])
                    },
                    None,
                ),
            ]);
        }
        Self {
            halves,
            support,
        }
    }

    pub(super) fn pose(&self, scene: &mut Scene, seconds: f64, floor: f64) {
        let open = ease((seconds - 0.48) / 1.62);
        let rotation = DQuat::from_rotation_y(2.55 * open);
        let pivot = DVec3::X * 0.383;
        let mut shift =
            EGG_CENTER + pivot - rotation * pivot + DVec3::new(0.12 * open, 0., 0.026 * open);
        let settle = ease((seconds - 1.76) / 0.63);
        if settle > 0. {
            let axis = rotation.inverse() * DVec3::Z;
            let mut height = f64::INFINITY;
            for p in &self.support {
                height = height.min(axis.dot(*p) + shift.z);
            }
            shift.z -= (height - floor) * settle;
        }
        for (i, nodes) in self.halves.iter().enumerate() {
            let transform = if i == 0 {
                DMat4::from_translation(EGG_CENTER)
            } else {
                DMat4::from_rotation_translation(rotation, shift)
            };
            for &id in nodes {
                scene.node_mut(id).local = transform;
            }
            scene.node_mut(nodes[2]).visible = open > 0.;
        }
    }
}
