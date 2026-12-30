use super::{Builder, Finish, Sample, flat, motion};
use crate::shots::CONTACT;
use anyhow::{Result, ensure};
use glam::{DMat4, DQuat, DVec3};
use athena_impulse::fracture::voronoi::{self, Shard};
use athena_prism::{Material, NodeId, Scene, Vertex, geometry::Surface};
use std::f64::consts::TAU;

// Continuous profile including shoulders and four flush brass inlays.
pub(super) const PROFILE: [(f64, f64); 20] = [
    (-0.55, 0.327),
    (-0.51, 0.356),
    (-0.43, 0.356),
    (-0.414, 0.356),
    (-0.397, 0.356),
    (-0.381, 0.356),
    (-0.37, 0.356),
    (-0.364, 0.345),
    (-0.206, 0.238),
    (-0.2, 0.26),
    (0.2, 0.26),
    (0.206, 0.238),
    (0.364, 0.345),
    (0.37, 0.356),
    (0.397, 0.356),
    (0.413, 0.356),
    (0.43, 0.356),
    (0.446, 0.356),
    (0.51, 0.356),
    (0.55, 0.327),
];

pub(super) fn fracture() -> Vec<Shard> {
    let mut sites = Vec::new();
    // Broad upper fragments, a denser ring and small chips at the point of impact.
    for (count, low, high, radius) in
        [(31, -0.39, 0.53, 0.227), (15, -0.525, -0.39, 0.32), (13, -0.545, -0.47, 0.116)]
    {
        for k in 0..count {
            let t = k as f64 + 0.5;
            let a = TAU * (0.38196601125 * t + low);
            let z = low + (high - low) * t / count as f64;
            let r = radius * (t * 0.754877666).fract().sqrt();
            sites.push(DVec3::new(a.cos() * r, a.sin() * r, z));
        }
    }
    voronoi::split_profile(&PROFILE, 80, &sites, 0.008)
}

struct Piece {
    skin: Vec<NodeId>,
    cut: NodeId,
    track: motion::Track,
}

pub(in crate::offline) struct Head {
    pieces: Vec<Piece>,
}

impl Head {
    pub(super) fn build(builder: &mut Builder) -> Self {
        let shards = fracture();
        let tracks = motion::solve(&shards);
        let mut pieces = Vec::new();
        for (shard, track) in shards.into_iter().zip(tracks) {
            let mut steel = Surface::default();
            let mut brass = Surface::default();
            let mut interior = Surface::default();
            for face in shard.facets {
                match face.surface {
                    voronoi::Surface::End => flat(&mut steel, face.vertices),
                    voronoi::Surface::Cut(_) => flat(&mut interior, face.vertices),
                    voronoi::Surface::Band(i) => {
                        let (a, r) = PROFILE[i];
                        let (b, s) = PROFILE[i + 1];
                        let surface = if matches!(i, 2 | 4 | 14 | 16) {
                            &mut brass
                        } else {
                            &mut steel
                        };
                        surface.triangle(
                            face.vertices.map(|p| {
                                let radial = DVec3::new(p.x, p.y, 0.).normalize();
                                let n = (radial * (b - a) + DVec3::Z * (r - s)).normalize();
                                Vertex::new(p.as_vec3(), n.as_vec3())
                            }),
                            [false; 3],
                        );
                    }
                }
            }
            let mut skin = Vec::new();
            if !steel.vertices.is_empty() {
                skin.push(builder.add(
                    "forged steel",
                    steel,
                    Material::metal([196, 205, 212]),
                    Some(Finish::Metal),
                ));
            }
            if !brass.vertices.is_empty() {
                skin.push(builder.add(
                    "inlay",
                    brass,
                    Material::metal([254, 201, 110]),
                    Some(Finish::Metal),
                ));
            }
            let cut = builder.add(
                "torn metal",
                interior,
                Material {
                    metallic: 0.88,
                    roughness: 0.49,
                    ..Material::paint([147, 156, 167])
                },
                None,
            );
            pieces.push(Piece {
                skin,
                cut,
                track,
            });
        }
        Self {
            pieces,
        }
    }

    pub(super) fn pose(&self, scene: &mut Scene, sample: &Sample) -> Result<()> {
        let mut intact = None;
        let mut released = false;
        for &[a, b, c, _] in &sample.geometry {
            if c.w == 3. {
                released = true;
                break;
            }
            if c.w == 2. && (a.w - 0.26).abs() < 1e-5 {
                let start = a.truncate().as_dvec3();
                let end = b.truncate().as_dvec3();
                let rotation = DQuat::from_rotation_arc(DVec3::Z, (end - start).normalize());
                intact = Some(DMat4::from_rotation_translation(rotation, (start + end) * 0.5));
            }
        }
        ensure!(released || intact.is_some(), "missing hammer head in motion cache");
        let elapsed = f64::from((sample.camera.seconds - CONTACT).max(0.)) * 0.61;
        for piece in &self.pieces {
            let transform = intact.unwrap_or_else(|| {
                piece.track.at(elapsed)
            });
            for &node in &piece.skin {
                scene.node_mut(node).local = transform;
            }
            let cut = scene.node_mut(piece.cut);
            cut.visible = released && elapsed > 0.;
            cut.local = transform;
        }
        Ok(())
    }
}
