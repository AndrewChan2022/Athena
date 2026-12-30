//! Shape vertices use local coordinates.
use crate::{DQuat, DVec3};

use parry3d_f64::math::{Pose, Rotation, Vector};
use parry3d_f64::shape::SharedShape;

pub(crate) fn vector(v: DVec3) -> Vector {
    Vector::from_array(v.to_array())
}

pub(crate) fn vec3(v: Vector) -> DVec3 {
    DVec3::from_array(v.to_array())
}

pub(crate) fn pose(translation: DVec3, rotation: DQuat) -> Pose {
    Pose::from_parts(vector(translation), Rotation::from_array(rotation.to_array()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub offset: DVec3,
    pub rotation: DQuat,
    pub shape: Shape,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Shape {
    Ball(f64),
    Box(DVec3),
    Capsule {
        half_height: f64,
        radius: f64,
    },
    Hull(Vec<DVec3>),
    Compound(Vec<Part>),
    Mesh {
        vertices: Vec<DVec3>,
        triangles: Vec<[u32; 3]>,
    },
}

impl Shape {
    pub(crate) fn build(&self) -> SharedShape {
        match self {
            Self::Ball(r) => {
                assert!(r.is_finite() && *r > 0.0);
                SharedShape::ball(*r)
            }
            Self::Box(h) => {
                assert!(h.is_finite() && h.min_element() > 0.0);
                SharedShape::cuboid(h.x, h.y, h.z)
            }
            Self::Capsule {
                half_height,
                radius,
            } => {
                assert!(half_height.is_finite() && *half_height > 0.0);
                assert!(radius.is_finite() && *radius > 0.0);
                SharedShape::capsule_z(*half_height, *radius)
            }
            Self::Hull(points) => {
                assert!(points.iter().all(|p| p.is_finite()));
                let vertices: Vec<_> = points.iter().copied().map(vector).collect();
                SharedShape::convex_hull(&vertices).expect("a solid hull needs noncoplanar points")
            }
            Self::Compound(parts) => {
                assert!(!parts.is_empty());
                let mut children = Vec::with_capacity(parts.len());
                for part in parts {
                    assert!(part.offset.is_finite() && part.rotation.is_normalized());
                    assert!(!matches!(part.shape, Self::Compound(_) | Self::Mesh { .. }));
                    children.push((pose(part.offset, part.rotation), part.shape.build()));
                }
                SharedShape::compound(children)
            }
            Self::Mesh {
                vertices,
                triangles,
            } => {
                assert!(vertices.iter().all(|p| p.is_finite()));
                assert!(triangles.iter().flatten().all(|&i| (i as usize) < vertices.len()));
                let positions = vertices.iter().copied().map(vector).collect();
                SharedShape::trimesh(positions, triangles.clone()).expect("invalid mesh")
            }
        }
    }
}
