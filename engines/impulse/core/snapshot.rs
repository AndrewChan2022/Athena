//! Owned samples for consumers that run on a clock independent of the solver.
//! Metres, seconds, right-handed Z up. No camera, shading or graphics handles.
use crate::{DQuat, DVec3, RigidBody, fluid::Surface, xpbd::Cloth};

#[derive(Default, Clone, Debug)]
pub struct Snapshot {
    pub seconds: f64,
    pub surfaces: Vec<Skin>,
    pub instances: Vec<Vec<Pose>>,
}

#[derive(Default, Clone, Debug)]
pub struct Skin {
    pub points: Vec<DVec3>,
    pub faces: Vec<[usize; 3]>,
    /// Optional per-point scalar field. Empty means no field.
    pub values: Vec<f32>,
}

impl From<&Cloth> for Skin {
    fn from(cloth: &Cloth) -> Self {
        Self {
            points: cloth.body.points.clone(),
            faces: cloth.triangles.clone(),
            values: Vec::new(),
        }
    }
}

impl From<Surface> for Skin {
    fn from(mesh: Surface) -> Self {
        Self {
            points: mesh.vertices,
            faces: mesh.triangles.into_iter().map(|tri| tri.map(|i| i as usize)).collect(),
            values: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub center: DVec3,
    pub rotation: DQuat,
    pub scale: DVec3,
}

impl Pose {
    pub fn at(center: DVec3) -> Self {
        Self {
            center,
            rotation: DQuat::IDENTITY,
            scale: DVec3::ONE,
        }
    }
}

impl From<&RigidBody> for Pose {
    fn from(body: &RigidBody) -> Self {
        Self {
            center: body.center,
            rotation: body.rotation,
            scale: DVec3::ONE,
        }
    }
}
