//! Evaluate an application-owned simulation and capture its analytic scene.
use crate::{
    camera::Camera,
    core::{Header, Sample},
    scene::Scene,
};
use anyhow::Result;
use glam::Vec4;

/// Implementations own the solver and convert seconds to their own simulation clock.
pub trait MotionSource {
    fn evaluate(&mut self, seconds: f32, drops: &[Vec4]) -> Result<(Scene, Camera)>;
}

impl Sample {
    pub fn capture(shot: &mut impl MotionSource, seconds: f32, drops: &[Vec4]) -> Result<Self> {
        let (scene, camera) = shot.evaluate(seconds, drops)?;
        let header = Header {
            seconds,
            eye: camera.eye.to_array(),
            target: camera.target.to_array(),
            height: camera.lens,
            count: scene.items.len().try_into()?,
        };
        let mut geometry = Vec::with_capacity(scene.items.len());
        for item in scene.items {
            geometry.push(item.motion_data());
        }
        Ok(Self {
            camera: header,
            geometry,
            tracks: scene.tracks,
        })
    }
}
