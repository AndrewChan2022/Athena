//! Camera parameters sampled alongside animated scene geometry.
use glam::{Vec3, Vec4};

pub struct Camera {
    pub eye: Vec3,
    pub target: Vec3,
    pub lens: f32,
    pub aperture: f32,
    pub id: u32,
    pub time: f32,
    pub light: Vec3,
    pub power: f32,
    pub floor: Vec4,
}

/// Preserve the vertical framing of a sampled camera on a 24 mm sensor.
#[cfg(feature = "rt")]
pub fn framed_lens(
    distance: f32,
    height: f32,
    scale: f32,
    f_number: f32,
    focus: Option<f32>,
) -> athena_prism::raytracing::path::Lens {
    athena_prism::raytracing::path::Lens {
        focal_mm: 24. * distance * scale / height,
        sensor_height_mm: 24.,
        f_number,
        focus_m: focus.unwrap_or(distance),
    }
}
