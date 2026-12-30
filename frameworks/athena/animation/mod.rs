//! Continuous playback of validated motion keys.
#[cfg(feature = "rt")]
pub mod sweep;

use crate::core::Sample;
use glam::Vec3;

/// Step across topology changes so fragments never interpolate from unrelated primitives.
pub(crate) fn sample(keys: &[Sample], t: f32) -> Sample {
    let end = keys.partition_point(|key| {
        key.camera.seconds <= t
    });
    let mut a = keys[end - 1].clone();
    if end == keys.len() || a.camera.seconds == t {
        return a;
    }
    let b = &keys[end];
    let f = (t - a.camera.seconds) / (b.camera.seconds - a.camera.seconds);
    let mix = |x: [f32; 3], y: [f32; 3]| {
        Vec3::from(x).lerp(Vec3::from(y), f).to_array()
    };
    a.camera.eye = mix(a.camera.eye, b.camera.eye);
    a.camera.target = mix(a.camera.target, b.camera.target);
    a.camera.height += f * (b.camera.height - a.camera.height);
    a.camera.seconds = t;
    if a.geometry.len() == b.geometry.len() {
        for (x, y) in a.geometry.iter_mut().zip(&b.geometry) {
            if x[2].w == y[2].w && x[3] == y[3] {
                for i in 0..3 {
                    x[i] = x[i].lerp(y[i], f);
                }
                x[2].w = y[2].w;
            }
        }
    }
    a
}
