//! Absolute-time sampling supports replay, reverse scrubbing and linked views.
use anyhow::{Result, ensure};
use glam::{DMat4, DQuat, DVec3};

#[derive(Clone, Copy)]
pub struct Key {
    pub seconds: f64,
    pub translation: DVec3,
    pub rotation: DQuat,
}

pub struct Track(Vec<Key>);

pub fn ease(u: f64) -> f64 {
    let t = u.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl Track {
    pub fn new(keys: Vec<Key>) -> Result<Self> {
        ensure!(!keys.is_empty(), "track requires a key");
        for (i, key) in keys.iter().enumerate() {
            ensure!(
                key.seconds.is_finite() && key.translation.is_finite() && key.rotation.is_normalized(),
                "invalid key"
            );
            ensure!(i == 0 || key.seconds > keys[i - 1].seconds, "keys must be strictly ordered");
        }
        Ok(Self(keys))
    }

    pub fn sample(&self, time: f64) -> DMat4 {
        let i = self.0.partition_point(|k| {
            k.seconds < time
        });
        let a = self.0[i.saturating_sub(1)];
        let b = self.0[i.min(self.0.len() - 1)];
        let t = if b.seconds > a.seconds {
            ease((time - a.seconds) / (b.seconds - a.seconds))
        } else {
            0.
        };
        DMat4::from_rotation_translation(
            a.rotation.slerp(b.rotation, t),
            a.translation.lerp(b.translation, t),
        )
    }
}
