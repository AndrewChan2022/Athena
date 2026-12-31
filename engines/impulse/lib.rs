//! Impulse headless simulation. SI units, right handed coordinates, Z up.
pub mod airflow;
pub mod collision;
pub mod compute;
pub mod core;
pub mod coupling;
pub mod fem;
pub mod flip;
pub mod fracture;
pub mod gas;
pub mod math;
pub mod mpm;
pub mod particles;
pub mod rigid;
pub mod spatial;
pub mod sph;
pub mod thermal;
pub mod xpbd;

pub use crate::core::{Impact, Material, Part, Settings, Shape, Statistics, World};
pub use glam::{DQuat, DVec3};
pub use particles::{Particle, Particles, film};
pub use rigid::{Joint, Motion, RigidBody};

// Compatibility exports for existing clients, examples and film scenes.
pub use math as linear;
pub use xpbd as elastic;
pub mod fluid {
    pub use crate::core::fluid::{Marker, Tank};
    pub use crate::flip::{
        Flip, FlipReport, MacGrid, PressureError, PressureSolver, Projection, Surface, Transfer,
    };
    pub use crate::sph::{Pressure, Sph, SphReport};
}

pub type Sphere = RigidBody;
pub const HZ: u32 = 240;
pub const DT: f64 = 1.0 / HZ as f64;
pub const GRAVITY: DVec3 = DVec3::new(0.0, 0.0, -9.81);
