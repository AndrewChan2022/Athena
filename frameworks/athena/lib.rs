//! Athena is a procedural digital content creation framework.
//! Projects supply scenes, event times and shot policies.
pub mod animation;
pub mod cache;
pub mod camera;
pub mod core;
pub mod dynamics;
pub mod fixtures;
pub mod geometry;
pub mod pipeline;
pub mod rendering;
pub mod scene;

#[cfg(feature = "rt")]
pub mod compositing;
#[cfg(feature = "rt")]
pub mod lighting;
#[cfg(feature = "rt")]
pub mod materials;

pub use geometry::procedural::bead;
pub use rendering::resident;
#[cfg(feature = "rt")]
pub use rendering::rt;
#[cfg(feature = "rt")]
pub use rendering::rt::volume;
pub use scene::snapshot::Bridge;
