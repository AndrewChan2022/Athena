//! Prism — a window-independent engineering renderer.
pub mod geometry;
pub mod graph;
pub mod quality;
pub use quality::QualityPreset;
pub mod scene;
pub mod view;
pub use scene::{Material, Mesh, NodeId, Scene, Vertex};
pub use view::{AntiAliasing, Camera, LineMode, LineStyle, Mode, View};
pub mod animation;
pub mod gpu;
pub mod interaction;
pub use gpu::{Renderer, Viewport};
#[cfg(all(feature = "native", not(target_arch = "wasm32")))]
pub mod capture;
#[cfg(all(feature = "rt", not(target_arch = "wasm32")))]
pub mod raytracing;
pub mod samples;
#[cfg(all(feature = "browser", target_arch = "wasm32"))]
mod browser;
#[cfg(all(feature = "python", not(target_arch = "wasm32")))]
mod python;
