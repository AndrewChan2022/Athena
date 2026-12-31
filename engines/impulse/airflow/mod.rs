//! Airflow in a common right-handed frame. Time in seconds, Z up.
mod boundary;
mod inlet;
mod source;

pub use boundary::{Boundary, Obstacle};
pub use glam::Vec3 as Point;
pub use inlet::RoundInlet;
pub use source::{Airflow, Emitter, Envelope, FlowField, Source};

#[cfg(test)]
mod tests;
