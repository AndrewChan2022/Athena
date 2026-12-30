//! Thin-film quadrature. The included CIE data has separate terms in THIRD_PARTY.md.
#[allow(clippy::excessive_precision)]
pub(super) const WEIGHTS: [[f32; 4]; 81] = include!("../../../data/d65.in");
