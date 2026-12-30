//! Device-resident scene updates. Ray queries are optional.
pub mod resident;
#[cfg(feature = "rt")]
pub mod rt;
