//! Frame ranges and development of scene-linear exposures.
#[cfg(feature = "rt")]
mod develop;
#[cfg(feature = "rt")]
pub use develop::develop;

use anyhow::{Result, ensure};
use std::ops::Range;

/// Accept a zero-based index, a half-open range or all frames of the shot.
pub fn frame_range(selection: &str, count: u32) -> Result<Range<u32>> {
    ensure!(count > 0, "empty shot");
    if selection == "all" {
        return Ok(0..count);
    }
    if let Some((first, last)) = selection.split_once("..") {
        let range = first.parse::<u32>()?..last.parse::<u32>()?;
        ensure!(range.start < range.end && range.end <= count, "invalid frame range");
        return Ok(range);
    }
    let index = selection.parse::<u32>()?;
    ensure!(index < count, "frame outside shot");
    Ok(index..index + 1)
}
