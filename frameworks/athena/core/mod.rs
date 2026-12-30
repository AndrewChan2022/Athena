//! Shared motion records and the exact sampling schedule for a clip.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Vec4;

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct Header {
    pub seconds: f32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub height: f32,
    pub(crate) count: u32,
}

#[derive(Clone)]
pub struct Sample {
    pub camera: Header,
    pub geometry: Vec<[Vec4; 4]>,
    pub tracks: std::collections::BTreeMap<usize, u64>,
}

/// Uniform solver ticks plus exact event keys, sorted and deduplicated.
pub struct Timeline {
    times: Vec<f32>,
}

impl Timeline {
    pub fn new(rate_hz: u32, ticks: u32, events: &[f32]) -> Result<Self> {
        ensure!(rate_hz > 0 && ticks > 0, "empty motion timeline");
        let duration = ticks as f32 / rate_hz as f32;
        for &t in events {
            ensure!(t.is_finite() && (0.0..=duration).contains(&t), "invalid event time");
        }
        let mut times = Vec::new();
        for tick in 0..=ticks {
            let time = tick as f32 / rate_hz as f32;
            ensure!(times.last().is_none_or(|last| *last < time), "indistinguishable ticks");
            times.push(time);
        }
        if !events.is_empty() {
            times.extend_from_slice(events);
            times.sort_by(f32::total_cmp);
            times.dedup();
        }
        Ok(Self {
            times,
        })
    }

    pub fn times(&self) -> &[f32] {
        &self.times
    }
}
