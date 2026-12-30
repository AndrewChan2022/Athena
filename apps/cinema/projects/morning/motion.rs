//! Morning v1 clip IDs, four-second solver schedule and fracture event.
use crate::shots::{CONTACT, Shot};
use anyhow::{Result, bail};
use glam::Vec4;
use athena::{
    cache::{self, Clip},
    camera::Camera,
    core::Timeline,
    dynamics::MotionSource,
    scene::Scene,
};
use athena_impulse::HZ;
use std::path::Path;

impl MotionSource for Shot {
    fn evaluate(&mut self, seconds: f32, drops: &[Vec4]) -> Result<(Scene, Camera)> {
        Ok(self.sample(seconds, drops))
    }
}

fn schedule(id: u32) -> Result<Timeline> {
    match id {
        2 => Timeline::new(HZ, 4 * HZ, &[CONTACT]),
        3 => Timeline::new(HZ, 4 * HZ, &[]),
        _ => bail!("supported shots are hammer and pencils"),
    }
}

pub(super) fn bake(id: u32, file: &Path) -> Result<()> {
    cache::bake(file, id, &schedule(id)?, &mut Shot::new(id))
}

pub(super) fn load(file: &Path) -> Result<Clip> {
    Clip::load(file, schedule)
}
