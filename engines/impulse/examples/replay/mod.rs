//! Save sampled 3D positions as integer millimeters for a standalone visual check.
use athena_impulse::{DVec3, fluid::Marker};
use std::fmt::Write;

#[derive(Default)]
pub struct Recorder {
    frames: String,
}

impl Recorder {
    pub fn capture(&mut self, markers: &[Marker], ball: Option<DVec3>) {
        if !self.frames.is_empty() {
            self.frames.push(',');
        }
        self.frames.push('[');
        for p in markers {
            let [x, y, z] = (p.position * 1000.0).round().as_ivec3().to_array();
            write!(self.frames, "{x},{y},{z},").unwrap();
        }
        if let Some(center) = ball {
            let [x, y, z] = (center * 1000.0).round().as_ivec3().to_array();
            write!(self.frames, "{x},{y},{z}").unwrap();
        } else {
            self.frames.pop();
        }
        self.frames.push(']');
    }
}

pub fn save(dam: Recorder, wave: Recorder, sphere: Recorder) -> std::io::Result<()> {
    let html = include_str!("viewer.html")
        .replace("/*dam*/", &dam.frames)
        .replace("/*wave*/", &wave.frames)
        .replace("/*sphere*/", &sphere.frames);
    std::fs::write("target/liquids/replay.html", html)
}
