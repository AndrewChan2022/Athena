//! PRSMOT01 stores little-endian primitive records at an externally supplied schedule.
//! The original format requires stable slot identities and omits tracking maps.
use crate::core::Timeline;
pub use crate::core::{Header, Sample};
use crate::dynamics::MotionSource;
use anyhow::{Result, ensure};
use bytemuck::Zeroable;
use glam::{Vec3, Vec4};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
};

const MAGIC: &[u8; 8] = b"PRSMOT01";

pub struct Clip {
    pub shot: u32,
    keys: Vec<Sample>,
}

pub fn bake(
    file: &Path,
    id: u32,
    timeline: &Timeline,
    source: &mut impl MotionSource,
) -> Result<()> {
    ensure!(cfg!(target_endian = "little"), "expected little endian");
    let mut writer = BufWriter::new(File::create(file)?);
    writer.write_all(MAGIC)?;
    writer.write_all(&id.to_le_bytes())?;
    for &seconds in timeline.times() {
        let key = Sample::capture(source, seconds, &[])?;
        ensure!(key.tracks.is_empty(), "PRSMOT01 cannot encode tracked instances");
        validate_header(&key.camera, seconds)?;
        validate_geometry(&key.geometry)?;
        writer.write_all(bytemuck::bytes_of(&key.camera))?;
        writer.write_all(bytemuck::cast_slice(&key.geometry))?;
    }
    writer.flush()?;
    Ok(())
}

fn validate_header(camera: &Header, seconds: f32) -> Result<()> {
    ensure!(
        camera.seconds == seconds
            && camera.count <= 8192
            && camera.height.is_finite()
            && camera.height > 0.
            && Vec3::from(camera.eye).is_finite()
            && Vec3::from(camera.target).is_finite(),
        "invalid motion key"
    );
    Ok(())
}

fn validate_geometry(geometry: &[[Vec4; 4]]) -> Result<()> {
    for record in geometry {
        ensure!(matches!(record[2].w, 1. | 2. | 3.), "unknown primitive");
        for value in record {
            ensure!(value.is_finite(), "invalid motion geometry");
        }
    }
    Ok(())
}

impl Clip {
    pub fn load(file: &Path, schedule: impl FnOnce(u32) -> Result<Timeline>) -> Result<Self> {
        let mut reader = BufReader::new(File::open(file)?);
        let mut magic = [0; 8];
        reader.read_exact(&mut magic)?;
        ensure!(&magic == MAGIC && cfg!(target_endian = "little"), "invalid clip format");
        let mut id = [0; 4];
        reader.read_exact(&mut id)?;
        let shot = u32::from_le_bytes(id);
        let timeline = schedule(shot)?;
        let mut keys = Vec::new();
        for &seconds in timeline.times() {
            let mut camera = Header::zeroed();
            reader.read_exact(bytemuck::bytes_of_mut(&mut camera))?;
            validate_header(&camera, seconds)?;
            let mut geometry = vec![[Vec4::ZERO; 4]; camera.count as usize];
            reader.read_exact(bytemuck::cast_slice_mut(&mut geometry))?;
            validate_geometry(&geometry)?;
            keys.push(Sample {
                camera,
                geometry,
                tracks: Default::default(),
            });
        }
        ensure!(reader.read(&mut [0; 1])? == 0, "unexpected trailing motion data");
        Ok(Self {
            shot,
            keys,
        })
    }

    pub fn sample(&self, time: f64) -> Result<Sample> {
        let end = self.keys[self.keys.len() - 1].camera.seconds;
        // Key times are f32. Round the request to the same precision before comparing the endpoint.
        ensure!(time >= 0.0 && (time as f32) <= end, "outside motion cache");
        Ok(crate::animation::sample(&self.keys, time as f32))
    }
}
