//! Opt-in, end-of-tick measurements. No diagnostic values feed the simulation.
use super::{DISTANCE, EXTENT, HEIGHT, PRE_ROLL, SCALE, origin, shot_camera};
use anyhow::Result;
use athena::rt::volume::Mist;
use athena_prism::capture::Headless;
use glam::DVec3;
use impulse_fields::compute::download;
use std::fs;
use std::path::Path;

pub(in super::super) const PATH: &str = "ATHENA_TEA_DIAGNOSTICS";
const RING: usize = 32;

/// Ordered material contours. Release a fresh cohort before the final gust.
pub(super) fn add_contours(seeds: &mut Vec<[f32; 4]>) {
    for frame in [72, 84, 90] {
        for y in [0.65, 0.8, 0.95] {
            for z in [0.70, 0.91, 1.12, 1.33, 1.54] {
                for i in 0..10 {
                    let x = 0.94 + i as f32 * 0.22;
                    for k in 0..RING {
                        let theta = std::f32::consts::TAU * k as f32 / RING as f32;
                        seeds.push([
                            x + 0.095 * theta.cos(),
                            y,
                            z + 0.095 * theta.sin(),
                            frame as f32 / 24. - PRE_ROLL,
                        ]);
                    }
                }
            }
        }
    }
}

pub(in super::super) fn capture(
    directory: &Path,
    mist: &mut Mist,
    gpu: &Headless,
    frame: u32,
    extinction: f32,
    wick: &wgpu::Buffer,
) -> Result<u64> {
    use impulse_fields::combustion::candle::Wick;
    if let Some(start) = std::env::var_os("ATHENA_TEA_DIAGNOSTICS_FROM") {
        let first = start.to_string_lossy().parse::<u32>()?;
        anyhow::ensure!((68..=95).contains(&first), "Capture must start in frames 68–95");
        if frame < first {
            return Ok(0);
        }
    }
    let feed = download::<Wick>(&gpu.device, &gpu.queue, wick, 1)[0];
    let retained = feed.retained_smoke;
    let released = feed.released_smoke;
    let oxidized = feed.oxidized_smoke;
    let smoke_rate = feed.smoke_rate;
    let temperature = feed.temperature_k;
    let folder = directory.join(format!("{frame:03}"));
    fs::create_dir_all(&folder)?;
    let snapshot = mist.snapshot(&gpu.device, &gpu.queue, extinction)?;
    let wake = mist.wake_mut();
    let [bottom, dz, layers] = wake.vertical_range();
    let velocity =
        download::<[f32; 4]>(&gpu.device, &gpu.queue, wake.field(), 256 * 80 * layers as usize);
    let dye = wake.tracers(&gpu.device, &gpu.queue);
    anyhow::ensure!(dye.len() >= 256, "Missing transport tracers");
    fs::write(folder.join("wake.f32"), bytemuck::cast_slice(&velocity))?;
    fs::write(folder.join("contours.f32"), bytemuck::cast_slice(&dye[256..]))?;
    fs::write(folder.join("markers.f32"), bytemuck::cast_slice(&snapshot.markers))?;
    fs::write(folder.join("mist.f32"), bytemuck::cast_slice(&snapshot.voxels))?;

    let mut camera = shot_camera(f64::from(frame) / 24.);
    camera.zoom = 2. * DISTANCE / (3.6 * HEIGHT);
    let axis = camera.axis();
    let eye = (camera.target + axis * DISTANCE - origin()) / f64::from(SCALE);
    let right = DVec3::Z.cross(axis).normalize();
    let up = axis.cross(right);
    let focal = DISTANCE * 432. / HEIGHT;
    let extent = EXTENT;
    let shape = snapshot.shape;
    let eye = eye.to_array();
    let right = right.to_array();
    let up = up.to_array();
    let forward = (-axis).to_array();
    fs::write(
        folder.join("frame.json"),
        format!(
            r#"{{
    "version": 1, "frame": {frame}, "extent": {extent:?}, "scale": {SCALE},
    "eye": {eye:?}, "right": {right:?}, "up": {up:?}, "forward": {forward:?},
    "focal": {focal}, "bottom": {bottom}, "dz": {dz}, "layers": {layers},
    "shape": {shape:?}, "ring": {RING}, "extinction": {extinction},
    "wick_k": {temperature}, "smoke_rate": {smoke_rate}, "retained": {retained},
    "released": {released}, "oxidized": {oxidized}
}}"#
        ),
    )?;
    let fields = (velocity.len() + dye.len()) * size_of::<[f32; 4]>();
    Ok(snapshot.readback_bytes + (fields + size_of::<Wick>()) as u64)
}
