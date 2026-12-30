//! Cell-centred volumes with automatic sparse brick packing. Rates are per scene unit, in linear RGB.
use super::{PathTracer, upload};
use anyhow::{Result, ensure};
use glam::{DVec3, Vec3};
use wgpu::{Buffer, Device};

/// One axis-aligned medium in world space. Cells are x-fastest, then y, then z.
/// RGB is emitted radiance per unit length. Alpha is total extinction.
/// The scattering coefficient is extinction times the single-scattering albedo.
pub struct Volume {
    pub min: DVec3,
    pub max: DVec3,
    pub size: [u32; 3],
    pub cells: Vec<[f32; 4]>,
    pub albedo: [f32; 3],
}

#[derive(Clone)]
pub(super) struct Grid {
    pub buffer: Buffer,
    pub size: [u32; 4],
    pub min: DVec3,
    pub inverse: [f32; 4],
    pub albedo: [f32; 4],
    pub rate: f32,
}

pub(super) fn parameters(min: DVec3, max: DVec3, color: [f32; 3]) -> Result<(Vec3, Vec3)> {
    let extent = (max - min).as_vec3();
    ensure!(
        extent.min_element() > 0. && extent.is_finite() && extent.recip().is_finite(),
        "invalid volume bounds"
    );
    let albedo = Vec3::from(color);
    ensure!(
        albedo.is_finite() && albedo.min_element() >= 0. && albedo.max_element() <= 1.,
        "invalid volume albedo"
    );
    Ok((extent, albedo))
}

impl Grid {
    pub fn empty(device: &Device) -> Self {
        Self {
            buffer: upload(device, &[[0.0_f32; 4]]),
            size: [0; 4],
            min: DVec3::ZERO,
            inverse: [0.; 4],
            albedo: [0.; 4],
            rate: 0.,
        }
    }

    pub(super) fn new(device: &Device, volume: Volume) -> Result<Self> {
        let [x, y, z] = volume.size;
        let count = x.checked_mul(y).and_then(|n| {
            n.checked_mul(z)
        });
        ensure!(
            !volume.cells.is_empty() && count == Some(u32::try_from(volume.cells.len())?),
            "volume size does not match cell count"
        );
        let (extent, albedo) = parameters(volume.min, volume.max, volume.albedo)?;
        let mut rate = 0.0_f32;
        let mut emitting = false;
        for &[r, g, b, extinction] in &volume.cells {
            for value in [r, g, b, extinction] {
                ensure!(value.is_finite() && value >= 0., "invalid volume coefficients");
            }
            emitting |= r.max(g).max(b) > 0.;
            rate = rate.max(extinction);
        }
        // Emission is estimated at candidate collisions, even in clear voxels.
        if emitting {
            rate = rate.max(8. / extent.min_element());
        }
        // A global rate is expensive on sparse, optically thick inputs. Reject
        // extreme rates before a single dispatch can stall the graphics queue.
        ensure!(rate * extent.length() <= 2048., "volume exceeds the tracking budget");
        let sparse = super::bricks::pack(&volume, 8. / extent.min_element());
        let storage = sparse.as_ref().unwrap_or(&volume.cells);
        ensure!(
            storage.len() <= device.limits().max_storage_buffer_binding_size as usize / 16,
            "volume exceeds GPU buffer limit"
        );
        let layout = if sparse.is_some() {
            1.
        } else {
            0.
        };
        Ok(Self {
            buffer: upload(device, storage),
            size: [x, y, z, 0],
            min: volume.min,
            inverse: extent.recip().extend(layout).to_array(),
            albedo: albedo.extend(0.).to_array(),
            rate,
        })
    }
}

impl PathTracer {
    /// Henyey-Greenstein mean cosine for the grid medium. Positive values
    /// favour forward scattering. Homogeneous object interiors stay isotropic.
    pub fn set_volume_anisotropy(&mut self, g: f32) -> Result<()> {
        ensure!((-0.99..=0.99).contains(&g), "volume anisotropy must be between -0.99 and 0.99");
        if self.volume_anisotropy != g {
            self.volume_anisotropy = g;
            self.reset();
        }
        Ok(())
    }

    /// Replace the medium between exposures. Invalid input preserves the prior image.
    pub fn set_volume(&mut self, volume: Option<Volume>) -> Result<()> {
        self.grid = match volume {
            Some(data) => Grid::new(&self.device, data)?,
            None => Grid::empty(&self.device),
        };
        self.reset();
        Ok(())
    }
}
