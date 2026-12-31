//! Conversion of Impulse gas, combustion and aerosol fields to RT volumes.
use super::*;
mod aerosol;
mod combustion;
mod flame_front;
mod mist;
mod smoke;
mod wax_optics;
pub use combustion::Flame;
pub use flame_front::FlameFront;
pub use mist::{Mist, MistSnapshot};

/// Native 64³ Impulse gas field. Recompute the tracking rate on every sample.
pub struct Plume {
    convert: Kernel,
    rate: Buffer,
}

impl Plume {
    pub fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            convert: Kernel::new(device, "plume"),
            rate: storage(device, 4, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?,
        })
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        source: &Buffer,
    ) -> Result<ResidentVolume> {
        validate(source, CELLS * 16)?;
        let buffer = storage(device, (CELLS + 1) * 16, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        encoder.clear_buffer(&self.rate, 0, None);
        self.convert.run(
            device,
            encoder,
            CELLS as u32,
            &[(0, source), (3, &buffer), (5, &self.rate)],
        )?;
        encoder.copy_buffer_to_buffer(&self.rate, 0, &buffer, CELLS * 16, 4);
        Ok(ResidentVolume {
            min: DVec3::new(-0.8, -0.8, 1.425),
            max: DVec3::new(0.8, 0.8, 4.625),
            size: [64; 3],
            albedo: [0.73, 0.81, 0.9],
            buffer,
        })
    }
}
