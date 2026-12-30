//! Two overlapping material coordinate fields for smoke detail.
//! Advance once per solver tick, independently of shutter sample count.
use super::*;

pub(super) struct SmokeFlow {
    advect: Kernel,
    maps: [Buffer; 2],
    current: usize,
}

impl SmokeFlow {
    pub(super) fn new(device: &Device) -> Result<Self> {
        Ok(Self {
            advect: Kernel::new(device, "advect_smoke"),
            maps: [
                storage(device, CELLS * 32, BufferUsages::COPY_DST)?,
                storage(device, CELLS * 32, BufferUsages::COPY_DST)?,
            ],
            current: 0,
        })
    }

    pub(super) fn pair(&self) -> (&Buffer, &Buffer) {
        (&self.maps[1 - self.current], &self.maps[self.current])
    }

    pub(super) fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        tick: u32,
    ) -> Result<()> {
        validate(gas, CELLS * 32)?;
        if tick == 0 {
            self.current = 0;
            encoder.clear_buffer(&self.maps[0], 0, None);
        }
        let timing = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Smoke transport time"),
            contents: bytemuck::cast_slice(&[tick + 1, impulse_fields::STEPS, 0, 0]),
            usage: BufferUsages::UNIFORM,
        });
        self.advect.run(
            device,
            encoder,
            CELLS as u32,
            &[(0, gas), (1, &self.maps[self.current]), (3, &self.maps[1 - self.current]), (6, &timing)],
        )?;
        self.current = 1 - self.current;
        Ok(())
    }
}
