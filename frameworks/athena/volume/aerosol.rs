//! A double-buffered fine smoke field, advanced at simulation frequency.
use super::*;

const COUNT: u32 = 128 * 128 * 128;

pub(super) struct Aerosol {
    predict: Kernel,
    correct: Kernel,
    scratch: Buffer,
    layers: [Buffer; 2],
    current: usize,
}

impl Aerosol {
    pub(super) fn new(device: &Device) -> Result<Self> {
        let shader = include_str!("aerosol.wgsl");
        let bytes = u64::from(COUNT) * 4;
        Ok(Self {
            predict: Kernel::from_source(device, "predict", shader),
            correct: Kernel::from_source(device, "correct", shader),
            scratch: storage(device, 4 * bytes, BufferUsages::empty())?,
            layers: [
                storage(device, bytes, BufferUsages::COPY_DST)?,
                storage(device, bytes, BufferUsages::COPY_DST)?,
            ],
            current: 0,
        })
    }

    pub(super) fn pair(&self) -> (&Buffer, &Buffer) {
        (&self.layers[1 - self.current], &self.layers[self.current])
    }

    pub(super) fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        wick: &Buffer,
        center: [f32; 3],
        tick: u32,
    ) -> Result<()> {
        validate(gas, CELLS * 32)?;
        validate(wick, 6 * 16)?;
        if tick == 0 {
            self.current = 0;
            encoder.clear_buffer(&self.layers[0], 0, None);
        }
        let [x, y, z] = center;
        let dt = 1. / impulse_fields::STEPS as f32;
        let source = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Smoke vent"),
            contents: bytemuck::cast_slice(&[x, y, z, dt, tick as f32 * dt, 0., 0., 0.]),
            usage: BufferUsages::UNIFORM,
        });
        let old = (1, &self.layers[self.current]);
        let predicted = (2, &self.scratch);
        let next = (3, &self.layers[1 - self.current]);
        self.predict.run(
            device,
            encoder,
            COUNT,
            &[(0, gas), old, predicted, (4, wick), (5, &source)],
        )?;
        self.correct.run(
            device,
            encoder,
            COUNT,
            &[(0, gas), old, predicted, next, (4, wick), (5, &source)],
        )?;
        self.current = 1 - self.current;
        Ok(())
    }
}
