//! Passive wax aerosol. The gas and wick remain the sources of momentum
//! and released mass. Markers preserve stretched filaments between steps.
use super::*;

const SLOTS: u32 = 256 * 1024;
const SHAPE: [u32; 3] = [320, 64, 192];
const CELLS_OUT: u32 = SHAPE[0] * SHAPE[1] * SHAPE[2];
const BRICKS: u32 = CELLS_OUT / 512;
const SHADER: &str = include_str!("mist.wgsl");

pub struct Mist {
    markers: Buffer,
    density: Buffer,
    integrate: Kernel,
    deposit: Kernel,
    pack: Kernel,
    bound: Kernel,
    extent: [f32; 3],
    tip: [f32; 3],
    dt: f32,
    tick: u32,
}

impl Mist {
    /// The input is 128³, with cell velocities stored at positive faces.
    /// Tip position and grid extent use Impulse units.
    pub fn new(device: &Device, extent: [f32; 3], tip: [f32; 3], dt: f32) -> Result<Self> {
        ensure!(dt.is_finite() && dt > 0.);
        for (span, center) in extent.into_iter().zip(tip) {
            ensure!(span.is_finite() && (0.0..span).contains(&center));
        }
        Ok(Self {
            markers: storage(device, u64::from(SLOTS) * 32, BufferUsages::COPY_DST)?,
            density: storage(device, u64::from(CELLS_OUT) * 4, BufferUsages::COPY_DST)?,
            integrate: Kernel::from_source(device, "integrate", SHADER),
            deposit: Kernel::from_source(device, "deposit", SHADER),
            pack: Kernel::from_source(device, "pack", SHADER),
            bound: Kernel::from_source(device, "bound", SHADER),
            extent,
            tip,
            dt,
            tick: 0,
        })
    }

    fn constants(&self, device: &Device, fraction: f32, extinction: f32) -> Buffer {
        let [x, y, z] = self.tip;
        let [sx, sy, sz] = self.extent;
        device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Mist grid and time"),
            contents: bytemuck::cast_slice(&[
                x,
                y,
                z,
                self.dt,
                sx,
                sy,
                sz,
                self.tick as f32,
                fraction,
                extinction,
                0.,
                0.,
            ]),
            usage: BufferUsages::UNIFORM,
        })
    }

    /// Advance only at solver ticks. Reset history on rewind.
    pub fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        wick: &Buffer,
        tick: u32,
    ) -> Result<()> {
        validate(gas, 128_u64.pow(3) * 32)?;
        validate(wick, 96)?;
        if tick == 0 {
            encoder.clear_buffer(&self.markers, 0, None);
        } else {
            ensure!(tick == self.tick + 1, "non-consecutive mist step");
        }
        self.tick = tick;
        let inputs = self.constants(device, 0., 0.);
        self.integrate.run(device, encoder, SLOTS, &[(0, &inputs), (1, gas), (2, wick), (3, &self.markers)])
    }

    /// Deposit interpolated positions, then rebuild all optical bounds. The
    /// immutable result can outlive both the marker and density buffers.
    pub fn reconstruct(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        original: ResidentVolume,
        fraction: f32,
        extinction: f32,
    ) -> Result<ResidentVolume> {
        ensure!(original.size == [128; 3]);
        ensure!(original.buffer.size() == (2 * 128_u64.pow(3) + 4098) * 16);
        ensure!((0.0..=1.).contains(&fraction) && extinction.is_finite() && extinction > 0.);
        let constants = self.constants(device, fraction, extinction);
        encoder.clear_buffer(&self.density, 0, None);
        self.deposit.run(
            device,
            encoder,
            SLOTS,
            &[(0, &constants), (3, &self.markers), (4, &self.density)],
        )?;
        let bytes = u64::from(2 * CELLS_OUT + BRICKS + 2) * 16;
        let buffer = storage(device, bytes, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        let rate = storage(device, 4, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        encoder.clear_buffer(&rate, 0, None);
        self.pack.run(
            device,
            encoder,
            CELLS_OUT,
            &[(0, &constants), (4, &self.density), (5, &original.buffer), (6, &buffer)],
        )?;
        self.bound.run(device, encoder, BRICKS, &[(6, &buffer), (7, &rate)])?;
        encoder.copy_buffer_to_buffer(&rate, 0, &buffer, u64::from(CELLS_OUT) * 16, 4);
        encoder.copy_buffer_to_buffer(&original.buffer, original.buffer.size() - 16, &buffer, bytes - 16, 16);
        Ok(ResidentVolume {
            size: SHAPE,
            buffer,
            ..original
        })
    }
}
