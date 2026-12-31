//! Separable cubic reconstruction of the transported scalars before shading.
use super::*;
use impulse_fields::combustion::patch::{Patch, SIZE};

const VIEW: [u32; 3] = [128, 80, 192];
const CELLS_OUT: u32 = VIEW[0] * VIEW[1] * VIEW[2];
const BRICKS: u32 = CELLS_OUT / 512;
const SOURCE: &str = include_str!("flame_front.wgsl");

pub struct FlameFront {
    x: Kernel,
    y: Kernel,
    shade: Kernel,
    bound: Kernel,
    proposal: Kernel,
    first: Buffer,
    second: Buffer,
    soot_x: Buffer,
    soot_xy: Buffer,
    rate: Buffer,
}

impl FlameFront {
    pub fn new(device: &Device) -> Result<Self> {
        let allocate = |width: u32, height: u32| {
            storage(device, u64::from(width * height * SIZE[2]) * 16, BufferUsages::empty())
        };
        let soot_plane = |height: u32| {
            storage(device, u64::from(VIEW[0] * height * SIZE[2]) * 4, BufferUsages::empty())
        };
        Ok(Self {
            x: Kernel::from_source(device, "along_x", SOURCE),
            y: Kernel::from_source(device, "along_y", SOURCE),
            shade: Kernel::from_source(device, "shade", SOURCE),
            bound: Kernel::from_source(device, "bound", SOURCE),
            proposal: Kernel::from_source(device, "proposal", SOURCE),
            first: allocate(VIEW[0], SIZE[1])?,
            second: allocate(VIEW[0], VIEW[1])?,
            soot_x: soot_plane(SIZE[1])?,
            soot_xy: soot_plane(VIEW[1])?,
            rate: storage(device, 4, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?,
        })
    }

    /// The two intermediate buffers are scratch. Each shutter sample owns
    /// its final optical field, bounds and proposal on the same device.
    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        patch: &Patch,
        fraction: f32,
        parent_origin: DVec3,
        scale: f32,
        meters_per_unit: f32,
    ) -> Result<ResidentVolume> {
        ensure!((0.0..=1.).contains(&fraction));
        ensure!(scale.is_finite() && scale > 0.);
        ensure!(meters_per_unit.is_finite() && meters_per_unit > 0.);
        let min = parent_origin + DVec3::from_array(patch.origin().map(f64::from)) * f64::from(scale);
        let extent = DVec3::from_array(patch.extent().map(f64::from)) * f64::from(scale);
        let inputs = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Flame shutter"),
            contents: bytemuck::cast_slice(&[fraction, scale, meters_per_unit, patch.excitation(fraction)]),
            usage: BufferUsages::UNIFORM,
        });
        let (before, after) = patch.pair();
        let (soot_before, soot_after) = patch.soot_pair();
        self.x.run(
            device,
            encoder,
            VIEW[0] * SIZE[1] * SIZE[2],
            &[
                (0, &inputs),
                (1, before),
                (2, after),
                (3, &self.first),
                (5, soot_before),
                (6, soot_after),
                (7, &self.soot_x),
            ],
        )?;
        self.y.run(
            device,
            encoder,
            VIEW[0] * VIEW[1] * SIZE[2],
            &[(1, &self.first), (3, &self.second), (5, &self.soot_x), (7, &self.soot_xy)],
        )?;
        let bytes = u64::from(2 * CELLS_OUT + BRICKS + 2) * 16;
        let buffer = storage(device, bytes, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        self.shade.run(
            device,
            encoder,
            CELLS_OUT,
            &[(0, &inputs), (1, &self.second), (3, &buffer), (5, &self.soot_xy)],
        )?;
        encoder.clear_buffer(&self.rate, 0, None);
        self.bound.run(device, encoder, BRICKS, &[(3, &buffer), (4, &self.rate)])?;
        self.proposal.run(device, encoder, 1, &[(0, &inputs), (3, &buffer)])?;
        encoder.copy_buffer_to_buffer(&self.rate, 0, &buffer, u64::from(CELLS_OUT) * 16, 4);
        Ok(ResidentVolume {
            min,
            max: min + extent,
            size: VIEW,
            buffer,
            albedo: [0.75, 0.8, 0.88],
        })
    }
}
