//! Keep graph history on the solver clock. Each sample writes a scratch
//! graph, and only a checkpoint can swap it into the next history.
use super::reconstruction::{TRACKING, buffer};
use impulse_fields::compute::Kernel;
use wgpu::util::DeviceExt;
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device};

pub struct Topology {
    nominate: Kernel,
    reconcile: Kernel,
    previous: Buffer,
    current: Buffer,
    proposals: Buffer,
    winners: Buffer,
    count: u32,
}

pub struct Sample<'a> {
    pub layout: &'a Buffer,
    pub field: &'a Buffer,
    pub motion: &'a Buffer,
    pub raw: &'a Buffer,
    pub tracked: &'a Buffer,
    pub phase: f32,
}

impl Topology {
    pub fn new(d: &Device, count: u32) -> Self {
        assert!(count <= 1 << 22);
        let shader = TRACKING;
        let n = u64::from(count);
        Self {
            nominate: Kernel::new(d, shader, "nominate"),
            reconcile: Kernel::new(d, shader, "reconcile"),
            previous: buffer(d, n * 32),
            current: buffer(d, n * 32),
            proposals: buffer(d, n * 4),
            winners: buffer(d, n * 4),
            count,
        }
    }

    pub fn encode(&self, d: &Device, e: &mut CommandEncoder, sample: Sample<'_>) {
        let birth = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Surface birth sample"),
            contents: bytemuck::bytes_of(&sample.phase),
            usage: BufferUsages::UNIFORM,
        });
        let args = [
            (0, sample.layout),
            (3, sample.raw),
            (7, sample.motion),
            (8, &self.previous),
            (9, &self.proposals),
            (10, &self.winners),
            (2, sample.tracked),
            (11, &self.current),
            (12, &birth),
            (1, sample.field),
        ];
        e.clear_buffer(&self.winners, 0, None);
        self.nominate.dispatch(d, e, self.count, &args[..6]);
        self.reconcile.dispatch(d, e, self.count, &args);
    }

    pub fn commit(&mut self) {
        std::mem::swap(&mut self.previous, &mut self.current);
    }

    /// Last accepted graph on the simulation clock.
    pub fn committed(&self) -> &Buffer {
        &self.previous
    }

    /// Scratch graph for the current sample, before commit.
    pub fn candidate(&self) -> &Buffer {
        &self.current
    }
}
