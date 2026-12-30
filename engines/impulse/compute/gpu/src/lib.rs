//! Optional wgpu compute backend. Can share an application device or run headless.
use wgpu::*;

pub mod adaptive;
mod bins;
pub mod combustion;
pub mod compute;
pub mod density;
pub mod fem;
pub mod grid;
pub mod multigrid;
pub mod particles;
pub mod pcg;
pub mod phase;
pub mod sort;
pub mod sparse;
pub mod sph;

pub const FINE_SIDE: u32 = 384;
pub const RIM_POINTS: u32 = 768;
pub const FINE_SPRAY: u32 = 2048;
pub const SPRAY: u32 = 256;
pub const STEPS: u32 = 96;
pub const CELLS: u64 = 64 * 64 * 64;
pub const SPLASH_TIME: f32 = 0.875;

pub struct Fields {
    states: [Buffer; 2],
    pub particles: Buffer,
    uniform: Buffer,
    pipeline: ComputePipeline,
    groups: [BindGroup; 2],
    fine: bool,
    tick: u32,
    field: Option<Field>,
}

fn storage(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("Impulse field"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Splash,
    Fire,
}

impl Fields {
    pub fn new(device: &Device) -> Self {
        Self::build(device, false)
    }

    /// High resolution water, a moving ejection rim and a larger spray pool.
    pub fn fine_splash(device: &Device) -> Self {
        Self::build(device, true)
    }

    pub fn steps_per_second(&self) -> u32 {
        if self.fine {
            2 * STEPS
        } else {
            STEPS
        }
    }

    fn build(device: &Device, fine: bool) -> Self {
        let (source, slots) = if fine {
            (include_str!("splash.wgsl"), FINE_SPRAY)
        } else {
            (concat!(include_str!("fields.wgsl"), "\n", include_str!("../../../gas/plume.wgsl")), SPRAY)
        };
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Impulse simulation"),
            source: ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &shader,
            entry_point: Some("step"),
            compilation_options: Default::default(),
            cache: None,
        });
        let states = [storage(device, CELLS * 16), storage(device, CELLS * 16)];
        let particles = storage(device, u64::from(slots) * 32);
        let uniform = device.create_buffer(&BufferDescriptor {
            label: None,
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let groups = [0, 1].map(|i| {
            device.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: states[i].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: states[1 - i].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: particles.as_entire_binding(),
                    },
                ],
            })
        });
        Self {
            states,
            particles,
            uniform,
            pipeline,
            groups,
            fine,
            tick: 0,
            field: None,
        }
    }

    pub fn current(&self) -> &Buffer {
        &self.states[(self.tick % 2) as usize]
    }

    pub fn advance(&mut self, device: &Device, queue: &Queue, field: Field, end: u32) {
        assert!(end >= self.tick, "create a fresh field to seek backwards");
        assert!(*self.field.get_or_insert(field) == field, "water and fire use different field layouts");
        assert!(!self.fine || field == Field::Splash, "fine fields require water");
        let hz = self.steps_per_second() as f32;
        while self.tick < end {
            let data = [self.tick as f32 / hz, 1.0 / hz, field as u32 as f32, SPLASH_TIME];
            queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
            let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.groups[(self.tick % 2) as usize], &[]);
                let cells = match field {
                    Field::Splash if self.fine => FINE_SIDE * FINE_SIDE,
                    Field::Splash => 192 * 192,
                    Field::Fire => CELLS as u32,
                };
                pass.dispatch_workgroups(cells / 64, 1, 1);
            }
            queue.submit([encoder.finish()]);
            self.tick += 1;
        }
    }
}
