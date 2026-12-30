//! Tiled, indirect path queues. Each dispatch consumes only surviving rays.
use super::*;

// Keep both queues under the original 52 MiB payload budget.
const MAX_RAYS: u32 = 121_664;
const STRIDE: u64 = 224;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    #[default]
    Megakernel,
    Wavefront,
    /// Compact material and shadow queues with optical path completion.
    /// Mesh emitters and spectral panel visibility use the general wavefront.
    Specialized,
}

pub(super) struct Scheduler {
    generate: ComputePipeline,
    advance: ComputePipeline,
    develop: ComputePipeline,
    queues: [Buffer; 2],
    dispatch: Buffer,
    capacity: u32,
}

impl PathTracer {
    /// The wavefront experiment currently supports fixed-sample beauty only.
    pub fn set_backend(&mut self, backend: Backend) -> Result<()> {
        if backend == self.backend {
            return Ok(());
        }
        if backend != Backend::Megakernel {
            ensure!(self.light_passes.is_none(), "disable light paths before selecting wavefront");
            ensure!(
                self.resampling == Resampling::Off,
                "disable resampling before switching to wavefront"
            );
            ensure!(
                self.device.limits().max_storage_buffers_per_shader_stage >= 9,
                "wavefront needs nine storage buffer bindings"
            );
            ensure!(self.sampling.is_none(), "disable auxiliary film before switching to wavefront");
        }
        self.backend = backend;
        self.scheduler = None;
        self.specialized = None;
        self.reset();
        Ok(())
    }

    /// The selected execution path from the last dispatch.
    pub fn active_backend(&self) -> Backend {
        if self.specialized.is_some() {
            return Backend::Specialized;
        }
        if self.scheduler.is_some() {
            return Backend::Wavefront;
        }
        Backend::Megakernel
    }

    pub fn queue_bytes(&self) -> u64 {
        if let Some(schedule) = &self.specialized {
            return schedule.bytes();
        }
        match &self.scheduler {
            Some(s) => 2 * s.queues[0].size() + s.dispatch.size(),
            None => 0,
        }
    }
}

impl Scheduler {
    pub fn covers(&self, pixels: u32) -> bool {
        pixels.min(MAX_RAYS) <= self.capacity
    }

    pub fn new(device: &Device, shader: &ShaderModule, pixels: u32) -> Result<Self> {
        let capacity = pixels.min(MAX_RAYS);
        let size = 16 + u64::from(capacity) * STRIDE;
        ensure!(
            size <= u64::from(device.limits().max_storage_buffer_binding_size),
            "wavefront queue exceeds storage limit"
        );
        let pipeline = |name| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let queues = std::array::from_fn(|_| {
            device.create_buffer(&BufferDescriptor {
                label: Some("Wavefront ray queue"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let dispatch = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Live workgroups"),
            contents: bytemuck::cast_slice(&[0u32, 1, 1]),
            usage: BufferUsages::COPY_DST | BufferUsages::INDIRECT,
        });
        Ok(Self {
            generate: pipeline("generate"),
            advance: pipeline("advance"),
            develop: pipeline("develop"),
            queues,
            dispatch,
            capacity,
        })
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        resources: &[BindGroupEntry<'_>],
        size: [u32; 2],
        frame: &Frame,
    ) {
        let [width, height] = size;
        let group = |pipeline: &ComputePipeline, indices: &[usize], extra: &[BindGroupEntry<'_>]| {
            let mut entries = Vec::new();
            for &i in indices {
                entries.push(resources[i].clone());
            }
            entries.extend_from_slice(extra);
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Wavefront resources"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let bind = |i: usize| {
            group(
                &self.advance,
                &[0, 1, 2, 3, 5, 6, 7, 8, 9, 10],
                &[
                    BindGroupEntry {
                        binding: 11,
                        resource: self.queues[i].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 12,
                        resource: self.queues[1 - i].as_entire_binding(),
                    },
                ],
            )
        };
        let steps = [bind(0), bind(1)];
        for base in (0..width * height).step_by(self.capacity as usize) {
            let n = self.capacity.min(width * height - base);
            let tile = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Pixel range"),
                contents: bytemuck::cast_slice(&[width, height, base, n]),
                usage: BufferUsages::UNIFORM,
            });
            let initial = group(
                &self.generate,
                &[1, 5],
                &[
                    BindGroupEntry {
                        binding: 11,
                        resource: self.queues[0].as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 13,
                        resource: tile.as_entire_binding(),
                    },
                ],
            );
            for _ in 0..frame.count {
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.generate);
                    pass.set_bind_group(0, &initial, &[]);
                    pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
                }
                for depth in 0..=frame.bounces {
                    let i = (depth % 2) as usize;
                    let next = &self.queues[1 - i];
                    encoder.clear_buffer(next, 0, Some(8));
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.advance);
                        pass.set_bind_group(0, &steps[i], &[]);
                        if depth == 0 {
                            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
                        } else {
                            pass.dispatch_workgroups_indirect(&self.dispatch, 0);
                        }
                    }
                    if depth < frame.bounces {
                        encoder.copy_buffer_to_buffer(next, 4, &self.dispatch, 0, 4);
                    }
                }
            }
        }
        let resolve = group(&self.develop, &[1, 4, 5], &[]);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.develop);
        pass.set_bind_group(0, &resolve, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
}
