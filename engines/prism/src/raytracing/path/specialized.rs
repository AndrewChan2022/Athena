//! GPU-generated material, shadow and continuation lists for opaque paths.
use super::*;

const TILE: u32 = 230_400;
const STRIDE: u64 = 128;
const HEADER: u64 = 96;
const RECORD: u64 = 16;

pub(super) fn eligible(optics: &[[f32; 8]]) -> bool {
    optics.iter().all(|row| {
        matches!(row[0], 0. | 1. | 4. | 6.)
    })
}

pub(super) struct Scheduler {
    primary: ComputePipeline,
    intersect: ComputePipeline,
    diffuse: ComputePipeline,
    glossy: ComputePipeline,
    visibility: ComputePipeline,
    optical: Option<ComputePipeline>,
    develop: ComputePipeline,
    jobs: Buffer,
    indirect: Buffer,
    capacity: u32,
}

impl Scheduler {
    pub fn covers(&self, pixels: u32, optical: bool) -> bool {
        pixels.min(TILE) <= self.capacity && (!optical || self.optical.is_some())
    }

    pub fn bytes(&self) -> u64 {
        self.jobs.size() + self.indirect.size()
    }

    pub fn new(device: &Device, shader: &ShaderModule, pixels: u32, optical: bool) -> Result<Self> {
        let capacity = pixels.min(TILE);
        let size = HEADER + u64::from(capacity) * STRIDE;
        ensure!(size <= u64::from(device.limits().max_storage_buffer_binding_size),
            "specialized wavefront queue exceeds storage limit");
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
        let jobs = device.create_buffer(&BufferDescriptor {
            label: Some("Opaque paths and work lists"),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let indirect = device.create_buffer(&BufferDescriptor {
            label: Some("Opaque workgroup counts"),
            size: HEADER,
            usage: BufferUsages::COPY_DST | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        Ok(Self {
            primary: pipeline("opaque_primary"),
            intersect: pipeline("path_hit"),
            diffuse: pipeline("shade_diffuse"),
            glossy: pipeline("shade_glossy"),
            visibility: pipeline("shadow_visibility"),
            optical: optical.then(|| {
                pipeline("optical_suffix")
            }),
            develop: pipeline("develop"),
            jobs,
            indirect,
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
        optical: bool,
    ) {
        let group = |pipeline: &ComputePipeline, indices: &[usize], tile: Option<&Buffer>| {
            let mut entries = Vec::new();
            for &index in indices {
                entries.push(resources[index].clone());
            }
            if let Some(tile) = tile {
                entries.push(BindGroupEntry {
                    binding: if pipeline == &self.primary {
                        13
                    } else {
                        17
                    },
                    resource: tile.as_entire_binding(),
                });
            }
            if pipeline != &self.develop {
                entries.push(BindGroupEntry {
                    binding: 16,
                    resource: self.jobs.as_entire_binding(),
                });
            }
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Opaque wavefront resources"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let intersect = &[0, 1, 2, 3, 5, 6, 7, 8, 10];
        let shading = &[0, 1, 2, 3, 5, 6, 7, 8, 9, 10];
        let mut suffixes = Vec::new();
        if optical {
            let pipeline = self.optical.as_ref().unwrap();
            for list in [2u32, 3] {
                let selector = device.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("Optical work list"),
                    contents: bytemuck::cast_slice(&[list, 0, 0, 0]),
                    usage: BufferUsages::UNIFORM,
                });
                suffixes.push(group(pipeline, shading, Some(&selector)));
            }
        }
        let next = group(&self.intersect, intersect, None);
        let diffuse = group(&self.diffuse, shading, None);
        let glossy = group(&self.glossy, shading, None);
        let visibility = group(&self.visibility, &[0, 5], None);
        let [width, height] = size;
        for base in (0..width * height).step_by(self.capacity as usize) {
            let n = self.capacity.min(width * height - base);
            let tile = device.create_buffer_init(&util::BufferInitDescriptor {
                label: Some("Opaque pixel range"),
                contents: bytemuck::cast_slice(&[width, height, base, n]),
                usage: BufferUsages::UNIFORM,
            });
            let first = group(&self.primary, intersect, Some(&tile));
            for _ in 0..frame.count {
                for depth in 0..=frame.bounces {
                    // Preserve the continuation count until intersection consumes it.
                    encoder.clear_buffer(&self.jobs, 0, Some(5 * RECORD));
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        if depth == 0 {
                            pass.set_pipeline(&self.primary);
                            pass.set_bind_group(0, &first, &[]);
                            pass.dispatch_workgroups(n.div_ceil(64), 1, 1);
                        } else {
                            pass.set_pipeline(&self.intersect);
                            pass.set_bind_group(0, &next, &[]);
                            pass.dispatch_workgroups_indirect(&self.indirect, 5 * RECORD);
                        }
                    }
                    if depth == frame.bounces && frame.grid_size[0] == 0 {
                        break;
                    }
                    let lanes = if optical {
                        4
                    } else {
                        2
                    };
                    encoder.copy_buffer_to_buffer(&self.jobs, 0, &self.indirect, 0, lanes * RECORD);
                    encoder.clear_buffer(&self.jobs, 5 * RECORD, Some(RECORD));
                    {
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.diffuse);
                        pass.set_bind_group(0, &diffuse, &[]);
                        pass.dispatch_workgroups_indirect(&self.indirect, 0);
                        pass.set_pipeline(&self.glossy);
                        pass.set_bind_group(0, &glossy, &[]);
                        pass.dispatch_workgroups_indirect(&self.indirect, RECORD);
                        if optical {
                            pass.set_pipeline(self.optical.as_ref().unwrap());
                            for (index, group) in suffixes.iter().enumerate() {
                                pass.set_bind_group(0, group, &[]);
                                pass.dispatch_workgroups_indirect(&self.indirect, (2 + index as u64) * RECORD);
                            }
                        }
                    }
                    encoder.copy_buffer_to_buffer(&self.jobs, 4 * RECORD, &self.indirect, 4 * RECORD, 2 * RECORD);
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.visibility);
                    pass.set_bind_group(0, &visibility, &[]);
                    pass.dispatch_workgroups_indirect(&self.indirect, 4 * RECORD);
                }
            }
        }
        let resolve = group(&self.develop, &[1, 4, 5], None);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.develop);
        pass.set_bind_group(0, &resolve, &[]);
        pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
    }
}
