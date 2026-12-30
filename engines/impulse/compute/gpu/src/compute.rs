//! Reusable command-encoder primitives. No queue submission or readback in a dispatch.
use crate::storage;
use wgpu::util::DeviceExt;
use wgpu::*;

/// Standalone adapter for benchmarks and headless batch simulation. Applications
/// with an existing device can pass that device to every primitive directly.
pub async fn headless() -> Result<(Device, Queue, AdapterInfo), String> {
    let instance = Instance::new(&InstanceDescriptor::from_env_or_default());
    let adapter = instance
        .request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        })
        .await
        .ok_or_else(|| {
            "no compatible GPU".to_owned()
        })?;
    let (device, queue) = adapter
        .request_device(&DeviceDescriptor::default(), None)
        .await
        .map_err(|err| {
            err.to_string()
        })?;
    Ok((device, queue, adapter.get_info()))
}

pub(crate) fn uniform<T: bytemuck::Pod>(device: &Device, value: &T) -> Buffer {
    device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Impulse parameters"),
        contents: bytemuck::bytes_of(value),
        usage: BufferUsages::UNIFORM,
    })
}

pub fn upload<T: bytemuck::Pod>(device: &Device, data: &[T]) -> Buffer {
    assert!(!data.is_empty() && std::mem::size_of_val(data).is_multiple_of(4));
    device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Impulse storage"),
        contents: bytemuck::cast_slice(data),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })
}

/// Blocking utility for tests, exports and explicit CPU synchronization.
pub fn download<T: bytemuck::Pod>(
    device: &Device,
    queue: &Queue,
    source: &Buffer,
    count: usize,
) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let size = count.checked_mul(std::mem::size_of::<T>()).unwrap() as u64;
    assert!(size > 0 && size <= source.size() && size.is_multiple_of(4));
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("Impulse readback"),
        size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(MapMode::Read, move |status| {
        tx.send(status).unwrap();
    });
    device.poll(Maintain::Wait);
    rx.recv().unwrap().expect("GPU readback failed");
    let view = staging.slice(..).get_mapped_range();
    let result = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    staging.unmap();
    result
}

/// Compute entry point using 256 lanes per workgroup with a linear dispatch.
pub struct Kernel {
    pipeline: ComputePipeline,
    max_groups: u32,
}

impl Kernel {
    pub fn new(device: &Device, source: &str, entry: &str) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some(entry),
            source: ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            max_groups: device.limits().max_compute_workgroups_per_dimension,
        }
    }

    pub fn dispatch(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        count: u32,
        resources: &[(u32, &Buffer)],
    ) {
        let group = self.bind(device, resources);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
        self.run(&mut pass, &group, count);
    }

    pub(crate) fn bind(&self, device: &Device, resources: &[(u32, &Buffer)]) -> BindGroup {
        let entries: Vec<_> = resources
            .iter()
            .map(|(binding, b)| BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        })
    }

    pub(crate) fn run(&self, pass: &mut ComputePass<'_>, group: &BindGroup, count: u32) {
        let groups = count.div_ceil(256);
        assert!(groups > 0 && groups <= self.max_groups);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(groups, 1, 1);
    }
}

struct Level {
    count: u32,
    sums: Buffer,
    offsets: Buffer,
}

/// Hierarchical exclusive u32 prefix sum. Input and output must have exactly
/// count words. Scratch storage is allocated only at construction.
pub struct Scan {
    levels: Vec<Level>,
    block: Kernel,
    add: Kernel,
}

impl Scan {
    pub fn new(device: &Device, mut count: u32) -> Self {
        assert!(count > 0);
        let source = include_str!("scan.wgsl");
        let mut levels = Vec::new();
        loop {
            let groups = count.div_ceil(256);
            levels.push(Level {
                count,
                sums: storage(device, groups as u64 * 4),
                offsets: storage(device, groups as u64 * 4),
            });
            if groups == 1 {
                break;
            }
            count = groups;
        }
        Self {
            levels,
            block: Kernel::new(device, source, "scan"),
            add: Kernel::new(device, source, "add_offsets"),
        }
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        input: &Buffer,
        output: &Buffer,
    ) {
        assert_eq!(input.size(), self.levels[0].count as u64 * 4);
        assert_eq!(output.size(), input.size());
        let mut src = input;
        let mut dst = output;
        for level in &self.levels {
            self.block.dispatch(device, encoder, level.count, &[(0, src), (1, dst), (2, &level.sums)]);
            src = &level.sums;
            dst = &level.offsets;
        }
        for i in (0..self.levels.len() - 1).rev() {
            let level = &self.levels[i];
            let dst = if i == 0 {
                output
            } else {
                &self.levels[i - 1].offsets
            };
            self.add.dispatch(device, encoder, level.count, &[(0, &level.offsets), (1, dst)]);
        }
    }
}

/// Pairwise reduction of f32 products to a single GPU-resident scalar.
pub struct Dot {
    count: u32,
    levels: Vec<Buffer>,
    dot: Kernel,
    sum: Kernel,
}

impl Dot {
    pub fn new(device: &Device, count: u32) -> Self {
        assert!(count > 0);
        let mut groups = count.div_ceil(256);
        let mut levels = Vec::new();
        while groups > 1 {
            levels.push(storage(device, groups as u64 * 4));
            groups = groups.div_ceil(256);
        }
        let source = include_str!("reduce.wgsl");
        Self {
            count,
            levels,
            dot: Kernel::new(device, source, "products"),
            sum: Kernel::new(device, source, "sum_blocks"),
        }
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        a: &Buffer,
        b: &Buffer,
        result: &Buffer,
    ) {
        self.bind(device, a, b, result).encode(encoder);
    }

    pub(crate) fn bind(&self, device: &Device, a: &Buffer, b: &Buffer, result: &Buffer) -> BoundDot<'_> {
        assert_eq!(a.size(), self.count as u64 * 4);
        assert_eq!(b.size(), a.size());
        assert_eq!(result.size(), 4);
        let first = self.levels.first().unwrap_or(result);
        let products = self.dot.bind(device, &[(0, a), (1, b), (2, first)]);
        let mut sums = Vec::with_capacity(self.levels.len());
        for (i, level) in self.levels.iter().enumerate() {
            let next = self.levels.get(i + 1).unwrap_or(result);
            sums.push(self.sum.bind(device, &[(0, level), (2, next)]));
        }
        BoundDot {
            dot: self,
            products,
            sums,
        }
    }
}

/// The same bindings serve every iteration of a Krylov solve.
pub(crate) struct BoundDot<'a> {
    dot: &'a Dot,
    products: BindGroup,
    sums: Vec<BindGroup>,
}

impl BoundDot<'_> {
    pub fn encode(&self, encoder: &mut CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        self.dot.dot.run(&mut pass, &self.products, self.dot.count);
        for (buffer, group) in self.dot.levels.iter().zip(&self.sums) {
            self.dot.sum.run(&mut pass, group, (buffer.size() / 4) as u32);
        }
    }
}
