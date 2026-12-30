//! Native-only setup and blocking readback. The renderer itself never waits for a frame.
use anyhow::{Context, Result, ensure};
use image::RgbaImage;
use wgpu::*;

pub struct Headless {
    pub device: Device,
    pub queue: Queue,
    pub info: AdapterInfo,
}

impl Headless {
    pub async fn open() -> Result<Self> {
        Self::request(InstanceDescriptor::from_env_or_default(), Features::empty()).await
    }

    #[cfg(feature = "rt")]
    pub async fn open_rt() -> Result<Self> {
        let descriptor = InstanceDescriptor {
            backends: Backends::VULKAN,
            ..InstanceDescriptor::from_env_or_default()
        };
        Self::request(descriptor, crate::raytracing::REQUIRED).await
    }

    async fn request(descriptor: InstanceDescriptor, required: Features) -> Result<Self> {
        let instance = Instance::new(&descriptor);
        let adapter = instance
            .request_adapter(&RequestAdapterOptions {
                power_preference: PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("no GPU adapter available")?;
        let missing = required - adapter.features();
        ensure!(missing.is_empty(), "{} lacks {missing:?}", adapter.get_info().name);
        let mut limits = Limits::default();
        if !required.is_empty() {
            // A 4K auxiliary film uses roughly 1 GiB. Negotiating a higher
            // ceiling does not allocate memory for ordinary RT previews.
            let available = adapter.limits();
            limits.max_storage_buffers_per_shader_stage =
                available.max_storage_buffers_per_shader_stage.min(9);
            limits.max_buffer_size = available.max_buffer_size.min(1 << 30);
            limits.max_storage_buffer_binding_size =
                available.max_storage_buffer_binding_size.min(limits.max_buffer_size as u32);
        }
        let options = DeviceDescriptor {
            required_limits: limits,
            required_features: required | (adapter.features() & Features::TIMESTAMP_QUERY),
            ..DeviceDescriptor::default()
        };
        let (device, queue) = adapter.request_device(&options, None).await?;
        Ok(Self {
            device,
            queue,
            info: adapter.get_info(),
        })
    }

    pub fn read(&self, port: &crate::Viewport) -> Result<RgbaImage> {
        read(&self.device, &self.queue, port)
    }
}

pub fn read(device: &Device, queue: &Queue, port: &crate::Viewport) -> Result<RgbaImage> {
    let source = port.texture().context("viewport has not been rendered")?;
    read_texture(device, queue, source)
}

pub fn read_texture(device: &Device, queue: &Queue, source: &Texture) -> Result<RgbaImage> {
    let size = source.size();
    ensure!(source.format() == TextureFormat::Rgba8Unorm, "expected RGBA8 output");
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
    let copy = crate::gpu::readback::Pending::encode(device, &mut encoder, source)?;
    queue.submit([encoder.finish()]);
    let pixels = copy.unpack(device)?;
    RgbaImage::from_raw(size.width, size.height, pixels).context("invalid row layout")
}

/// Native-format pixels in top-down rows without wgpu padding.
pub struct Inspection {
    pub plan: crate::graph::Plan<crate::gpu::schedule::Stage, crate::gpu::schedule::Target>,
    pub buffers: std::collections::BTreeMap<&'static str, Vec<u8>>,
    /// GPU object values are one-based instance rows. Zero is the background.
    pub objects: Vec<crate::NodeId>,
}

impl Headless {
    pub fn inspect(
        &self,
        renderer: &crate::Renderer,
        scene: &crate::Scene,
        view: &crate::View,
        size: [u32; 2],
    ) -> Result<Inspection> {
        let mut port = crate::Viewport::default();
        port.copies = Some(Default::default());
        renderer.render(scene, view, size, &mut port)?;
        let mut buffers = std::collections::BTreeMap::new();
        for (key, pending) in port.copies.take().unwrap() {
            buffers.insert(key, pending.unpack(&self.device)?);
        }
        let mut objects = Vec::new();
        for draw in scene.draws() {
            objects.push(draw.id);
        }
        Ok(Inspection {
            plan: port.plan().unwrap().clone(),
            buffers,
            objects,
        })
    }

    /// Warm caches, time one frame on the GPU, then wait for the measurement only.
    pub fn profile(
        &self,
        renderer: &crate::Renderer,
        scene: &crate::Scene,
        view: &crate::View,
        size: [u32; 2],
        port: &mut crate::Viewport,
    ) -> Result<Vec<(&'static str, f64)>> {
        ensure!(
            self.device.features().contains(Features::TIMESTAMP_QUERY),
            "GPU timestamps unavailable"
        );
        renderer.render(scene, view, size, port)?;
        let count = 2 * port.plan().unwrap().passes.len() as u32;
        let set = self.device.create_query_set(&QuerySetDescriptor {
            label: Some("Prism pass times"),
            ty: QueryType::Timestamp,
            count,
        });
        renderer.render_with_timestamps(scene, view, size, port, Some(&set))?;
        let bytes = count as u64 * 8;
        let buffer = |usage| {
            self.device.create_buffer(&BufferDescriptor {
                label: Some("Pass timings"),
                size: bytes,
                usage,
                mapped_at_creation: false,
            })
        };
        let resolve = buffer(BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC);
        let result = buffer(BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&set, 0..count, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &result, 0, bytes);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        result.slice(..).map_async(MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        self.device.poll(Maintain::Wait);
        rx.recv()??;
        let data = result.slice(..).get_mapped_range();
        let ms = self.queue.get_timestamp_period() as f64 / 1e6;
        let mut rows = Vec::new();
        for (step, pair) in port.plan().unwrap().passes.iter().zip(data.as_chunks::<16>().0) {
            let start = u64::from_le_bytes(pair[..8].try_into()?);
            let end = u64::from_le_bytes(pair[8..].try_into()?);
            rows.push((step.name, end.saturating_sub(start) as f64 * ms));
        }
        Ok(rows)
    }
}
