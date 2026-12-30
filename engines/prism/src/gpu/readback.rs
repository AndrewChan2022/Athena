//! Record a copy before the next pass can reuse a transient texture.
use anyhow::{Result, ensure};
use wgpu::*;

pub(crate) struct Pending {
    pub buffer: Buffer,
    pub row: usize,
    pub stride: usize,
    pub height: usize,
}

impl Pending {
    pub fn encode(device: &Device, encoder: &mut CommandEncoder, source: &Texture) -> Result<Self> {
        if source.sample_count() == 4 {
            return super::unpack::samples(device, encoder, source);
        }
        let size = source.size();
        let aspect = if source.format() == TextureFormat::Depth32Float {
            TextureAspect::DepthOnly
        } else {
            TextureAspect::All
        };
        let bytes = source
            .format()
            .block_copy_size(Some(aspect))
            .ok_or_else(|| {
                anyhow::anyhow!("unsupported format {:?}", source.format())
            })?;
        let row = size.width * bytes;
        let stride = row.next_multiple_of(COPY_BYTES_PER_ROW_ALIGNMENT);
        let length = u64::from(stride) * u64::from(size.height);
        ensure!(length <= device.limits().max_buffer_size, "readback exceeds device limit");
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("Prism readback"),
            size: length,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut src = source.as_image_copy();
        src.aspect = aspect;
        encoder.copy_texture_to_buffer(
            src,
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride),
                    rows_per_image: None,
                },
            },
            size,
        );
        Ok(Self {
            buffer,
            row: row as usize,
            stride: stride as usize,
            height: size.height as usize,
        })
    }

    pub fn unpack(self, device: &Device) -> Result<Vec<u8>> {
        let (tx, rx) = std::sync::mpsc::channel();
        self.buffer.slice(..).map_async(MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(Maintain::Wait);
        rx.recv()??;
        let data = self.buffer.slice(..).get_mapped_range();
        let mut pixels = Vec::with_capacity(self.row * self.height);
        for chunk in data.chunks_exact(self.stride) {
            pixels.extend_from_slice(&chunk[..self.row]);
        }
        drop(data);
        self.buffer.unmap();
        Ok(pixels)
    }
}
