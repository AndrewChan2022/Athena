//! GPU texture snapshots with same-size mip replacement. Per-corner UVs are independent of the vertex
//! colour, motion identifiers and geometry acceleration data.
use super::PathTracer;
use crate::{NodeId, Scene};
use anyhow::{Result, ensure};
use exr::prelude::f16;
use image::{Rgba32FImage, RgbaImage};
use std::{
    collections::{BTreeMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    path::Path,
};
use wgpu::{Device, Extent3d, Queue, TextureView};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Encoding {
    Srgb,
    Linear,
}

#[derive(Debug, Clone, Copy, Hash)]
pub struct ImageId {
    index: usize,
    signature: u64,
}

struct Image {
    pixels: Rgba32FImage,
    encoding: Encoding,
    signature: u64,
}

/// Colour multiplies the linear base. Scalar maps replace the corresponding
/// constant using the red channel. Normals are tangent-space +Y. Height is
/// measured in world units from black to white.
#[derive(Clone, Copy, Default)]
pub struct MaterialMaps {
    pub color: Option<ImageId>,
    pub roughness: Option<ImageId>,
    pub metallic: Option<ImageId>,
    pub normal: Option<ImageId>,
    pub bump: Option<(ImageId, f32)>,
}

struct Mapping {
    maps: MaterialMaps,
    uv: Vec<[f32; 2]>,
    signature: u32,
}

#[derive(Default)]
pub struct TextureSet {
    images: Vec<Image>,
    bindings: BTreeMap<NodeId, Mapping>,
}

impl TextureSet {
    pub fn load(&mut self, file: &Path, encoding: Encoding) -> Result<ImageId> {
        let image = image::open(file)?;
        self.insert_float(image.into_rgba32f(), encoding)
    }

    pub fn insert(&mut self, pixels: RgbaImage, encoding: Encoding) -> Result<ImageId> {
        self.insert_float(image::DynamicImage::ImageRgba8(pixels).into_rgba32f(), encoding)
    }

    /// Scene-linear floating point inputs, including radiance above one.
    pub fn insert_hdr(&mut self, pixels: Rgba32FImage) -> Result<ImageId> {
        self.insert_float(pixels, Encoding::Linear)
    }

    fn insert_float(&mut self, pixels: Rgba32FImage, encoding: Encoding) -> Result<ImageId> {
        for value in pixels.as_raw() {
            ensure!(value.is_finite() && (0.0..=65504.).contains(value), "invalid HDR texel");
            ensure!(encoding == Encoding::Linear || *value <= 1., "expected normalized sRGB");
        }
        ensure!(pixels.width() > 0 && pixels.height() > 0, "empty map");
        let mut hash = DefaultHasher::new();
        encoding.hash(&mut hash);
        pixels.dimensions().hash(&mut hash);
        bytemuck::cast_slice::<_, u8>(pixels.as_raw()).hash(&mut hash);
        let signature = hash.finish();
        let index = self.images.len();
        self.images.push(Image {
            pixels,
            encoding,
            signature,
        });
        Ok(ImageId {
            index,
            signature,
        })
    }

    /// One UV per triangle corner in Mesh::vertices order, with row zero
    /// at v=0. Integer tiles repeat. A seam may use two distinct coordinates.
    pub fn bind(&mut self, node: NodeId, uv: Vec<[f32; 2]>, maps: MaterialMaps) -> Result<()> {
        ensure!(!uv.is_empty() && uv.len().is_multiple_of(3), "expected UV triangles");
        self.register(node, uv, maps)
    }

    /// The stream supplies two IEEE half floats in each corner's colour word.
    /// The object-ID word stays independent. Triangle count/order may change.
    pub fn bind_stream(&mut self, node: NodeId, maps: MaterialMaps) -> Result<()> {
        self.register(node, Vec::new(), maps)
    }

    fn register(&mut self, node: NodeId, uv: Vec<[f32; 2]>, maps: MaterialMaps) -> Result<()> {
        for value in uv.iter().flatten() {
            ensure!(value.is_finite() && value.abs() <= 1e6, "invalid texture coordinates");
        }
        let mut hash = DefaultHasher::new();
        let (height, _) = maps.bump.unzip();
        let ids = [maps.color, maps.roughness, maps.metallic, maps.normal, height];
        // UVs alone define the tangent frame for anisotropic reflection.
        for (slot, id) in ids.into_iter().enumerate() {
            if let Some(id) = id {
                let Some(image) = self.images.get(id.index) else {
                    anyhow::bail!("unknown texture");
                };
                ensure!(image.signature == id.signature, "texture belongs to another set");
                ensure!(slot == 0 || image.encoding == Encoding::Linear, "data maps must be linear");
                slot.hash(&mut hash);
                id.signature.hash(&mut hash);
            }
        }
        if let Some((_, strength)) = maps.bump {
            ensure!(strength.is_finite(), "invalid height scale");
            strength.to_bits().hash(&mut hash);
        }
        bytemuck::cast_slice::<_, u8>(&uv).hash(&mut hash);
        self.bindings.insert(
            node,
            Mapping {
                maps,
                uv,
                signature: hash.finish() as u32,
            },
        );
        Ok(())
    }
}

type Texel = [f32; 4];
type Word = [u32; 4];

fn decode(pixel: &image::Rgba<f32>, encoding: Encoding) -> Texel {
    let mut out = pixel.0;
    if encoding == Encoding::Srgb {
        for v in &mut out[..3] {
            *v = if *v <= 0.04045 {
                *v / 12.92
            } else {
                ((*v + 0.055) / 1.055).powf(2.4)
            };
        }
    }
    out
}

// Area-weighted box reduction for odd and non-square images as well as powers of two.
fn reduce(src: &[Texel], size: [u32; 2], next: [u32; 2]) -> Vec<Texel> {
    let [w, h] = size;
    let [nw, nh] = next;
    let mut dst = Vec::with_capacity((nw * nh) as usize);
    for y in 0..nh {
        for x in 0..nw {
            let mut total = glam::Vec4::ZERO;
            for j in y * h / nh..((y + 1) * h).div_ceil(nh) {
                let dy = ((j + 1) * nh).min((y + 1) * h) - (j * nh).max(y * h);
                for i in x * w / nw..((x + 1) * w).div_ceil(nw) {
                    let dx = ((i + 1) * nw).min((x + 1) * w) - (i * nw).max(x * w);
                    total += glam::Vec4::from(src[(j * w + i) as usize]) * (dx * dy) as f32;
                }
            }
            dst.push((total / (w * h) as f32).to_array());
        }
    }
    dst
}

fn pack(pixel: Texel) -> [u32; 2] {
    let halves = pixel.map(f16::from_f32).map(f16::to_bits).map(u32::from);
    [halves[0] | halves[1] << 16, halves[2] | halves[3] << 16]
}

fn append_image(words: &mut Vec<Word>, image: &Image, limit: usize) -> Result<u32> {
    let first = words.len();
    let mut size = [image.pixels.width(), image.pixels.height()];
    ensure!(size.into_iter().max().unwrap() <= 32768, "texture dimension too large");
    let levels = size[0].max(size[1]).ilog2() + 1;
    ensure!(first + levels as usize + image.pixels.len() / 8 <= limit, "texture atlas too large");
    words.resize(first + levels as usize, [0; 4]);
    let mut pixels = Vec::with_capacity(image.pixels.len() / 4);
    for pixel in image.pixels.pixels() {
        pixels.push(decode(pixel, image.encoding));
    }
    for level in 0..levels {
        ensure!(words.len() + pixels.len().div_ceil(2) <= limit, "texture atlas too large");
        words[first + level as usize] = [words.len() as u32, size[0], size[1], levels];
        for pair in pixels.chunks(2) {
            let [a, b] = pack(pair[0]);
            let [c, d] = pack(pair.get(1).copied().unwrap_or_default());
            words.push([a, b, c, d]);
        }
        if level + 1 < levels {
            let next = [(size[0] / 2).max(1), (size[1] / 2).max(1)];
            pixels = reduce(&pixels, size, next);
            size = next;
        }
    }
    Ok(first as u32)
}

struct Region {
    offset: u32,
    signature: u64,
    dimensions: (u32, u32),
    encoding: Encoding,
    users: Vec<NodeId>,
}

pub(super) struct Atlas {
    texture: wgpu::Texture,
    headers: Vec<Word>,
    regions: BTreeMap<usize, Region>,
    pub view: TextureView,
    pub nodes: u32,
    counts: BTreeMap<NodeId, usize>,
}

impl Atlas {
    pub(super) fn build(device: &Device, queue: &Queue, set: &TextureSet) -> Result<Self> {
        // A sampled integer texture leaves the wavefront backend's nine
        // storage-buffer bindings free. All indices address 16-byte words.
        let side = device.limits().max_texture_dimension_2d.min(16384) as usize;
        let limit = (side * side).min(device.limits().max_buffer_size as usize / 16);
        let nodes = match set.bindings.keys().next_back() {
            Some(id) => id.0 as usize + 1,
            None => 0,
        };
        ensure!(nodes <= limit.min(1 << 20), "texture node table too large");
        let mut words = vec![[0; 4]; nodes.max(1)];
        let mut regions = BTreeMap::<usize, Region>::new();
        let mut counts = BTreeMap::new();
        for (&id, binding) in &set.bindings {
            let m = binding.maps;
            let mut resolve = |key: Option<ImageId>| -> Result<u32> {
                let Some(key) = key else {
                    return Ok(0);
                };
                let image = &set.images[key.index];
                let region = match regions.entry(key.index) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => entry.insert(Region {
                        offset: append_image(&mut words, image, limit)?,
                        signature: image.signature,
                        dimensions: image.pixels.dimensions(),
                        encoding: image.encoding,
                        users: Vec::new(),
                    }),
                };
                if region.users.last() != Some(&id) {
                    region.users.push(id);
                }
                Ok(region.offset)
            };
            let maps =
                [resolve(m.color)?, resolve(m.roughness)?, resolve(m.metallic)?, resolve(m.normal)?];
            let (bump, scale) = match m.bump {
                Some((key, scale)) => (resolve(Some(key))?, scale.to_bits()),
                None => (0, 0),
            };
            let triangles = binding.uv.len() / 3;
            ensure!(words.len() + 1 + triangles * 2 <= limit, "texture coordinates too large");
            let flag = if triangles == 0 {
                1 << 31
            } else {
                0
            };
            words[id.0 as usize] = [words.len() as u32 | flag, binding.signature, bump, scale];
            words.push(maps);
            for [a, b, c] in binding.uv.as_chunks::<3>().0 {
                words.push([a[0].to_bits(), b[0].to_bits(), c[0].to_bits(), 0]);
                words.push([a[1].to_bits(), b[1].to_bits(), c[1].to_bits(), 0]);
            }
            counts.insert(id, binding.uv.len());
        }
        let width = words.len().min(side).next_power_of_two().min(side);
        let height = words.len().div_ceil(width);
        words.resize(width * height, [0; 4]);
        let size = Extent3d {
            width: width as u32,
            height: height as u32,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Prism linear texture atlas"),
            size,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            mip_level_count: 1,
            sample_count: 1,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            bytemuck::cast_slice(&words),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width as u32 * 16),
                rows_per_image: None,
            },
            size,
        );
        Ok(Self {
            view: texture.create_view(&Default::default()),
            texture,
            headers: words[..nodes].to_vec(),
            regions,
            nodes: nodes as u32,
            counts,
        })
    }
}

// A suballocation may start midway through a row. Send at most three
// rectangular writes, leaving adjacent allocations untouched.
fn write_range(queue: &Queue, texture: &wgpu::Texture, mut offset: u32, mut words: &[Word]) {
    let stride = texture.width();
    while !words.is_empty() {
        let x = offset % stride;
        let width = (stride - x).min(words.len() as u32);
        let height = if width == stride {
            words.len() as u32 / stride
        } else {
            1
        };
        let count = (width * height) as usize;
        let mut target = texture.as_image_copy();
        target.origin.x = x;
        target.origin.y = offset / stride;
        queue.write_texture(
            target,
            bytemuck::cast_slice(&words[..count]),
            wgpu::TexelCopyBufferLayout {
                bytes_per_row: Some(width * 16),
                ..Default::default()
            },
            Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        words = &words[count..];
        offset += count as u32;
    }
}

impl PathTracer {
    /// Update only one image pyramid and the material IDs of its users.
    /// The handle refers to the original allocation, including after edits.
    pub fn update_texture(&mut self, id: ImageId, pixels: Rgba32FImage) -> Result<()> {
        let atlas = &mut self.textures;
        let region =
            atlas.regions.get(&id.index).ok_or_else(|| anyhow::anyhow!("texture is not bound"))?;
        ensure!(
            region.signature == id.signature && region.dimensions == pixels.dimensions(),
            "texture allocation mismatch"
        );
        let mut replacement = TextureSet::default();
        let updated = replacement.insert_float(pixels, region.encoding)?;
        let mut words = Vec::new();
        append_image(&mut words, &replacement.images[0], usize::MAX)?;
        for i in 0..words[0][3] as usize {
            words[i][0] += region.offset;
        }
        write_range(&self.queue, &atlas.texture, region.offset, &words);
        for node in &region.users {
            let header = &mut atlas.headers[node.0 as usize];
            let mut hash = DefaultHasher::new();
            (header[1], id.index, updated.signature).hash(&mut hash);
            header[1] = hash.finish() as u32;
            write_range(&self.queue, &atlas.texture, node.0, std::slice::from_ref(header));
        }
        self.reset();
        Ok(())
    }

    /// Replace the GPU snapshot. Geometry and BLAS caches survive.
    pub fn set_textures(&mut self, set: &TextureSet) -> Result<()> {
        self.textures = Atlas::build(&self.device, &self.queue, set)?;
        self.reset();
        Ok(())
    }

    pub(super) fn validate_uvs(&self, scene: &Scene) -> Result<()> {
        if self.textures.nodes != 0 {
            for draw in scene.draws() {
                if let Some(count) = self.textures.counts.get(&draw.id) {
                    let mesh = &scene.meshes()[draw.mesh.index()];
                    let stream = self.cache.streams.get(&mesh.revision);
                    if *count == 0 {
                        ensure!(
                            matches!(stream, Some(s) if !s.instanced),
                            "expected resident UV triangle stream"
                        );
                    } else {
                        let corners = match stream {
                            Some(s) if !s.instanced => s.vertices.size() as usize / 32,
                            _ => mesh.vertices().len(),
                        };
                        ensure!(corners == *count, "UV count differs from mesh corner count");
                    }
                }
            }
        }
        Ok(())
    }
}
