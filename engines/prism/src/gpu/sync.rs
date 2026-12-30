//! Persistent geometry and instance streams. Revisions travel with snapshots.
use super::lines;
use crate::{Scene, Vertex, View, scene::Draw};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, Vec3};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, Queue};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, PartialEq)]
pub(super) struct Instance {
    transform: [[f32; 4]; 4],
    color: [f32; 4],
    surface: [f32; 4],
}

impl Instance {
    fn from_draw(draw: &Draw, view: &View) -> Self {
        let m = draw.material;
        let color = Vec3::from(m.color.map(|v| v as f32 / 255.));
        let matrix = DMat4::from_translation(-view.camera.target) * draw.transform;
        Self {
            transform: matrix.as_mat4().to_cols_array_2d(),
            color: color.extend(m.opacity).to_array(),
            surface: [
                m.roughness.clamp(0.05, 1.),
                m.metallic.clamp(0., 1.),
                f32::from(view.selection == Some(draw.id)),
                f32::from(m.unlit),
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Upload {
    pub geometry_bytes: u64,
    pub instance_bytes: u64,
    pub line_bytes: u64,
    pub allocations: usize,
    pub triangles: usize,
    pub shadow_reused: bool,
}

struct Resident {
    lines: Option<lines::Stream>,
    buffer: Buffer,
    revision: usize,
    count: u32,
}

fn allocate(device: &Device, bytes: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("Prism vertex stream"),
        size: bytes.max(256).next_power_of_two().min(device.limits().max_buffer_size),
        usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

#[derive(Default)]
pub(super) struct Cache {
    owner: usize,
    meshes: Vec<Resident>,
    instances: Option<Buffer>,
    rows: Vec<Instance>,
}

impl Cache {
    pub fn sync(
        &mut self,
        device: &Device,
        queue: &Queue,
        scene: &Scene,
        draws: &[Draw],
        view: &View,
    ) -> Upload {
        let mut upload = Upload::default();
        if scene.identity != self.owner {
            self.meshes.clear();
            self.owner = scene.identity;
        }
        self.meshes.truncate(scene.meshes().len());
        for (i, m) in scene.meshes().iter().enumerate() {
            let size = std::mem::size_of_val(m.vertices()) as u64;
            if i == self.meshes.len() {
                self.meshes.push(Resident {
                    lines: None,
                    buffer: allocate(device, size),
                    revision: 0,
                    count: 0,
                });
                upload.allocations += 1;
            }
            let asset = &mut self.meshes[i];
            if asset.revision == m.revision {
                continue;
            }
            if asset.buffer.size() < size {
                asset.buffer = allocate(device, size);
                asset.revision = 0;
                upload.allocations += 1;
            }
            // Bound queue overhead for scattered writes. A skipped revision needs a full refresh.
            if asset.revision != 0 && asset.revision == m.previous && m.dirty.len() <= 64 {
                for range in &m.dirty {
                    let start = (range.start * size_of::<Vertex>()) as u64;
                    let bytes = bytemuck::cast_slice(&m.vertices()[range.clone()]);
                    queue.write_buffer(&asset.buffer, start, bytes);
                    upload.geometry_bytes += bytes.len() as u64;
                }
            } else {
                queue.write_buffer(&asset.buffer, 0, bytemuck::cast_slice(m.vertices()));
                upload.geometry_bytes += size;
            }
            asset.revision = m.revision;
            asset.count = m.vertices().len() as u32;
        }
        let size = (draws.len() * size_of::<Instance>()) as u64;
        if self.instances.as_ref().is_none_or(|b| b.size() < size) {
            self.instances = Some(allocate(device, size));
            upload.allocations += 1;
            self.rows.clear();
        }
        self.rows.truncate(draws.len());
        let mut begin = draws.len();
        let mut end = 0;
        for (i, d) in draws.iter().enumerate() {
            upload.triangles += self.meshes[d.mesh.index()].count as usize / 3;
            let row = Instance::from_draw(d, view);
            if self.rows.get(i) == Some(&row) {
                continue;
            }
            begin = begin.min(i);
            end = i + 1;
            if i == self.rows.len() {
                self.rows.push(row);
            } else {
                self.rows[i] = row;
            }
        }
        if end > begin {
            let bytes = bytemuck::cast_slice(&self.rows[begin..end]);
            queue.write_buffer(
                self.instances.as_ref().unwrap(),
                (begin * size_of::<Instance>()) as u64,
                bytes,
            );
            upload.instance_bytes = bytes.len() as u64;
        }
        upload
    }

    pub fn prepare_lines(
        &mut self,
        device: &Device,
        layout: &wgpu::BindGroupLayout,
        scene: &Scene,
        upload: &mut Upload,
    ) -> anyhow::Result<()> {
        for (resident, mesh) in self.meshes.iter_mut().zip(scene.meshes()) {
            if resident.lines.as_ref().is_some_and(|lines| lines.revision == mesh.revision) {
                continue;
            }
            let stream = lines::Stream::build(device, layout, mesh)?;
            for batch in &stream.batches {
                upload.line_bytes += u64::from(batch.count) * lines::STRIDE;
                upload.allocations += 1;
            }
            resident.lines = Some(stream);
        }
        Ok(())
    }

    pub fn draw_lines(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[Draw]) {
        pass.set_vertex_buffer(0, self.instances.as_ref().unwrap().slice(..));
        let mut start = 0;
        for group in draws
            .chunk_by(|a, b| a.mesh == b.mesh && (a.material.opacity < 1.) == (b.material.opacity < 1.))
        {
            let end = start + group.len() as u32;
            let first = &group[0];
            if first.material.opacity >= 1. {
                let stream = self.meshes[first.mesh.index()].lines.as_ref().unwrap();
                for batch in &stream.batches {
                    pass.set_bind_group(2, &batch.binding, &[]);
                    pass.draw(0..6 * batch.count, start..end);
                }
            }
            start = end;
        }
    }

    pub fn draw_stream(&self, pass: &mut wgpu::RenderPass<'_>, stream: &super::InstanceStream<'_>) {
        let mesh = &self.meshes[stream.mesh.index()];
        pass.set_vertex_buffer(0, mesh.buffer.slice(..));
        pass.set_vertex_buffer(1, stream.instances.slice(..));
        pass.draw_indirect(stream.indirect, 0);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, draws: &[Draw], ghosts: bool) {
        pass.set_vertex_buffer(1, self.instances.as_ref().unwrap().slice(..));
        let mut start = 0;
        for group in draws
            .chunk_by(|a, b| a.mesh == b.mesh && (a.material.opacity < 1.) == (b.material.opacity < 1.))
        {
            let end = start + group.len() as u32;
            let first = &group[0];
            if (first.material.opacity < 1.) == ghosts {
                let asset = &self.meshes[first.mesh.index()];
                pass.set_vertex_buffer(0, asset.buffer.slice(..));
                pass.draw(0..asset.count, start..end);
            }
            start = end;
        }
    }
}
