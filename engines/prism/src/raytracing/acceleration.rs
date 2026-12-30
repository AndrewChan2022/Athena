//! Cache object-space triangles by Mesh revision. Instances follow Scene::draws order.
use super::instances::{Packer, Record};
use super::{Stats, path::ResidentMesh};
use crate::Scene;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use wgpu::{util::DeviceExt, *};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Attribute {
    position: [f32; 3],
    color: u32,
    normal: [f32; 3],
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct InstanceData {
    normal: [[f32; 4]; 3],
    color: [f32; 3],
    metallic: f32,
    first: u32,
    roughness: f32,
    unlit: u32,
    node: u32,
}

struct Geometry {
    blas: Blas,
    size: BlasTriangleGeometrySizeDescriptor,
    positions: Buffer,
    indices: Buffer,
    stride: u64,
}

impl Geometry {
    fn new(device: &Device, mesh: &crate::Mesh) -> Self {
        let vertices: Vec<_> = mesh.vertices().iter().map(|v| {
            v.position
        }).collect();
        let positions = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("RT triangle positions"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::BLAS_INPUT | BufferUsages::COPY_DST,
        });
        Self::allocate(device, positions, vertices.len() as u32, 12)
    }

    fn allocate(device: &Device, positions: Buffer, count: u32, stride: u64) -> Self {
        // wgpu-hal 24 Vulkan uses vertex_count as the primitive count on
        // the non-indexed path. Explicit indices keep the range in triangles
        // and preserve the original primitive order for shading.
        let order: Vec<u32> = (0..count).collect();
        let indices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("RT triangle order"),
            contents: bytemuck::cast_slice(&order),
            usage: BufferUsages::BLAS_INPUT,
        });
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_count: count,
            vertex_format: VertexFormat::Float32x3,
            index_format: Some(IndexFormat::Uint32),
            index_count: Some(order.len() as u32),
            flags: AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = device.create_blas(
            &CreateBlasDescriptor {
                label: Some("Prism mesh"),
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: AccelerationStructureUpdateMode::Build,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        Self {
            blas,
            size,
            positions,
            indices,
            stride,
        }
    }

    // Keep the position allocation, index order and BLAS for an immediate
    // predecessor. The BLAS is still rebuilt after writing the changed spans.
    fn patch(&self, device: &Device, encoder: &mut CommandEncoder, mesh: &crate::Mesh) {
        let mut positions = Vec::new();
        for range in &mesh.dirty {
            for vertex in &mesh.vertices()[range.clone()] {
                positions.push(vertex.position);
            }
        }
        let data = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("RT position edits"),
            contents: bytemuck::cast_slice(&positions),
            usage: BufferUsages::COPY_SRC,
        });
        let mut start = 0;
        for range in &mesh.dirty {
            let bytes = range.len() as u64 * 12;
            encoder.copy_buffer_to_buffer(&data, start, &self.positions, range.start as u64 * 12, bytes);
            start += bytes;
        }
    }

    fn entry(&self) -> BlasBuildEntry<'_> {
        BlasBuildEntry {
            blas: &self.blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size: &self.size,
                vertex_buffer: &self.positions,
                first_vertex: 0,
                vertex_stride: self.stride,
                index_buffer: Some(&self.indices),
                first_index: Some(0),
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
        }
    }
}

pub(super) struct World {
    pub tlas: TlasPackage,
    pub instances: Buffer,
    pub attributes: Buffer,
    key: (usize, DVec3),
    // Ordered identities match the package's instance indices. The same
    // transforms with different BLAS assignments still require a rebuild.
    instance_meshes: Vec<usize>,
    offsets: BTreeMap<usize, u32>,
    streamed: BTreeSet<usize>,
    prior: BTreeMap<usize, Buffer>,
    snapshots: BTreeMap<usize, ResidentMesh>,
    keep_alive: Option<Arc<[Blas]>>,
    pub stats: Stats,
}

impl World {
    pub fn retain_until_complete(&self, queue: &Queue) {
        if let Some(handles) = self.keep_alive.clone() {
            queue.on_submitted_work_done(move || {
                drop(handles);
            });
        }
    }
}

#[derive(Default)]
pub(super) struct Cache {
    meshes: BTreeMap<usize, Geometry>,
    world: Option<World>,
    pub streams: BTreeMap<usize, ResidentMesh>,
    pub prior: BTreeMap<usize, Buffer>,
    packer: Option<Packer>,
}

fn storage<T: Pod>(device: &Device, values: &[T]) -> Buffer {
    device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("RT shading data"),
        contents: bytemuck::cast_slice(values),
        usage: BufferUsages::STORAGE,
    })
}

impl Cache {
    pub fn clear_streams(&mut self) {
        self.streams.clear();
        self.prior.clear();
    }

    pub fn stream(&mut self, revision: usize, mesh: ResidentMesh, prior: Option<&ResidentMesh>) {
        if let Some(old) = prior
            && old.instanced == mesh.instanced
            && old.epoch == mesh.epoch
            && old.node == mesh.node
            && old.vertices.size() == mesh.vertices.size()
        {
            self.prior.insert(revision, old.vertices.clone());
        }
        self.streams.insert(revision, mesh);
    }

    pub fn sync(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        scene: &Scene,
        origin: DVec3,
    ) -> Result<&World> {
        let key = (scene.revision(), origin);
        // Resident snapshots are immutable. Check both time samples before
        // reusing a GPU-packed TLAS, including its masks and motion metadata.
        if self.world.as_ref().is_some_and(|world| {
            world.key == key && world.snapshots == self.streams && world.prior == self.prior
        }) {
            let world = self.world.as_mut().unwrap();
            world.stats.blas_builds = 0;
            world.stats.tlas_builds = 0;
            world.stats.uploaded_vertices = 0;
            return Ok(world);
        }
        let draws = scene.draws();
        ensure!(!draws.is_empty(), "RT requires at least one visible mesh");
        ensure!(draws.len() <= 1 << 24, "RT instance index overflow");
        let limit = device.limits().max_storage_buffer_binding_size as usize;
        ensure!(
            draws.len() <= limit / size_of::<InstanceData>(),
            "RT instance buffer exceeds device limit"
        );
        let mut counts = BTreeMap::new();
        let mut slots = BTreeMap::new();
        let mut dynamic = BTreeMap::new();
        let mut visible = BTreeMap::new();
        let mut transforms = Vec::with_capacity(draws.len());
        let mut stats = Stats {
            tlas_builds: 1,
            instances: draws.len(),
            ..Default::default()
        };
        for draw in &draws {
            ensure!(
                draw.material.opacity >= 1.0,
                "RT currently requires opaque surfaces (node {})",
                draw.id.0
            );
            let mesh = &scene.meshes()[draw.mesh.index()];
            visible.insert(mesh.revision, mesh);
            let count = match self.streams.get(&mesh.revision) {
                Some(stream) => {
                    ensure!(stream.node == draw.id, "a resident mesh must have a unique owner");
                    let n = (stream.vertices.size() / 32) as usize;
                    if stream.instanced {
                        slots.insert(mesh.revision, n);
                        stats.instances += n - 1;
                        stats.triangles += (n - 1) * (mesh.vertices().len() / 3);
                        mesh.vertices().len()
                    } else {
                        n
                    }
                }
                None => mesh.vertices().len(),
            };
            counts.insert(mesh.revision, count);
            stats.triangles += count / 3;
            let matrix = DMat4::from_translation(-origin) * draw.transform;
            let inverse = matrix.inverse().as_mat4();
            let transform = matrix.as_mat4();
            ensure!(
                transform.is_finite() && inverse.is_finite() && transform.determinant() != 0.0,
                "invalid RT instance transform for node {}",
                draw.id.0
            );
            transforms.push((transform.transpose().to_cols_array(), inverse.to_cols_array_2d()));
        }
        ensure!(
            stats.instances <= (1 << 24) && stats.instances <= limit / size_of::<InstanceData>(),
            "RT instance capacity limit"
        );
        let mut offsets = BTreeMap::new();
        let mut previous = BTreeMap::new();
        let mut count = 0usize;
        for (&revision, &n) in &counts {
            offsets.insert(revision, count as u32);
            if let Some(&capacity) = slots.get(&revision) {
                count += n;
                dynamic.insert(revision, count as u32);
                count += capacity;
            } else {
                dynamic.insert(revision, count as u32);
                count += n;
            }
            if self.prior.contains_key(&revision) {
                previous.insert(revision, count as u32);
                count += slots.get(&revision).copied().unwrap_or(n);
            }
        }
        ensure!(count <= limit / size_of::<Attribute>(), "RT shading buffer exceeds device limit");
        let bytes = (count * size_of::<Attribute>()) as u64;
        let streamed: BTreeSet<_> =
            self.streams.keys().copied().filter(|id| {
                !slots.contains_key(id)
            }).collect();
        let reuse = self.world.as_ref().filter(|world| {
            world.offsets == offsets && world.attributes.size() == bytes && world.streamed == streamed
        });
        let attributes = if let Some(world) = reuse {
            world.attributes.clone()
        } else {
            let buffer = device.create_buffer(&BufferDescriptor {
                label: Some("RT shading data"),
                size: bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            // Only static rows pass through host memory. A full mapping here
            // would send an empty copy of every dynamic vertex to the GPU.
            let mut rows = Vec::new();
            let mut copies = Vec::new();
            for (&revision, mesh) in &visible {
                if streamed.contains(&revision) {
                    continue;
                }
                let dst = u64::from(offsets[&revision]);
                let mut patched = false;
                if let Some(old) = &self.world {
                    let source = if old.offsets.contains_key(&revision) {
                        revision
                    } else {
                        mesh.previous
                    };
                    if let Some(&base) = old.offsets.get(&source)
                        && !old.streamed.contains(&source)
                        && (source == revision || !mesh.dirty.is_empty())
                    {
                        encoder.copy_buffer_to_buffer(
                            &old.attributes, u64::from(base) * 32,
                            &buffer, dst * 32, mesh.vertices().len() as u64 * 32,
                        );
                        if source == revision {
                            continue;
                        }
                        patched = true;
                    }
                }
                let mut upload = |start: usize, vertices: &[crate::Vertex]| {
                    copies.push((rows.len() as u64, dst + start as u64, vertices.len() as u64));
                    for v in vertices {
                        rows.push(Attribute {
                            position: v.position,
                            color: u32::from_le_bytes(v.color),
                            normal: v.normal,
                            pad: 0,
                        });
                    }
                };
                if patched {
                    for range in &mesh.dirty {
                        upload(range.start, &mesh.vertices()[range.clone()]);
                    }
                } else {
                    upload(0, mesh.vertices());
                }
            }
            stats.uploaded_vertices = rows.len();
            if !rows.is_empty() {
                let source = device.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("RT static attributes"),
                    contents: bytemuck::cast_slice(&rows),
                    usage: BufferUsages::COPY_SRC,
                });
                for (start, dst, length) in copies {
                    encoder.copy_buffer_to_buffer(&source, start * 32, &buffer, dst * 32, length * 32);
                }
            }
            buffer
        };
        let mut updated = BTreeSet::new();
        for (&revision, mesh) in &visible {
            if !mesh.dirty.is_empty() && !visible.contains_key(&mesh.previous)
                && !streamed.contains(&revision) && !self.meshes.contains_key(&revision)
                && self.meshes.get(&mesh.previous).is_some_and(|g| {
                    g.stride == 12 && g.size.vertex_count as usize == mesh.vertices().len()
                })
            {
                let geometry = self.meshes.remove(&mesh.previous).unwrap();
                geometry.patch(device, encoder, mesh);
                self.meshes.insert(revision, geometry);
                updated.insert(revision);
            }
        }
        self.meshes.retain(|revision, g| {
            visible.contains_key(revision)
                && (g.stride == 32) == streamed.contains(revision)
                && counts[revision] == g.size.vertex_count as usize
        });
        for (revision, mesh) in visible {
            if let Some(stream) = self.streams.get(&revision) {
                let data = &stream.vertices;
                let offset = u64::from(dynamic[&revision]) * 32;
                if reuse.is_none()
                    || stream.instanced
                    || !self.meshes.get(&revision).is_some_and(|g| {
                        g.positions == *data
                    })
                {
                    encoder.copy_buffer_to_buffer(data, 0, &attributes, offset, data.size());
                }
                if let Some(old) = self.prior.get(&revision)
                    && reuse.and_then(|world| {
                        world.prior.get(&revision)
                    }) != Some(old)
                {
                    let dst = u64::from(previous[&revision]) * 32;
                    encoder.copy_buffer_to_buffer(old, 0, &attributes, dst, old.size());
                }
                if !stream.instanced {
                    if let Some(g) = self.meshes.get_mut(&revision) {
                        if g.positions != *data {
                            g.positions = data.clone();
                            updated.insert(revision);
                        }
                    } else {
                        self.meshes.insert(
                            revision,
                            Geometry::allocate(device, data.clone(), counts[&revision] as u32, 32),
                        );
                        updated.insert(revision);
                    }
                    continue;
                }
            }
            self.meshes.entry(revision).or_insert_with(|| {
                updated.insert(revision);
                Geometry::new(device, mesh)
            });
        }
        // The native wgpu 24 backend rebuilds even under PreferUpdate. Keep
        // the allocation for a constant instance count and skip the build
        // entirely when only shading data changed. GPU-packed instances have
        // transforms outside the scene key and require fresh packing here.
        let previous_world = self.world.take().filter(|world| {
            slots.is_empty() == world.keep_alive.is_none()
                && world.tlas.get().len() == stats.instances
        });
        let mut unchanged = slots.is_empty() && previous_world.is_some() && updated.is_empty();
        let (mut tlas, mut instance_meshes) = match previous_world {
            Some(world) => (world.tlas, world.instance_meshes),
            None => {
                let package = TlasPackage::new(device.create_tlas(&CreateTlasDescriptor {
                    label: Some("Prism visible instances"),
                    max_instances: stats.instances as u32,
                    flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                    update_mode: AccelerationStructureUpdateMode::Build,
                }));
                (package, vec![0; draws.len()])
            }
        };
        let mut rows = Vec::with_capacity(stats.instances);
        let mut records = Vec::new();
        for (draw, (matrix, inverse)) in draws.iter().zip(transforms) {
            let revision = scene.meshes()[draw.mesh.index()].revision;
            let material = draw.material;
            let blas = &self.meshes[&revision].blas;
            let matrix: [f32; 12] = matrix[..12].try_into()?;
            let capacity = slots.get(&revision).copied().unwrap_or(1);
            for slot in 0..capacity {
                let i = rows.len();
                if slots.is_empty() {
                    if instance_meshes[i] != revision || !tlas[i].as_ref().is_some_and(|entry| {
                        entry.transform == matrix
                    }) || updated.contains(&revision) {
                        unchanged = false;
                        instance_meshes[i] = revision;
                        tlas[i] = Some(TlasInstance::new(blas, matrix, i as u32, 0xff));
                    }
                } else {
                    records.push(Record::new(matrix, i as u32, blas)?);
                }
                // Unused affine row components encode stream metadata. A
                // particle references the prototype plus a separate slot.
                let mut inverse = inverse;
                inverse[0][3] = if let Some(first) = previous.get(&revision) {
                    f32::from_bits(*first + slot as u32)
                } else if self.streams.contains_key(&revision) {
                    f32::from_bits(u32::MAX)
                } else {
                    0.
                };
                inverse[1][3] = if slots.contains_key(&revision) {
                    f32::from_bits(dynamic[&revision] + slot as u32 + 1)
                } else {
                    0.
                };
                // Columns of the inverse are rows of the inverse transpose.
                rows.push(InstanceData {
                    normal: [inverse[0], inverse[1], inverse[2]],
                    color: material.color.map(|x| {
                        f32::from(x) / 255.0
                    }),
                    metallic: material.metallic,
                    first: offsets[&revision],
                    roughness: material.roughness,
                    unlit: u32::from(material.unlit),
                    node: draw.id.0,
                });
            }
        }
        let builds: Vec<_> = updated.iter().map(|id| {
            self.meshes[id].entry()
        }).collect();
        let instances = storage(device, &rows);
        let keep_alive = if unchanged {
            stats.tlas_builds = 0;
            None
        } else if records.is_empty() {
            encoder.build_acceleration_structures(&builds, [&tlas]);
            None
        } else {
            if self.packer.is_none() {
                self.packer = Some(Packer::new(device)?);
            }
            let raw = self.packer.as_ref().unwrap().pack(
                device,
                encoder,
                &records,
                &instances,
                &attributes,
            )?;
            let entry = TlasBuildEntry {
                tlas: tlas.tlas(),
                instance_buffer: &raw,
                instance_count: records.len() as u32,
            };
            let handles: Arc<[Blas]> = self.meshes.values().map(|g| {
                g.blas.clone()
            }).collect();
            // SAFETY: Vulkan only. CPU records carry validated handles from
            // this cache and exactly one index per row. The private shader
            // changes transforms and masks only. Every referenced BLAS was
            // built earlier or is in this build. Retain all of them through
            // every queue submission that reads this world.
            unsafe {
                encoder.build_acceleration_structures_unsafe_tlas(&builds, [&entry]);
            }
            Some(handles)
        };
        stats.blas_builds = builds.len();
        Ok(self.world.insert(World {
            key,
            instance_meshes,
            tlas,
            attributes,
            instances,
            keep_alive,
            offsets,
            streamed,
            prior: self.prior.clone(),
            snapshots: self.streams.clone(),
            stats,
        }))
    }
}
