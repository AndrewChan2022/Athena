//! Local-space edge adjacency. Cache per mesh revision and expand in the vertex shader.
use super::pipelines::group;
use crate::Mesh;
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use std::collections::HashMap;
use wgpu::{BindGroup, BindGroupLayout, BufferUsages, Device, util::DeviceExt};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Segment {
    a: [f32; 4],
    b: [f32; 4],
    first: [f32; 4],
    second: [f32; 4],
    // Second side scalar endpoints, then the two triangle altitudes across this edge.
    adjacent_values: [f32; 4],
}

type Point = [u32; 3];

fn key(p: [f32; 3]) -> Point {
    p.map(|value| {
        if value == 0. {
            0
        } else {
            value.to_bits()
        }
    })
}

fn extract(mesh: &Mesh) -> Vec<Segment> {
    let mut edges = HashMap::<[Point; 2], usize>::new();
    let mut segments = Vec::<Segment>::new();
    for triangle in mesh.vertices().as_chunks::<3>().0 {
        let [p, q, r] = triangle.map(|vertex| {
            Vec3::from(vertex.position)
        });
        let area_vector = (q - p).cross(r - p);
        let n = area_vector.normalize_or_zero();
        if n == Vec3::ZERO {
            continue;
        }
        let twice_area = area_vector.length();
        for i in 0..3 {
            let mut a = &triangle[i];
            let mut b = &triangle[(i + 1) % 3];
            let height = twice_area / Vec3::from(a.position).distance(Vec3::from(b.position));
            let mut ends = [key(a.position), key(b.position)];
            if ends[1] < ends[0] {
                ends.swap(0, 1);
                std::mem::swap(&mut a, &mut b);
            }
            // Original barycentric edge labels survive polygon clipping.
            let marked = (0..3).any(|channel| {
                a.edge[channel] == 0. && b.edge[channel] == 0.
            });
            if let Some(&index) = edges.get(&ends) {
                let e = &mut segments[index];
                if marked {
                    e.first[3] = 1.;
                }
                if e.second[3] == 0. {
                    e.second = n.extend(1.).to_array();
                    e.adjacent_values = [a.value, b.value, e.adjacent_values[2], height];
                } else {
                    // Preserve ambiguous non-manifold seams as features.
                    e.second[3] = 2.;
                }
            } else {
                edges.insert(ends, segments.len());
                segments.push(Segment {
                    a: Vec3::from(a.position).extend(a.value).to_array(),
                    b: Vec3::from(b.position).extend(b.value).to_array(),
                    first: n.extend(f32::from(marked)).to_array(),
                    second: [0.; 4],
                    adjacent_values: [a.value, b.value, height, 0.],
                });
            }
        }
    }
    // Drop unmarked planar tessellation diagonals. Keep smooth facets for silhouettes.
    segments.retain(|e| {
        e.first[3] > 0. || e.second[3] != 1. ||
            Vec3::from_slice(&e.first).dot(Vec3::from_slice(&e.second)) < 0.999999
    });
    segments
}

pub(super) struct Batch {
    pub binding: BindGroup,
    pub count: u32,
}

pub(super) struct Stream {
    pub revision: usize,
    pub batches: Vec<Batch>,
}

impl Stream {
    pub fn build(device: &Device, layout: &BindGroupLayout, mesh: &Mesh) -> Result<Self> {
        let segments = extract(mesh);
        let mut batches = Vec::new();
        let limit = device.limits().max_storage_buffer_binding_size as usize / size_of::<Segment>();
        ensure!(limit > 0, "adapter cannot bind line segments");
        for chunk in segments.chunks(limit) {
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Prism edge adjacency"),
                contents: bytemuck::cast_slice(chunk),
                usage: BufferUsages::STORAGE,
            });
            batches.push(Batch {
                binding: group(device, layout, [buffer.as_entire_binding()]),
                count: chunk.len() as u32,
            });
        }
        Ok(Self {
            revision: mesh.revision,
            batches,
        })
    }
}

pub(super) const STRIDE: u64 = size_of::<Segment>() as u64;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Surface;

    #[test]
    fn quad_has_four_edges_and_two_quads_share_one() {
        let mut surface = Surface::default();
        surface.flat([Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y]);
        assert_eq!(extract(&Mesh::new(surface.vertices.clone()).unwrap()).len(), 4);
        surface.flat([Vec3::X, 2. * Vec3::X, 2. * Vec3::X + Vec3::Y, Vec3::X + Vec3::Y]);
        let edges = extract(&surface.finish());
        assert_eq!(edges.len(), 7);
        assert_eq!(edges.iter().filter(|e| {
            e.second[3] == 1.
        }).count(), 1);
    }
}
