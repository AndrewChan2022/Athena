//! Liquid reconstruction kernels and buffers for solver and shutter samples.
//! Hosts supply the grid layout, accepted state and output triangle capacity.
use wgpu::{Buffer, BufferUsages, Device};

pub const RECONSTRUCT: &str = include_str!("reconstruct.wgsl");
pub const TRACKING: &str = concat!(include_str!("reconstruct.wgsl"), "\n", include_str!("../topology/topology.wgsl"));

pub fn buffer(d: &Device, size: u64) -> Buffer {
    assert!(size <= u64::from(d.limits().max_storage_buffer_binding_size));
    d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Liquid surface scratch"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
