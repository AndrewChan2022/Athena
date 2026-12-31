//! Same-device resources for a single shutter evaluation.
use super::{SceneSample, volume::Grid};
use crate::NodeId;
use anyhow::{Result, ensure};
use glam::DVec3;
use wgpu::{Buffer, BufferUsages, Device};

/// X-fastest linear emission/extinction float4 cells followed by one float4.
/// Its first component holds the extinction majorant in scene units. The
/// producer must supply finite nonnegative cells and a conservative majorant.
/// Its product with the volume diagonal must not exceed 2048.
/// An optional x-fastest table of ceil(size/8) float4 entries follows the
/// rate. Lane y bounds extinction and emission sampling in the brick plus
/// a one-voxel halo. A zero there skips the entire brick.
/// The extended layout adds one float4 per voxel after the brick table
/// (RGB scattering coefficient, extinction times anisotropy), then one
/// float4 with the emission centroid relative to min and proposal radius.
/// In this layout brick lane x bounds emission and y bounds extinction.
pub struct ResidentVolume {
    pub min: DVec3,
    pub max: DVec3,
    pub size: [u32; 3],
    pub albedo: [f32; 3],
    pub buffer: Buffer,
}

impl ResidentVolume {
    pub(super) fn grid(self, device: &Device) -> Result<Grid> {
        let [x, y, z] = self.size;
        let count = x
            .checked_mul(y)
            .and_then(|n| n.checked_mul(z))
            .filter(|n| *n > 0)
            .ok_or_else(|| anyhow::anyhow!("invalid resident volume dimensions"))?;
        let dense = (u64::from(count) + 1) * 16;
        let bricks = u64::from(x.div_ceil(8)) * u64::from(y.div_ceil(8)) * u64::from(z.div_ceil(8));
        let tiled = dense + bricks * 16;
        let layout = if self.buffer.size() == tiled + dense {
            -2.
        } else if self.buffer.size() == tiled {
            -1.
        } else {
            0.
        };
        ensure!(
            (self.buffer.size() == dense || layout < 0.)
                && self.buffer.usage().contains(BufferUsages::STORAGE)
                && self.buffer.size() <= u64::from(device.limits().max_storage_buffer_binding_size),
            "expected a same-device float4 volume with a trailing rate"
        );
        let (extent, albedo) = super::volume::parameters(self.min, self.max, self.albedo)?;
        ensure!(extent.length().is_finite(), "invalid volume diagonal");
        Ok(Grid {
            buffer: self.buffer,
            size: [x, y, z, count],
            min: self.min,
            inverse: extent.recip().extend(layout).to_array(),
            albedo: albedo.extend(0.).to_array(),
            rate: 2048. / extent.length(),
        })
    }
}

/// An immutable snapshot. Reuse the buffer while the state is unchanged.
/// For a triangle list, each 32-byte corner contains
/// position.xyz, RGBA8, normal.xyz and an optional nonzero object ID.
/// All corners of one triangle must agree on the ID. With TextureSet::bind_stream,
/// the RGBA8 word is replaced by U and V in the low and high half respectively.
/// For transported oak
/// the colour word carries a packed material coordinate and the last word
/// stores per-vertex substrate coverage (0 to 65535). These triangles use
/// the node ID. Keep triangle order stable within an epoch. The node must
/// own a unique nonemissive mesh or a VertexEmitter with the same
/// triangle positions as the CPU prototype. Only colors may change on
/// a resident emitter, since light sampling uses the prototype bounds.
#[derive(Clone, PartialEq)]
pub struct ResidentMesh {
    pub node: NodeId,
    pub epoch: u64,
    pub vertices: Buffer,
    /// When set, the node mesh is a shared prototype. Each 32-byte row
    /// contains xyz, radius, three reserved floats and the object ID.
    pub instanced: bool,
}

pub struct ResidentSample {
    pub sample: SceneSample,
    pub volume: Option<ResidentVolume>,
    pub meshes: Vec<ResidentMesh>,
}

impl From<SceneSample> for ResidentSample {
    fn from(sample: SceneSample) -> Self {
        Self {
            sample,
            volume: None,
            meshes: Vec::new(),
        }
    }
}
