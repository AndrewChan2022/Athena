//! Optional readback of the last direct-light reservoir pass.
use super::{PathTracer, Resampling, Sampling};
use anyhow::{Context, Result, ensure};

impl Resampling {
    pub(super) fn accepts_film(self, mode: Option<Sampling>) -> bool {
        self == Self::Off || mode.is_none() || (self == Self::Direct && mode == Some(Sampling::Fixed))
    }
}

/// Counts for the last iteration only. Selections precede shadow testing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct DirectReuse {
    pub receivers: u64,
    pub same_pixel: u64,
    pub neighbours: u64,
    pub reused_winners: u64,
    pub mesh_winners: u64,
    /// Accepted motion correspondences on the exposure's first sample.
    pub reprojected: u64,
    pub temporal_winners: u64,
}

impl PathTracer {
    /// Optional diagnostic readback. Normal rendering never downloads history.
    pub fn read_direct_reuse(&self) -> Result<DirectReuse> {
        ensure!(self.resampling == Resampling::Direct, "requires direct resampling");
        let history = self.history.as_ref().context("render before inspecting reuse")?;
        ensure!(history.samples > 0, "empty reservoir history");
        let stride = history.sum.size() / self.sum_banks();
        let bank = 1 + u64::from((history.samples - 1) & 1);
        let records = self.download_range::<[f32; 4]>(&history.sum, bank * stride, stride)?;
        let mut stats = DirectReuse::default();
        for record in records {
            let flags = record[2] as u32;
            stats.receivers += u64::from(flags & 1);
            stats.same_pixel += u64::from((flags >> 1) & 1);
            stats.neighbours += u64::from((flags & 0x3c).count_ones());
            stats.mesh_winners += u64::from((flags >> 6) & 1);
            stats.reused_winners += u64::from((flags >> 7) & 1);
        }
        if history.direct_frame.is_some() {
            for motion in self.read_direct_motion()? {
                stats.reprojected += u64::from(motion[2] > 0.);
                stats.temporal_winners += u64::from(motion[3] > 0.);
            }
        }
        Ok(stats)
    }
}

#[derive(Clone)]
pub(super) struct DirectFrame {
    pub geometry: super::capture::Geometry,
    pub seed: u32,
    pub last_seed: u32,
    pub sum: wgpu::Buffer,
    pub bank: u32,
}

impl DirectFrame {
    pub fn compatible(&self, scene: &crate::Scene, size: [u32; 2], seed: u32) -> bool {
        self.geometry.scene == scene.identity
            && self.geometry.size == size
            && self.seed != seed
            && self.last_seed != seed
    }

    pub fn copy_to(&self, encoder: &mut wgpu::CommandEncoder, destination: &wgpu::Buffer) {
        let stride = self.sum.size() / 8;
        let bank = u64::from(self.bank);
        encoder.copy_buffer_to_buffer(&self.sum, bank * stride, destination, 5 * stride, stride);
        encoder.copy_buffer_to_buffer(&self.sum, (bank + 2) * stride, destination, 6 * stride, stride);
    }

    pub fn projection(&self, aspect: f64) -> ([[f32; 4]; 4], [f32; 4]) {
        let camera = self.geometry.camera;
        let axis = camera.axis().extend(3.6 * camera.radius);
        (camera.matrix(aspect).as_mat4().to_cols_array_2d(), axis.as_vec4().to_array())
    }

    // Each affine matrix uses one panel-sized record, indexed by stable node.
    // A zero last column marks missing, changed or untracked geometry.
    pub fn append_transforms(
        &self,
        scene: &crate::Scene,
        cache: &super::acceleration::Cache,
        panels: &mut Vec<super::lights::Panel>,
    ) -> Result<()> {
        let old = &self.geometry;
        let offset = panels.len();
        for draw in scene.draws() {
            let index = offset + draw.id.0 as usize;
            if index >= panels.len() {
                panels.resize(index + 1, bytemuck::Zeroable::zeroed());
            }
            let Some((mesh, world)) = old.objects.get(&(draw.id.0 + 1)) else {
                continue;
            };
            let current = &scene.meshes()[draw.mesh.index()];
            if mesh.topology != current.topology {
                continue;
            }
            let previous_stream = old.streams.get(&mesh.revision);
            if cache.streams.contains_key(&current.revision) {
                let Some(stream) = previous_stream else {
                    continue;
                };
                if cache.prior.get(&current.revision) != Some(&stream.vertices) {
                    continue;
                }
            } else if previous_stream.is_some() || current.revision != mesh.revision {
                continue;
            }
            let relative = glam::DMat4::from_translation(-old.camera.target) * *world;
            panels[index] = bytemuck::cast(relative.as_mat4().to_cols_array_2d());
        }
        Ok(())
    }
}

impl PathTracer {
    /// Previous minus current pixel, acceptance and temporal selection.
    /// Stored separately from the denoiser's midpoint motion vectors.
    pub fn read_direct_motion(&self) -> Result<Vec<[f32; 4]>> {
        ensure!(self.resampling == Resampling::Direct, "requires direct reuse");
        let history = self.history.as_ref().context("no direct exposure")?;
        ensure!(history.direct_frame.is_some(), "requires a completed exposure");
        let stride = history.sum.size() / self.sum_banks();
        self.download_range(&history.sum, 7 * stride, stride)
    }
}
