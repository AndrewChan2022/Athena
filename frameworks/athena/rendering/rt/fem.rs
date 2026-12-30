//! Live solver-to-renderer bridge. Advance once per simulation tick, then
//! publish as often as needed without incrementing time for shutter guides.
use super::SurfaceStream;
use anyhow::{Result, ensure};
use athena_impulse::{
    core::snapshot::Skin,
    fem::{Boundary, Model},
};
use athena_prism::{NodeId, raytracing::path::ResidentMesh};
use impulse_fields::fem::GpuFem;
use wgpu::{Buffer, CommandEncoder, Device};

pub struct LiveFem {
    solver: GpuFem,
    surface: SurfaceStream,
    cached: Option<ResidentMesh>,
    node: NodeId,
    epoch: u64,
}

impl LiveFem {
    pub fn new(
        device: &Device,
        model: &Model,
        boundary: &Skin,
        fixed: &[Boundary],
        dt: f32,
        node: NodeId,
        epoch: u64,
    ) -> Result<Self> {
        ensure!(model.nodes() == boundary.points, "FEM boundary must retain global node order");
        let solver = GpuFem::new(device, model, fixed, dt)
            .map_err(|e| {
                anyhow::anyhow!("FEM system setup failed {e:?}")
            })?;
        Ok(Self {
            solver,
            surface: SurfaceStream::fem(device, boundary)?,
            cached: None,
            node,
            epoch,
        })
    }

    pub fn solver(&self) -> &GpuFem {
        &self.solver
    }

    pub fn step(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        loads: &Buffer,
        iterations: u32,
    ) -> Result<()> {
        self.solver
            .step(device, encoder, loads, iterations)
            .map_err(|e| {
                anyhow::anyhow!("invalid FEM step {e:?}")
            })?;
        self.cached = None;
        Ok(())
    }

    /// Submit the command encoder before handing the snapshot to Prism.
    pub fn sample(&mut self, device: &Device, encoder: &mut CommandEncoder) -> Result<ResidentMesh> {
        if let Some(mesh) = &self.cached {
            return Ok(mesh.clone());
        }
        let mesh = self.surface.encode_deformation(
            device,
            encoder,
            self.solver.displacement(),
            self.node,
            self.epoch,
        )?;
        self.cached = Some(mesh.clone());
        Ok(mesh)
    }
}
