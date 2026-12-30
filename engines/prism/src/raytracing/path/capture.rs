//! Optional film accumulation. The ordinary progressive path binds one dummy record.
use super::{PathTracer, ResidentMesh};
use crate::{Camera, Scene};
use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, Vec2, Vec3};
use std::collections::BTreeMap;
use wgpu::Device;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sampling {
    Fixed,
    /// Test the standard error of luminance at eight-sample boundaries.
    /// With Halton the minimum is raised to at least 32 paths per pixel
    /// so each of eight independent randomizations has four samples.
    Adaptive {
        minimum: u32,
        relative: f32,
        absolute: f32,
    },
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Guides {
    uv: [f32; 2],
    triangle: u32,
    object: u32,
    albedo: [f32; 3],
    depth: f32,
    normal: [f32; 3],
    roughness: f32,
    visible: [f32; 3],
    mean: f32,
    direct: [f32; 3],
    m2: f32,
    volume: [f32; 3],
    visibility: u32,
    diffuse: [f32; 3],
    material: u32,
    transmission: [f32; 3],
    reserved: u32,
}

pub(super) fn layout(
    device: &Device,
    mode: Option<Sampling>,
    count: u64,
    motion: bool,
) -> Result<(u64, [f32; 4])> {
    let stride = size_of::<Guides>() as u64;
    let Some(mode) = mode else {
        return Ok((stride, [0.; 4]));
    };
    ensure!(
        stride * count <= u64::from(device.limits().max_storage_buffer_binding_size),
        "film guides exceed the device storage binding limit"
    );
    let mut params = [0., 0., 0., 1.];
    if let Sampling::Adaptive {
        minimum,
        relative,
        absolute,
    } = mode
    {
        ensure!(!motion, "shutter strata require fixed sample counts");
        params = [minimum as f32, relative, absolute, 1.];
    }
    Ok((stride * count, params))
}

#[derive(Clone)]
pub(super) struct Geometry {
    pub camera: Camera,
    pub size: [u32; 2],
    pub scene: usize,
    pub objects: BTreeMap<u32, (crate::Mesh, DMat4)>,
    pub labels: BTreeMap<u32, u32>,
    pub streams: BTreeMap<usize, ResidentMesh>,
    pub prior: BTreeMap<usize, wgpu::Buffer>,
}

impl Geometry {
    pub fn new(
        camera: Camera,
        scene: &Scene,
        size: [u32; 2],
        cache: &super::acceleration::Cache,
    ) -> Self {
        let mut objects = BTreeMap::new();
        let mut labels = BTreeMap::new();
        for draw in scene.draws() {
            let mesh = scene.meshes()[draw.mesh.index()].clone();
            objects.insert(draw.id.0 + 1, (mesh, draw.transform));
            if let Some(label) = scene.node(draw.id).material_id {
                labels.insert(draw.id.0 + 1, label.get());
            }
        }
        Self {
            camera,
            size,
            scene: scene.identity,
            objects,
            labels,
            streams: cache.streams.clone(),
            prior: cache.prior.clone(),
        }
    }
}

/// All lighting passes are scene-linear RGB. Variance is that of the mean luminance.
#[derive(Clone, Copy, Default)]
pub struct Pixel {
    pub beauty: Vec3,
    pub emission: Vec3,
    pub direct: Vec3,
    pub diffuse: Vec3,
    pub specular: Vec3,
    pub transmission: Vec3,
    /// Explicit material label, or a fingerprint of the shading parameters.
    pub material: u32,
    pub(super) shading: u32,
    pub indirect: Vec3,
    pub volume: Vec3,
    pub albedo: Vec3,
    pub normal: Vec3,
    pub depth: f32,
    pub roughness: f32,
    pub object: u32,
    pub samples: u32,
    pub variance: f32,
    /// Fraction of primary rays that hit streamed geometry over the exposure.
    pub stream_coverage: f32,
    /// Previous minus current pixel after Motion::update or Temporal::filter.
    pub motion: Vec2,
    /// A visible correspondence exists, independent of denoiser acceptance.
    pub motion_valid: bool,
    pub accepted: bool,
    pub(super) uv: Vec2,
    pub(super) triangle: u32,
    pub(super) owner: u32,
    pub(super) reactive: bool,
}

pub struct Film {
    pub(super) geometry: Geometry,
    pub(super) pixels: Vec<Pixel>,
}

impl Film {
    pub fn size(&self) -> [u32; 2] {
        self.geometry.size
    }

    pub fn pixels(&self) -> &[Pixel] {
        &self.pixels
    }

    pub fn beauty(&self) -> Vec<Vec3> {
        self.pixels.iter().map(|p| {
            p.beauty
        }).collect()
    }
}

impl PathTracer {
    /// None disables auxiliary storage. Fixed also works with render_shutter,
    /// whose geometry guides represent the shutter midpoint.
    pub fn set_sampling(&mut self, mode: Option<Sampling>) -> Result<()> {
        ensure!(
            self.resampling.accepts_film(mode),
            "only direct reuse supports fixed film, adaptive film requires resampling off"
        );
        ensure!(
            mode.is_none() || self.backend == super::Backend::Megakernel,
            "wavefront requires fixed-sample beauty"
        );
        ensure!(self.light_passes.is_none() || !matches!(mode, Some(Sampling::Adaptive { .. })),
            "light paths require fixed sampling");
        if let Some(Sampling::Adaptive {
            minimum,
            relative,
            absolute,
        }) = mode
        {
            ensure!(
                (8..=1 << 24).contains(&minimum)
                    && minimum.is_multiple_of(8)
                    && relative.is_finite()
                    && relative > 0.
                    && absolute.is_finite()
                    && absolute >= 0.,
                "invalid adaptive settings"
            );
        }
        if mode != self.sampling {
            self.reset();
            self.sampling = mode;
        }
        Ok(())
    }

    pub fn read_film(&self) -> Result<Film> {
        let history = self.history.as_ref().context("render before reading the film")?;
        let geometry = history.geometry.clone().context("call set_sampling before rendering")?;
        let bytes = history.sum.size() / self.sum_banks();
        let values = self.download_prefix::<[f32; 4]>(&history.sum, bytes)?;
        let guides = self.download::<Guides>(&history.guides)?;
        let mut pixels = Vec::with_capacity(values.len());
        for ([r, g, b, n], guide) in values.into_iter().zip(guides) {
            let beauty = Vec3::new(r, g, b) / n;
            let emission = Vec3::from(guide.visible) / n;
            let direct = Vec3::from(guide.direct) / n;
            let volume = Vec3::from(guide.volume) / n;
            let diffuse = Vec3::from(guide.diffuse) / n;
            let transmission = Vec3::from(guide.transmission) / n;
            let variance = guide.m2.max(0.) / (n * (n - 1.).max(1.));
            ensure!(
                beauty.is_finite()
                    && emission.is_finite()
                    && direct.is_finite()
                    && volume.is_finite()
                    && diffuse.is_finite()
                    && transmission.is_finite()
                    && variance.is_finite()
                    && n > 0.,
                "invalid film pixel"
            );
            pixels.push(Pixel {
                beauty,
                emission,
                direct,
                diffuse,
                transmission,
                material: geometry.labels.get(&guide.reserved).copied().unwrap_or(guide.material),
                shading: guide.material,
                specular: beauty - emission - volume - diffuse - transmission,
                indirect: beauty - emission - direct - volume,
                volume,
                albedo: Vec3::from(guide.albedo).clamp(Vec3::ZERO, Vec3::ONE),
                normal: Vec3::from(guide.normal),
                uv: Vec2::from(guide.uv),
                triangle: guide.triangle,
                owner: guide.reserved,
                depth: guide.depth,
                roughness: guide.roughness,
                object: guide.object,
                reactive: (guide.visibility & 1) != 0,
                stream_coverage: ((guide.visibility & 0x7fff_ffff) >> 1) as f32 / n,
                samples: n as u32,
                variance,
                ..Default::default()
            });
        }
        Ok(Film {
            geometry,
            pixels,
        })
    }
}
