//! Progressive path tracing on the native Prism accelerator.
mod d65;
mod hierarchy;
mod profile;
mod wavefront;
mod specialized;
pub use wavefront::Backend;
mod camera;
mod capture;
mod caustics;
mod light_paths;
pub use light_paths::{LightMethod, LightPaths, LightStats};
mod denoise;
mod direct_reuse;
pub use direct_reuse::DirectReuse;
mod shift;
pub use shift::ShiftStats;
mod motion;
pub use motion::Motion;
mod export;
mod grade;
pub use grade::Grade;
mod oidn;
pub use capture::{Film, Pixel, Sampling};
pub use denoise::{PatchTemporal, Temporal};
pub use export::{ColorSpace, ExrChannels, read_linear_beauty, write_display};
mod resident;
mod bricks;
mod volume;
pub use camera::{Lens, SceneSample, Shutter};
pub use resident::{ResidentMesh, ResidentSample, ResidentVolume};
pub use volume::Volume;
mod uv_mesh;
pub use uv_mesh::UvMesh;
mod texture;
pub use texture::{Encoding as TextureEncoding, ImageId, MaterialMaps, TextureSet};
mod lights;
use super::{Output, REQUIRED, acceleration};
use crate::{Camera, NodeId, Scene, View};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
pub use lights::{Environment, Rectangle};
use std::collections::BTreeMap;
use wgpu::{util::DeviceExt, *};

/// Principled combines the Prism metal and roughness controls with a dielectric coat.
/// Dielectric volumes may overlap. Use closed, outward-wound
/// meshes with opacity one. The outermost ambient medium is air.
#[derive(Clone, Debug)]
pub enum Bsdf {
    Principled {
        ior: f32,
    },
    /// Signed anisotropy stretches the U (+) or V (-) highlight.
    /// Rotation is in radians. Clearcoat is a dielectric with IOR 1.5.
    Layered {
        ior: f32,
        anisotropy: f32,
        rotation: f32,
        clearcoat: f32,
        coat_roughness: f32,
    },
    /// Homogeneous interior. Isotropic scattering and RGB absorption
    /// coefficients are measured in inverse scene units.
    Subsurface {
        ior: f32,
        scattering: f32,
        absorption: [f32; 3],
    },
    /// Diffuse reflection plus thickness-dependent transmission from
    /// directly sampled panels, environment and luminous volumes.
    Diffusion {
        ior: f32,
        transport: [f32; 3],
        transmission: f32,
    },
    Lambert,
    /// Two-sided surface radiance, independent of the display exposure.
    Emitter {
        radiance: [f32; 3],
    },
    /// Peak two-sided radiance modulated by the linear surface color.
    /// Resident streams may update colors within the static mesh bounds.
    VertexEmitter {
        radiance: [f32; 3],
    },
    /// Symmetric thin sheet in air. Thickness variation follows local coordinates.
    ThinFilm {
        ior: f32,
        thickness_nm: f32,
        variation_nm: f32,
    },
    /// Nonabsorbing spherical film under D65. Equal-area rows from -Z to +Z,
    /// with cell-centred longitude samples starting at -pi, in nanometres.
    SpectralFilm {
        ior: f32,
        size: [u32; 2],
        thickness_nm: std::sync::Arc<[f32]>,
    },
    /// Procedural growth rings in object coordinates.
    Wood {
        spacing: f32,
    },
    /// Irregular growth rings and fine fibres in object coordinates.
    FiguredWood {
        spacing: f32,
    },
    /// Dry, quarter-sawn wood. Transported coordinates use signed normalized
    /// 16-bit XY pairs in the resident corner's colour word, in units of 2 m.
    Oak {
        transported: bool,
    },
    Glass {
        ior: f32,
    },
    /// GGX dielectric with the scene or texture roughness and absorption
    /// in inverse scene units. Use closed, outward-wound geometry.
    RoughGlass {
        ior: f32,
        absorption: [f32; 3],
    },
    /// Closed dielectric with explicit overlap priority. Higher values win.
    /// Equal priorities prefer the most recently entered volume. Existing
    /// Glass, Medium, RoughGlass and Subsurface materials have priority zero.
    /// Absorption and isotropic scattering are rates per scene unit.
    Boundary {
        ior: f32,
        absorption: [f32; 3],
        scattering: f32,
        rough: bool,
        priority: u16,
    },
    /// Beer–Lambert absorption coefficients in inverse scene units.
    Medium {
        ior: f32,
        absorption: [f32; 3],
    },
}

/// Pixel footprint and random sequence. Independent is the default.
/// Halton uses the same box footprint as Independent.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SampleSequence {
    #[default]
    Independent = 0,
    Filtered = 1,
    Halton = 2,
}

/// Research modes reuse proposals from the previous sampling iteration.
/// Each iteration writes only fresh reservoir samples to the next history bank.
#[repr(u32)]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resampling {
    #[default]
    Off,
    /// Four fresh proposals, same pixel and up to four compatible neighbours.
    /// Supports fixed film guides as well as beauty-only captures.
    Direct,
    Indirect,
    Path,
    /// Indirect radiance with a spatial secondary-vertex shift.
    Reconnect,
    /// Full path scoring with delta-prefix replay and glossy half-vector shifts.
    Hybrid,
}

#[derive(Clone, Default)]
pub struct Lighting {
    pub environment: Environment,
    pub lights: Vec<Rectangle>,
    pub materials: BTreeMap<NodeId, Bsdf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    /// Maximum number of surface scattering events, including specular events.
    pub bounces: u32,
    pub seed: u32,
    /// Disable direct sampling for a BSDF-only reference.
    pub mis: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bounces: 6,
            seed: 17,
            mis: true,
        }
    }
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
struct Frame {
    inverse: [[f32; 4]; 4],
    radius: f32,
    exposure: f32,
    start: u32,
    count: u32,
    seed: u32,
    bounces: u32,
    mis: u32,
    panels: u32,
    env_size: [u32; 2],
    meshes: u32,
    options: u32,
    lens: [f32; 4],
    focus: [f32; 4],
    grid_size: [u32; 4],
    grid_min: [f32; 4],
    grid_inverse: [f32; 4],
    grid_albedo: [f32; 4],
    axis: [f32; 4],
    adaptive: [f32; 4],
    width: u32,
    caustic_limit: f32,
    camera_pattern: u32,
    texture_nodes: u32,
    targets: caustics::Targets,
    current_clip: [[f32; 4]; 4],
    previous_clip: [[f32; 4]; 4],
    previous_axis: [f32; 4],
    di: [u32; 4],
    transport: [f32; 4],
    emission_bound: [f32; 4],
    launch_targets: caustics::Targets,
}

#[derive(PartialEq)]
struct Key {
    revision: usize,
    camera: Camera,
    size: [u32; 2],
    settings: Settings,
}

struct History {
    launch: ([f32; 4], f32),
    launch_targets: caustics::Targets,
    targets: caustics::Targets,
    key: Option<Key>,
    samples: u32,
    sum: Buffer,
    guides: Buffer,
    sources: Buffer,
    meshes: u32,
    geometry: Option<capture::Geometry>,
    direct_frame: Option<direct_reuse::DirectFrame>,
}

pub struct PathTracer {
    device: Device,
    queue: Queue,
    pipeline: ComputePipeline,
    shader: ShaderModule,
    backend: Backend,
    scheduler: Option<wavefront::Scheduler>,
    specialized: Option<specialized::Scheduler>,
    opaque_only: bool,
    timer: Option<QuerySet>,
    timings: Option<Vec<Buffer>>,
    resampling: Resampling,
    replay: Option<ComputePipeline>,
    shifts: Option<ComputePipeline>,
    caustic_limit: f32,
    sequence: SampleSequence,
    guiding: caustics::Mode,
    panel_power: bool,
    light_paths: LightPaths,
    light_passes: Option<light_paths::Passes>,
    boundaries: std::collections::BTreeSet<NodeId>,
    refractors: std::collections::BTreeSet<NodeId>,
    cache: acceleration::Cache,
    environment: Buffer,
    sky_flags: u32,
    portal: Option<Rectangle>,
    env_size: [u32; 2],
    materials: Buffer,
    textures: texture::Atlas,
    emitters: BTreeMap<NodeId, f32>,
    grid: volume::Grid,
    volume_anisotropy: f32,
    lights: Vec<Rectangle>,
    history: Option<History>,
    previous_direct: Option<direct_reuse::DirectFrame>,
    shutter_counts: [u32; 2],
    lens: Option<Lens>,
    sampling: Option<Sampling>,
}

fn upload<T: Pod>(device: &Device, values: &[T]) -> Buffer {
    device.create_buffer_init(&util::BufferInitDescriptor {
        label: Some("Path lighting"),
        contents: bytemuck::cast_slice(values),
        usage: BufferUsages::STORAGE,
    })
}

impl PathTracer {
    fn emitter_weights(materials: &BTreeMap<NodeId, Bsdf>) -> BTreeMap<NodeId, f32> {
        let mut weights = BTreeMap::new();
        for (&id, material) in materials {
            if let Bsdf::Emitter { radiance } | Bsdf::VertexEmitter { radiance } = material {
                weights.insert(id, radiance.iter().sum());
            }
        }
        weights
    }

    fn pack(device: &Device, materials: BTreeMap<NodeId, Bsdf>) -> Result<Vec<[f32; 8]>> {
        let limit = device.limits().max_storage_buffer_binding_size as usize;
        let default_optics = [0.0_f32, 1.5, 0., 0., 0., 0., 0., 0.];
        let mut optics = vec![default_optics];
        let mut films = Vec::new();
        for (id, material) in materials {
            let index = id.0 as usize;
            ensure!(index < limit / 32, "material index exceeds device storage limit");
            let mut params = [0.; 2];
            let mut sigma = [0.; 3];
            let mut priority = 0.;
            let (kind, ior) = match material {
                Bsdf::Principled {
                    ior,
                } => (0., ior),
                Bsdf::Emitter { radiance } | Bsdf::VertexEmitter { radiance } => {
                    if matches!(material, Bsdf::VertexEmitter { .. }) {
                        params[0] = 1.;
                    }
                    for value in radiance {
                        ensure!(value.is_finite() && value >= 0., "invalid emitted radiance");
                    }
                    sigma = radiance;
                    (5., 1.)
                }
                Bsdf::ThinFilm {
                    ior,
                    thickness_nm,
                    variation_nm,
                } => {
                    ensure!(
                        thickness_nm.is_finite() && (0.0..=thickness_nm).contains(&variation_nm),
                        "invalid film thickness or variation"
                    );
                    params = [thickness_nm, variation_nm];
                    (3., ior)
                }
                Bsdf::SpectralFilm {
                    ior,
                    size: [width, height],
                    thickness_nm,
                } => {
                    ensure!(
                        width > 0
                            && height > 0
                            && u64::from(width) * u64::from(height) == thickness_nm.len() as u64,
                        "film grid dimensions do not match thickness samples"
                    );
                    for &h in thickness_nm.iter() {
                        ensure!((0.0..=4000.).contains(&h), "film must be in the range 0..4000 nm");
                    }
                    films.push((index, width as usize, thickness_nm));
                    sigma = [width as f32, height as f32, 0.];
                    params[0] = -1.;
                    (3., ior)
                }
                Bsdf::Wood {
                    spacing,
                }
                | Bsdf::FiguredWood {
                    spacing,
                } => {
                    ensure!(spacing.is_finite() && spacing > 0., "invalid wood ring spacing");
                    if matches!(material, Bsdf::FiguredWood { .. }) {
                        params[1] = 1.;
                    }
                    params[0] = spacing;
                    (4., 1.5)
                }
                Bsdf::Oak {
                    transported,
                } => {
                    params[1] = if transported {
                        3.
                    } else {
                        2.
                    };
                    (4., 1.5)
                }
                Bsdf::Layered {
                    ior,
                    anisotropy,
                    rotation,
                    clearcoat,
                    coat_roughness,
                } => {
                    ensure!(
                        (-1.0..=1.0).contains(&anisotropy)
                            && rotation.is_finite()
                            && (0.0..=1.0).contains(&clearcoat)
                            && (0.04..=1.0).contains(&coat_roughness),
                        "invalid material layer"
                    );
                    params = [clearcoat, coat_roughness];
                    sigma = [anisotropy, rotation, 0.];
                    (6., ior)
                }
                Bsdf::Diffusion {
                    ior,
                    transport,
                    transmission,
                } => {
                    ensure!((0. ..=1.).contains(&transmission), "invalid diffuse transmission");
                    for rate in transport {
                        ensure!(rate >= 0. && rate.is_finite(), "invalid transport coefficient");
                    }
                    params[0] = transmission;
                    sigma = transport;
                    (7., ior)
                }
                Bsdf::Lambert => (1., 1.),
                Bsdf::Glass {
                    ior,
                } => (2., ior),
                Bsdf::Medium {
                    ior,
                    absorption,
                }
                | Bsdf::Subsurface {
                    ior,
                    absorption,
                    ..
                }
                | Bsdf::Boundary {
                    ior,
                    absorption,
                    ..
                }
                | Bsdf::RoughGlass {
                    ior,
                    absorption,
                } => {
                    if let Bsdf::Boundary { priority: rank, .. } = material {
                        priority = f32::from(rank);
                    }
                    if matches!(material, Bsdf::RoughGlass { .. } | Bsdf::Boundary { rough: true, .. }) {
                        params[0] = 1.;
                    }
                    if let Bsdf::Subsurface { scattering, .. }
                        | Bsdf::Boundary { scattering, .. } = material
                    {
                        ensure!(scattering.is_finite() && scattering >= 0., "invalid scattering rate");
                        params[1] = scattering;
                    }
                    for coefficient in absorption {
                        ensure!(
                            coefficient.is_finite() && coefficient >= 0.,
                            "invalid absorption coefficient"
                        );
                    }
                    sigma = absorption;
                    (2., ior)
                }
            };
            ensure!(ior.is_finite() && ior >= 1.0, "expected finite IOR >= 1");
            optics.resize(index + 1, default_optics);
            optics[index] = [kind, ior, params[0], params[1], sigma[0], sigma[1], sigma[2], priority];
        }
        if !films.is_empty() {
            // Pack auxiliary data in absorption lanes behind the material table.
            // Leave model lanes at their defaults for unbound higher node IDs.
            let weights = optics.len();
            let mut rows = weights + d65::WEIGHTS.len();
            for (_, _, grid) in &films {
                rows += 1 + grid.len().div_ceil(4);
            }
            ensure!(rows <= (limit / 32).min(1 << 24), "film exceeds optics buffer limit");
            optics.reserve(rows - weights);
            let append = |target: &mut Vec<[f32; 8]>, data: &[f32]| {
                let mut row = default_optics;
                row[4..4 + data.len()].copy_from_slice(data);
                target.push(row);
            };
            for row in d65::WEIGHTS {
                append(&mut optics, &row);
            }
            for (index, width, grid) in films {
                optics[index][3] = optics.len() as f32;
                optics[index][6] = weights as f32;
                let south = grid[..width].iter().sum::<f32>() / width as f32;
                let north = grid[grid.len() - width..].iter().sum::<f32>() / width as f32;
                append(&mut optics, &[south, north]);
                for chunk in grid.chunks(4) {
                    append(&mut optics, chunk);
                }
            }
        }
        Ok(optics)
    }

    /// Update animated optical overrides without rebuilding the geometry cache.
    pub fn set_materials(&mut self, materials: BTreeMap<NodeId, Bsdf>) -> Result<()> {
        let emitters = Self::emitter_weights(&materials);
        let refractors = caustics::refractors(&materials);
        let boundaries = light_paths::boundaries(&materials);
        let values = Self::pack(&self.device, materials)?;
        self.boundaries = boundaries;
        self.refractors = refractors;
        self.emitters = emitters;
        self.opaque_only = specialized::eligible(&values);
        self.materials = upload(&self.device, &values);
        self.reset();
        Ok(())
    }

    pub fn new(device: &Device, queue: &Queue, lighting: Lighting) -> Result<Self> {
        ensure!(device.features().contains(REQUIRED), "path tracing needs Vulkan ray queries");
        let limit = device.limits().max_storage_buffer_binding_size as usize;
        let Lighting {
            environment,
            lights,
            materials,
        } = lighting;
        ensure!(environment.texels.len() <= limit / 16, "environment exceeds device storage limit");
        ensure!(lights.len() <= limit / size_of::<lights::Panel>(), "too many area lights");
        let emitters = Self::emitter_weights(&materials);
        let refractors = caustics::refractors(&materials);
        let boundaries = light_paths::boundaries(&materials);
        let optics = Self::pack(device, materials)?;
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Prism path tracer"),
            source: ShaderSource::Wgsl(
                concat!(
                    include_str!("frame.wgsl"),
                    "\n",
                    include_str!("camera_samples.wgsl"),
                    "\n",
                    include_str!("sequence.wgsl"),
                    "\n",
                    include_str!("../trace.wgsl"),
                    "\n",
                    include_str!("media.wgsl"),
                    "\n",
                    include_str!("bsdf.wgsl"),
                    "\n",
                    include_str!("layers.wgsl"),
                    "\n",
                    include_str!("interface.wgsl"),
                    "\n",
                    include_str!("lights.wgsl"),
                    "\n",
                    include_str!("film.wgsl"),
                    "\n",
                    include_str!("texture.wgsl"),
                    "\n",
                    include_str!("volume.wgsl"),
                    "\n",
                    include_str!("emission.wgsl"),
                    "\n",
                    include_str!("aov.wgsl"),
                    "\n",
                    include_str!("integrator.wgsl"),
                    "\n",
                    include_str!("wavefront.wgsl"),
                    "\n",
                    include_str!("specialized.wgsl"),
                    "\n",
                    include_str!("reservoir.wgsl"),
                    "\n",
                    include_str!("direct_reuse.wgsl"),
                    "\n",
                    include_str!("replay.wgsl"),
                    "\n",
                    include_str!("shift.wgsl"),
                    "\n",
                    include_str!("caustics.wgsl"),
                    "\n",
                    include_str!("focused.wgsl"),
                    "\n",
                    include_str!("photons.wgsl"),
                    "\n",
                    include_str!("connections.wgsl")
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Progressive path tracing"),
            layout: None,
            module: &shader,
            entry_point: Some("render"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            shader,
            backend: Backend::Megakernel,
            scheduler: None,
            specialized: None,
            opaque_only: specialized::eligible(&optics),
            timer: None,
            timings: None,
            resampling: Resampling::Off,
            replay: None,
            shifts: None,
            caustic_limit: 0.,
            sequence: SampleSequence::Independent,
            guiding: caustics::Mode::Off,
            panel_power: false,
            light_paths: LightPaths::default(),
            light_passes: None,
            boundaries,
            refractors,
            cache: Default::default(),
            environment: upload(device, &environment.texels),
            env_size: environment.size,
            sky_flags: environment.sampling_flags,
            portal: environment.portal,
            materials: upload(device, &optics),
            textures: texture::Atlas::build(device, queue, &TextureSet::default())?,
            emitters,
            grid: volume::Grid::empty(device),
            volume_anisotropy: 0.,
            lights,
            history: None,
            previous_direct: None,
            shutter_counts: [0; 2],
            lens: None,
            sampling: None,
        })
    }

    /// Use a shifted 4D sequence for aperture and tent-filtered film
    /// samples (1.2 pixel radius) and rotate the order of primary light
    /// samples per group. Reservoir modes retain seeded replay.
    pub fn set_filtered_camera(&mut self, enabled: bool) {
        let sequence = if enabled {
            SampleSequence::Filtered
        } else {
            SampleSequence::Independent
        };
        self.change_sequence(sequence);
    }

    fn change_sequence(&mut self, sequence: SampleSequence) {
        if self.sequence != sequence {
            self.sequence = sequence;
            self.reset();
        }
    }

    /// Adaptive Halton estimates error across eight independent randomizations.
    /// Fixed counts keep the original single progressive sequence.
    pub fn set_sequence(&mut self, sequence: SampleSequence) -> Result<()> {
        if sequence == SampleSequence::Halton {
            ensure!(self.resampling == Resampling::Off, "Halton requires resampling off");
        }
        self.change_sequence(sequence);
        Ok(())
    }

    /// Optional, biased film setting. Bound individual light hits after a
    /// non-delta bounce followed by glass. Zero preserves the reference estimator.
    pub fn set_caustic_limit(&mut self, limit: f32) -> Result<()> {
        ensure!(limit.is_finite() && limit >= 0., "invalid caustic sample limit");
        ensure!(limit == 0. || self.light_passes.is_none(), "disable light paths before caustic clipping");
        if limit != self.caustic_limit {
            self.caustic_limit = limit;
            self.reset();
        }
        Ok(())
    }

    /// Guide half of Lambertian and a quarter of other opaque continuations
    /// toward a world-space sphere. The BSDF retains full support.
    pub fn set_caustic_guide(&mut self, guide: Option<(glam::DVec3, f32)>) -> Result<()> {
        if let Some((center, radius)) = guide {
            ensure!(
                center.is_finite() && radius.is_finite() && radius > 0.,
                "expected a finite, positive guide sphere"
            );
        }
        let mode = match guide {
            Some((center, radius)) => caustics::Mode::Manual(center, radius),
            None => caustics::Mode::Off,
        };
        self.set_guiding(mode);
        Ok(())
    }

    /// Opt into fixed-sample megakernel experiments. Progressive accumulation
    /// must submit one iteration per batch to synchronize reservoir banks.
    pub fn set_resampling(&mut self, mode: Resampling) -> Result<()> {
        if mode == self.resampling {
            return Ok(());
        }
        if mode != Resampling::Off {
            ensure!(!self.panel_power, "disable power-weighted panels before resampling");
            ensure!(self.light_passes.is_none(), "disable light paths before resampling");
            ensure!(self.sequence != SampleSequence::Halton, "disable Halton before resampling");
            ensure!(
                self.backend == Backend::Megakernel && mode.accepts_film(self.sampling),
                "resampling requires megakernel beauty or fixed film with direct reuse"
            );
        }
        if matches!(mode, Resampling::Indirect | Resampling::Path) && self.replay.is_none() {
            self.replay = Some(self.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("Path replay"),
                layout: None,
                module: &self.shader,
                entry_point: Some("replay_paths"),
                compilation_options: Default::default(),
                cache: None,
            }));
        }
        if matches!(mode, Resampling::Reconnect | Resampling::Hybrid) && self.shifts.is_none() {
            self.shifts = Some(self.device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some("Spatial path shifts"),
                layout: None,
                module: &self.shader,
                entry_point: Some("shift_paths"),
                compilation_options: Default::default(),
                cache: None,
            }));
        }
        self.resampling = mode;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.history = None;
    }

    pub fn samples(&self) -> u32 {
        match &self.history {
            Some(history) => history.samples,
            None => 0,
        }
    }

    /// Start a fresh still, with bounded work in flight for long captures.
    pub fn render(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
    ) -> Result<Output> {
        ensure!((1..=1 << 24).contains(&samples), "invalid sample count");
        self.reset();
        self.integrate(scene, view, size, settings, samples, false)
    }

    fn sum_banks(&self) -> u64 {
        if self.light_passes.is_some() {
            return 2;
        }
        if self.resampling == Resampling::Direct {
            return 8;
        }
        // Two extra vec4s hold replay history or eight running means.
        let replicated = self.sequence == SampleSequence::Halton
            && matches!(self.sampling, Some(Sampling::Adaptive { .. }));
        if replicated || self.resampling != Resampling::Off {
            3
        } else {
            1
        }
    }

    fn integrate(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
        motion: bool,
    ) -> Result<Output> {
        let mut left = samples;
        let mut blas_builds = 0;
        let mut tlas_builds = 0;
        let mut uploaded_vertices = 0;
        loop {
            let batch = if self.resampling == Resampling::Off && self.light_passes.is_none() {
                // Up to four paths per pixel at grazing film boundaries.
                if self.sky_flags & 32 != 0 {
                    left.min(2)
                } else {
                    left.min(8)
                }
            } else {
                1
            };
            let mut frame = self.submit(scene, view, size, settings, batch, motion)?;
            blas_builds += frame.stats.blas_builds;
            tlas_builds += frame.stats.tlas_builds;
            uploaded_vertices += frame.stats.uploaded_vertices;
            left -= batch;
            if left == 0 {
                frame.stats.blas_builds = blas_builds;
                frame.stats.tlas_builds = tlas_builds;
                frame.stats.uploaded_vertices = uploaded_vertices;
                return Ok(frame);
            }
            if self.samples().is_multiple_of(32) {
                self.device.poll(Maintain::Wait);
            }
        }
    }

    /// Add one bounded batch. The sample sequence is independent of batch size.
    pub fn accumulate(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
        count: u32,
    ) -> Result<Output> {
        ensure!(count > 0, "empty sample batch");
        self.submit(scene, view, size, settings, count, false)
    }

    fn submit(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
        count: u32,
        motion: bool,
    ) -> Result<Output> {
        let device = &self.device;
        let [width, height] = size;
        self.validate_uvs(scene)?;
        let max = device.limits().max_texture_dimension_2d;
        ensure!((1..=max).contains(&width) && (1..=max).contains(&height), "invalid image size");
        let pixels = u64::from(width) * u64::from(height);
        let bytes = pixels * 16 * self.sum_banks();
        if self.light_passes.is_some() {
            ensure!(count <= 1 && settings.mis, "light paths require one MIS iteration per batch");
            ensure!(self.grid.rate == 0. && self.grid.size[3] == 0, "light paths require surface transport");
            ensure!(!self.lights.is_empty() || self.env_size[0] > 0, "light paths require a panel or environment");
            ensure!(self.light_paths.method != LightMethod::Bidirectional || !self.lights.is_empty(),
                "bidirectional connections require a panel");
        }
        if self.resampling != Resampling::Off {
            ensure!(
                settings.mis
                    && ((count == 1 && !motion)
                        || (self.resampling == Resampling::Direct && motion && count <= 1)),
                "resampling requires one MIS iteration per submission, motion requires direct reuse"
            );
        }
        ensure!(
            bytes <= u64::from(device.limits().max_storage_buffer_binding_size),
            "accumulation exceeds device storage limit"
        );
        ensure!(
            count <= 16 && (count != 0 || (motion && self.sampling.is_some() && self.samples() > 0)),
            "submit 1 to 16 samples per batch"
        );
        ensure!((1..=32).contains(&settings.bounces), "use 1 to 32 bounces");
        let mut camera = view.camera;
        let aspect = width as f64 / height as f64;
        let mut aperture = [0.; 4];
        if let Some(lens) = self.lens {
            camera.perspective = true;
            camera.zoom = 2. * f64::from(lens.focal_mm)
                / (3.6 * f64::from(lens.sensor_height_mm) * aspect.min(1.));
            let axis = camera.axis().as_vec3();
            aperture = axis.extend(lens.focal_mm * 0.0005 / lens.f_number).to_array();
        }
        let inverse = camera.matrix(aspect).inverse().as_mat4();
        ensure!(
            camera.radius > 0.0
                && camera.zoom > 0.0
                && inverse.is_finite()
                && view.exposure.is_finite()
                && view.exposure >= 0.,
            "invalid camera or exposure"
        );
        let key = (!motion).then_some(Key {
            revision: scene.revision(),
            camera,
            size,
            settings,
        });
        let start = match &self.history {
            Some(history) if history.key == key => history.samples,
            _ => 0,
        };
        ensure!(start <= (1 << 24) - count, "sample counter exhausted");
        let optical = !self.opaque_only || self.grid.size[0] != 0;
        if self.backend == Backend::Specialized && self.emitters.is_empty() && self.sky_flags & 8 == 0 {
            self.scheduler = None;
            if !self.specialized.as_ref().is_some_and(|s| {
                s.covers(width * height, optical)
            }) {
                self.specialized = Some(specialized::Scheduler::new(device, &self.shader, width * height, optical)?);
            }
        } else if self.backend != Backend::Megakernel {
            self.specialized = None;
            ensure!(self.sampling.is_none(), "wavefront requires fixed-sample beauty");
            let needs_queue = match &self.scheduler {
                Some(scheduler) => !scheduler.covers(width * height),
                None => true,
            };
            if needs_queue {
                self.scheduler = Some(wavefront::Scheduler::new(device, &self.shader, width * height)?);
            }
        }
        let (aux_size, adaptive) = capture::layout(device, self.sampling, pixels, motion)?;
        let prior = self
            .previous_direct
            .as_ref()
            .filter(|old| start == 0 && old.compatible(scene, size, settings.seed));
        let (sources, meshes) = match &self.history {
            Some(history) if start != 0 && !motion => (history.sources.clone(), history.meshes),
            _ => self.sources(scene, camera, prior)?,
        };
        let (previous_clip, previous_axis) = match prior {
            Some(old) => old.projection(aspect),
            None => ([[0.; 4]; 4], [0.; 4]),
        };
        // Geometry is constant within each shutter stratum. A zero-count
        // midpoint pass refreshes AOVs without changing the guide cache.
        let new_time = motion && start.is_multiple_of(self.shutter_counts[1].max(1));
        let targets = match &self.history {
            Some(history) if count == 0 || (start != 0 && !new_time) => history.targets,
            _ => self.targets(scene, camera.target),
        };
        let launch = match &self.history {
            _ if self.light_passes.is_none() => ([0.; 4], 0.),
            Some(history) if count == 0 || (start != 0 && !new_time) => history.launch,
            _ => self.emission_bound(scene, camera.target),
        };
        let launch_targets = match &self.history {
            _ if self.light_paths.method != LightMethod::Focused => caustics::Targets::default(),
            Some(history) if count == 0 || (start != 0 && !new_time) => history.launch_targets,
            _ => self.object_targets(scene, camera.target, &self.boundaries),
        };
        let mut radius = self.light_paths.radius;
        if radius == 0. {
            radius = 0.02 * camera.radius as f32;
        }
        let mut flags = self.sky_flags;
        if self.power_panels() {
            flags |= 64;
        }
        let frame = Frame {
            emission_bound: launch.0,
            launch_targets,
            transport: [
                self.light_paths.method as u32 as f32,
                self.light_paths.paths as f32,
                radius,
                launch.1,
            ],
            current_clip: camera.matrix(aspect).as_mat4().to_cols_array_2d(),
            previous_clip,
            previous_axis,
            di: [height, u32::from(prior.is_some()), self.shutter_counts[1], flags],
            axis: camera.axis().as_vec3().extend(0.).to_array(),
            adaptive,
            inverse: inverse.to_cols_array_2d(),
            radius: camera.radius as f32,
            exposure: view.exposure,
            start,
            count,
            seed: settings.seed,
            bounces: settings.bounces,
            mis: settings.mis.into(),
            panels: self.lights.len() as u32,
            env_size: self.env_size,
            meshes,
            options: self.resampling as u32,
            width,
            caustic_limit: self.caustic_limit,
            camera_pattern: if self.resampling == Resampling::Off {
                self.sequence as u32
            } else {
                0
            },
            texture_nodes: self.textures.nodes,
            targets,
            grid_size: self.grid.size,
            grid_min: (self.grid.min - camera.target).as_vec3().extend(self.grid.rate).to_array(),
            grid_inverse: self.grid.inverse,
            grid_albedo: [
                self.grid.albedo[0],
                self.grid.albedo[1],
                self.grid.albedo[2],
                self.volume_anisotropy,
            ],
            lens: aperture,
            focus: [self.lens.map_or(0., |lens| lens.focus_m), 0., 0., 0.],
        };
        let params = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Path frame"),
            contents: bytemuck::bytes_of(&frame),
            usage: BufferUsages::UNIFORM,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut geometry = if (start == 0 || count == 0) && self.sampling.is_some() {
            Some(capture::Geometry::new(camera, scene, size, &self.cache))
        } else {
            None
        };
        let timing = self.timings.as_ref().map(|_| {
            device.create_query_set(&QuerySetDescriptor {
                label: Some("Scene and transport time"),
                ty: QueryType::Timestamp,
                count: 3,
            })
        });
        profile::mark(&mut encoder, timing.as_ref(), 0);
        let world = self.cache.sync(device, &mut encoder, scene, camera.target)?;
        if start == 0 {
            let sum = device.create_buffer(&BufferDescriptor {
                label: Some("Linear HDR sum"),
                size: bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let guides = device.create_buffer(&BufferDescriptor {
                label: Some("Prism film guides and statistics"),
                size: aux_size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if let Some(old) = prior {
                old.copy_to(&mut encoder, &sum);
            }
            self.history = Some(History {
                launch,
                launch_targets,
                targets,
                direct_frame: None,
                guides,
                sources: sources.clone(),
                meshes,
                geometry: geometry.take(),
                key,
                sum,
                samples: 0,
            });
        }
        let history = self.history.as_mut().unwrap();
        history.targets = targets;
        history.launch = launch;
        history.launch_targets = launch_targets;
        if count == 0 {
            history.geometry = geometry;
        }
        let image = device.create_texture(&TextureDescriptor {
            label: Some("Path display"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = image.create_view(&Default::default());
        let entries = [
            BindGroupEntry {
                binding: 0,
                resource: world.tlas.as_binding(),
            },
            BindGroupEntry {
                binding: 1,
                resource: params.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 2,
                resource: world.instances.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 3,
                resource: world.attributes.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 4,
                resource: BindingResource::TextureView(&target),
            },
            BindGroupEntry {
                binding: 5,
                resource: history.sum.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 6,
                resource: self.environment.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 7,
                resource: sources.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 8,
                resource: self.materials.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 9,
                resource: self.grid.buffer.as_entire_binding(),
            },
            BindGroupEntry {
                binding: 14,
                resource: BindingResource::TextureView(&self.textures.view),
            },
            BindGroupEntry {
                binding: 10,
                resource: history.guides.as_entire_binding(),
            },
        ];
        profile::mark(&mut encoder, timing.as_ref(), 1);
        profile::mark(&mut encoder, self.timer.as_ref(), 0);
        if let Some(light) = &self.light_passes && count > 0 {
            light.encode(device, &mut encoder, &entries, size, self.light_paths.paths);
        } else if let Some(scheduler) = &self.specialized {
            scheduler.encode(device, &mut encoder, &entries, size, &frame, optical);
        } else if let Some(scheduler) = &self.scheduler {
            scheduler.encode(device, &mut encoder, &entries, size, &frame);
        } else {
            let (pipeline, bindings) = match self.resampling {
                Resampling::Indirect | Resampling::Path => {
                    (self.replay.as_ref().unwrap(), &entries[..11])
                }
                Resampling::Reconnect | Resampling::Hybrid => {
                    (self.shifts.as_ref().unwrap(), &entries[..11])
                }
                _ => (&self.pipeline, &entries[..]),
            };
            let group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("Path resources"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: bindings,
            });
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        profile::mark(&mut encoder, self.timer.as_ref(), 1);
        if let (Some(queries), Some(pending)) = (&timing, &mut self.timings) {
            profile::mark(&mut encoder, Some(queries), 2);
            let target = device.create_buffer(&BufferDescriptor {
                label: Some("Frame timings"),
                size: 24,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            encoder.resolve_query_set(queries, 0..3, &target, 0);
            pending.push(target);
        }
        self.queue.submit([encoder.finish()]);
        world.retain_until_complete(&self.queue);
        let stats = world.stats;
        history.samples += count;
        if count != 0
            && self.resampling == Resampling::Direct
            && history.samples == self.shutter_counts[0]
        {
            // The reservoir belongs to the last evaluated geometry, while
            // the compositing guides describe the shutter midpoint.
            history.direct_frame = Some(direct_reuse::DirectFrame {
                geometry: capture::Geometry::new(camera, scene, size, &self.cache),
                seed: settings.seed,
                last_seed: settings.seed.wrapping_add(start),
                sum: history.sum.clone(),
                bank: 1 + (start & 1),
            });
        }
        Ok(Output {
            image,
            stats,
        })
    }

    /// Retrieve scene-linear radiance before exposure or display mapping.
    pub fn read_linear(&self) -> Result<Vec<[f32; 3]>> {
        let Some(history) = &self.history else {
            anyhow::bail!("no accumulated samples");
        };
        let bytes = history.sum.size() / self.sum_banks();
        let values = self.download_prefix::<[f32; 4]>(&history.sum, bytes)?;
        let mut result = Vec::with_capacity(values.len());
        for [r, g, b, n] in values {
            ensure!(r.is_finite() && g.is_finite() && b.is_finite() && n > 0., "invalid path radiance");
            result.push([r / n, g / n, b / n]);
        }
        Ok(result)
    }

    fn download<T: Pod>(&self, source: &Buffer) -> Result<Vec<T>> {
        self.download_prefix(source, source.size())
    }

    fn download_prefix<T: Pod>(&self, source: &Buffer, size: u64) -> Result<Vec<T>> {
        self.download_range(source, 0, size)
    }

    fn download_range<T: Pod>(&self, source: &Buffer, offset: u64, size: u64) -> Result<Vec<T>> {
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some("Linear readback"),
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, offset, &buffer, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(MapMode::Read, move |status| {
            let _ = tx.send(status);
        });
        self.device.poll(Maintain::Wait);
        rx.recv()??;
        let bytes = buffer.slice(..).get_mapped_range();
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }
}
