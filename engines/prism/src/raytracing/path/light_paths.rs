//! Opt-in light-side transport. Each iteration builds a fresh photon grid
//! and pairs camera subpaths with independently sampled light subpaths.
use super::*;
use anyhow::Context;
use glam::DVec3;

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum LightMethod {
    #[default]
    Off = 0,
    Photon = 1,
    Sppm = 2,
    Bidirectional = 4,
    Combined = 6,
    /// Fixed-radius photons with per-object launch proposals and power-weighted panels.
    Focused = 9,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightPaths {
    pub method: LightMethod,
    /// Number of emitted paths per camera iteration, including misses.
    pub paths: u32,
    /// Initial search radius in world units. Zero selects 2% of camera radius.
    pub radius: f32,
}

impl Default for LightPaths {
    fn default() -> Self {
        Self {
            method: LightMethod::Off,
            paths: 32768,
            radius: 0.,
        }
    }
}

#[derive(Default, Debug)]
pub struct LightStats {
    pub emitted: u32,
    pub deposited: u32,
    pub specular_paths: u32,
    pub merges: u32,
    pub connections: u32,
    pub reflections: u32,
    pub transmissions: u32,
    pub deepest_chain: u32,
    pub indirect_vertices: u32,
    pub indirect_connections: u32,
    pub sky_deposits: u32,
    pub film_events: u32,
}

pub(super) struct Passes {
    emit: ComputePipeline,
    camera: ComputePipeline,
    map: Buffer,
}

impl PathTracer {
    /// Sample rectangular lights by emitted power without enabling photon mapping.
    /// Focused photons always use this distribution for both path directions.
    pub fn set_panel_power_sampling(&mut self, enabled: bool) -> Result<()> {
        ensure!(!enabled || self.resampling == Resampling::Off, "disable resampling before panel power sampling");
        if self.panel_power != enabled {
            self.panel_power = enabled;
            self.reset();
        }
        Ok(())
    }

    pub(super) fn power_panels(&self) -> bool {
        self.panel_power || self.light_paths.method == LightMethod::Focused
    }

    pub fn set_light_paths(&mut self, options: LightPaths) -> Result<()> {
        if self.light_paths == options {
            return Ok(());
        }
        let enabled = options.method != LightMethod::Off;
        if enabled {
            ensure!(
                self.backend == Backend::Megakernel && self.resampling == Resampling::Off,
                "light paths require the megakernel with resampling disabled"
            );
            ensure!(
                !matches!(self.sampling, Some(Sampling::Adaptive { .. })),
                "light paths require fixed sampling"
            );
            ensure!(self.caustic_limit == 0., "disable caustic clipping before light paths");
            let limits = self.device.limits();
            ensure!(
                limits.max_storage_buffers_per_shader_stage >= 9,
                "light paths require nine storage buffers"
            );
            ensure!(
                (1..=1_048_576).contains(&options.paths)
                    && 48 + u64::from(options.paths) * 80
                        <= u64::from(limits.max_storage_buffer_binding_size),
                "invalid light path budget"
            );
            ensure!(
                options.radius == 0. || (options.radius > 0. && options.radius.powi(2).is_normal()),
                "invalid photon radius"
            );
            if self.light_passes.is_none() || options.paths != self.light_paths.paths {
                self.light_passes = Some(Passes::new(&self.device, &self.shader, options.paths));
            }
        } else {
            self.light_passes = None;
        }
        self.light_paths = options;
        self.reset();
        Ok(())
    }

    /// Squared support radius, effective count and total accepted photons
    /// at each pixel of the current stratum. The fourth component is reserved.
    pub fn read_photon_state(&self) -> Result<Vec<[f32; 4]>> {
        ensure!(
            matches!(
                self.light_paths.method,
                LightMethod::Photon | LightMethod::Focused | LightMethod::Sppm | LightMethod::Combined
            ),
            "choose photon mapping or SPPM"
        );
        let history = self.history.as_ref().context("render before inspecting photon state")?;
        let bytes = history.sum.size() / 2;
        self.download_range(&history.sum, bytes, bytes)
    }

    /// Last iteration only. Colour accumulation is never read back here.
    pub fn read_light_stats(&self) -> Result<LightStats> {
        let pass = self.light_passes.as_ref().context("light paths are disabled")?;
        ensure!(self.samples() > 0, "render before reading light statistics");
        let counters = self.download_prefix::<u32>(&pass.map, 48)?;
        Ok(LightStats {
            emitted: counters[0],
            deposited: counters[1],
            specular_paths: counters[2],
            merges: counters[3],
            connections: counters[4],
            reflections: counters[5],
            transmissions: counters[6],
            deepest_chain: counters[7],
            indirect_vertices: counters[8],
            indirect_connections: counters[9],
            sky_deposits: counters[10],
            film_events: counters[11],
        })
    }

    /// Cover *all* smooth boundaries, independently of the eight camera cones.
    /// Environment emission starts beyond every scene and panel bound.
    pub(super) fn emission_bound(&self, scene: &Scene, origin: DVec3) -> ([f32; 4], f32) {
        if !self.cache.streams.is_empty() {
            // Unknown GPU extents preclude a finite environment launch disk.
            // Panel emission retains full cosine support.
            return ([0.; 4], 0.);
        }
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        let mut far = 0_f64;
        for draw in scene.draws() {
            let mesh = &scene.meshes()[draw.mesh.index()];
            for point in mesh.bounds().corners() {
                let p = draw.transform.transform_point3(point) - origin;
                far = far.max(p.length());
                if self.boundaries.contains(&draw.id) {
                    min = min.min(p);
                    max = max.max(p);
                }
            }
        }
        for panel in &self.lights {
            far =
                far.max(panel.center.distance(origin) + f64::from(panel.u.length() + panel.v.length()));
        }
        if !min.is_finite() {
            return ([0.; 4], 0.);
        }
        let center = (min + max) * 0.5;
        let mut radius = 0_f64;
        for draw in scene.draws() {
            if !self.boundaries.contains(&draw.id) {
                continue;
            }
            let mesh = &scene.meshes()[draw.mesh.index()];
            for vertex in mesh.vertices() {
                let point =
                    draw.transform.transform_point3(glam::Vec3::from(vertex.position).as_dvec3());
                radius = radius.max((point - origin).distance(center));
            }
        }
        // The distance is stored separately from the sphere.
        let guide = center.as_vec3().extend((radius * 1.0001) as f32).to_array();
        (guide, (far + center.length() + radius) as f32)
    }
}

pub(super) fn boundaries(materials: &BTreeMap<NodeId, Bsdf>) -> std::collections::BTreeSet<NodeId> {
    let mut ids = std::collections::BTreeSet::new();
    for (&id, material) in materials {
        // Keep the launch disk consistent with delta_boundary in photons.wgsl.
        // At zero scattering the subsurface encoding equals an absorbing medium.
        if matches!(
            material,
            Bsdf::Glass { .. }
                | Bsdf::Medium { .. }
                | Bsdf::ThinFilm { .. }
                | Bsdf::SpectralFilm { .. }
                | Bsdf::Boundary {
                    scattering: 0.,
                    rough: false,
                    ..
                }
                | Bsdf::Subsurface {
                    scattering: 0.,
                    ..
                }
        ) {
            ids.insert(id);
        }
    }
    ids
}

#[test]
fn launch_disk_includes_only_non_scattering_subsurface_boundaries() {
    let mut materials = BTreeMap::new();
    for (id, scattering) in [(NodeId(1), 0.), (NodeId(2), 1.)] {
        materials.insert(
            id,
            Bsdf::Subsurface {
                ior: 1.5,
                absorption: [0.1; 3],
                scattering,
            },
        );
    }
    assert_eq!(boundaries(&materials), [NodeId(1)].into());
}

impl Passes {
    fn new(device: &Device, shader: &ShaderModule, paths: u32) -> Self {
        let pipeline = |name| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let map = device.create_buffer(&BufferDescriptor {
            label: Some("Light vertices and photon hash chains"),
            size: 48 + u64::from(paths) * 80,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            emit: pipeline("emit_paths"),
            camera: pipeline("trace_connections"),
            map,
        }
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        resources: &[BindGroupEntry<'_>],
        size: [u32; 2],
        paths: u32,
    ) {
        encoder.clear_buffer(&self.map, 0, None);
        let launch = |pipeline: &ComputePipeline,
                      indices: &[usize],
                      groups: [u32; 2],
                      cmd: &mut CommandEncoder| {
            let mut entries = Vec::new();
            for &i in indices {
                entries.push(resources[i].clone());
            }
            entries.push(BindGroupEntry {
                binding: 15,
                resource: self.map.as_entire_binding(),
            });
            let group = device.create_bind_group(&BindGroupDescriptor {
                label: Some("Light path resources"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let mut pass = cmd.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups[0], groups[1], 1);
        };
        launch(&self.emit, &[0, 1, 2, 3, 6, 7, 8, 10], [paths.div_ceil(64), 1], encoder);
        launch(
            &self.camera,
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            [size[0].div_ceil(8), size[1].div_ceil(8)],
            encoder,
        );
    }
}
