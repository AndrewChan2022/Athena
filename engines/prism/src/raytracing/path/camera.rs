//! Physical aperture and time integration for offline captures.
use super::{Lighting, Output, PathTracer, ResidentSample, Settings, Volume, upload, volume::Grid};
use crate::{Scene, View};
use anyhow::{Result, ensure};

/// Scene distances are in metres. Vertical sensor size and focal length set
/// the framing independently of the preview camera's zoom.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub focal_mm: f32,
    pub sensor_height_mm: f32,
    pub f_number: f32,
    pub focus_m: f32,
}

impl Lens {
    pub(super) fn validate(self) -> Result<()> {
        for x in [self.focal_mm, self.sensor_height_mm, self.f_number, self.focus_m] {
            ensure!(x.is_finite() && x > 0., "lens parameters must be positive and finite");
        }
        ensure!(self.focus_m > self.focal_mm * 0.001, "focus must be beyond the focal length");
        Ok(())
    }
}

/// Stratified midpoint quadrature of a uniform shutter. All pixels see the
/// same instantaneous geometry within a stratum, including secondary rays.
#[derive(Clone, Copy, Debug)]
pub struct Shutter {
    pub open_s: f64,
    pub duration_s: f64,
    pub strata: u32,
}

impl Shutter {
    pub fn from_angle(open_s: f64, fps: f64, degrees: f64, strata: u32) -> Result<Self> {
        ensure!(
            fps.is_finite() && fps > 0. && (0.0..=360.0).contains(&degrees),
            "invalid frame rate or shutter angle"
        );
        let shutter = Self {
            open_s,
            duration_s: degrees / (360. * fps),
            strata,
        };
        shutter.validate()?;
        Ok(shutter)
    }

    fn validate(self) -> Result<()> {
        ensure!(
            self.strata > 0
                && self.duration_s >= 0.
                && self.open_s.is_finite()
                && (self.open_s + self.duration_s).is_finite(),
            "invalid shutter"
        );
        Ok(())
    }
}

/// Fully evaluated scene at one instant, independent of the source of motion.
pub struct SceneSample {
    pub scene: Scene,
    pub view: View,
    pub lighting: Lighting,
    pub volume: Option<Volume>,
    pub lens: Option<Lens>,
}

impl PathTracer {
    /// None restores the original pinhole or orthographic camera.
    pub fn set_lens(&mut self, lens: Option<Lens>) -> Result<()> {
        if let Some(lens) = lens {
            lens.validate()?;
        }
        if self.lens != lens {
            self.reset();
            self.lens = lens;
        }
        Ok(())
    }

    /// Compatibility API for a scene using the tracer's static optical state.
    pub fn render_shutter(
        &mut self,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
        shutter: Shutter,
        mut evaluate: impl FnMut(f64) -> Result<(Scene, View)>,
    ) -> Result<Output> {
        self.expose(size, settings, samples, shutter, |_, time| evaluate(time))
    }

    /// Evaluate geometry, optics and illumination together in time order.
    /// With auxiliary film, even stratum counts request one extra evaluation
    /// at the exact midpoint for geometry alone. All radiance samples keep
    /// their original time, weight and random sequence.
    pub fn render_exposure(
        &mut self,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
        shutter: Shutter,
        mut evaluate: impl FnMut(f64) -> Result<SceneSample>,
    ) -> Result<Output> {
        self.render_resident_exposure(
            size,
            settings,
            samples,
            shutter,
            |time| Ok(evaluate(time)?.into()),
        )
    }

    /// All resident buffers must originate on this tracer's device. A submitted
    /// vertex buffer stays immutable while retained for motion correspondence.
    pub fn render_resident_exposure(
        &mut self,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
        shutter: Shutter,
        mut evaluate: impl FnMut(f64) -> Result<ResidentSample>,
    ) -> Result<Output> {
        let prior = self
            .history
            .as_ref()
            .and_then(|h| h.geometry.as_ref())
            .map(|g| g.streams.clone())
            .unwrap_or_default();
        let saved = (
            self.environment.clone(),
            self.env_size,
            self.sky_flags,
            self.portal,
            self.materials.clone(),
            self.opaque_only,
            std::mem::take(&mut self.emitters),
            std::mem::take(&mut self.refractors),
            std::mem::take(&mut self.boundaries),
            self.grid.clone(),
            std::mem::take(&mut self.lights),
            self.lens,
        );
        // The studio returns a clone of the same immutable panorama at
        // every shutter time. Retain the allocation for this exposure only.
        let mut previous_sky = None;
        let result = self.expose(size, settings, samples, shutter, |tracer, time| {
            let ResidentSample {
                sample,
                volume,
                meshes,
            } = evaluate(time)?;
            tracer.cache.clear_streams();
            if !meshes.is_empty() {
                let draws = sample.scene.draws();
                for stream in meshes {
                    let draw = draws
                        .iter()
                        .find(|d| d.id == stream.node)
                        .ok_or_else(|| anyhow::anyhow!("missing resident mesh owner"))?;
                    let revision = sample.scene.meshes()[draw.mesh.index()].revision;
                    let buffer = &stream.vertices;
                    ensure!(
                        buffer.size() > 0
                            && buffer.size().is_multiple_of(if stream.instanced {
                                32
                            } else {
                                96
                            })
                            && buffer.size()
                                <= u64::from(tracer.device.limits().max_storage_buffer_binding_size)
                            && buffer.usage().contains(wgpu::BufferUsages::COPY_SRC)
                            && (stream.instanced
                                || buffer.usage().contains(wgpu::BufferUsages::BLAS_INPUT)),
                        "invalid resident RT triangle buffer"
                    );
                    ensure!(!tracer.cache.streams.contains_key(&revision), "duplicate resident mesh");
                    ensure!(
                        !matches!(
                            sample.lighting.materials.get(&draw.id),
                            Some(super::Bsdf::Emitter { .. })
                        ),
                        "resident emissive bounds are unsupported"
                    );
                    if matches!(
                        sample.lighting.materials.get(&draw.id),
                        Some(super::Bsdf::VertexEmitter { .. })
                    ) {
                        // Light sampling uses the CPU prototype as its bound.
                        let prototype = &sample.scene.meshes()[draw.mesh.index()];
                        ensure!(
                            !stream.instanced && buffer.size() == prototype.vertices().len() as u64 * 32,
                            "vertex emitter requires a matching static triangle list"
                        );
                    }
                    // The first stratum reprojects the last sampled surface.
                    // The midpoint AOV still needs the preceding midpoint.
                    let mut previous = prior.get(&revision);
                    if tracer.samples() == 0
                        && shutter.strata > 1
                        && let Some(old) = &tracer.previous_direct
                    {
                        previous = old.geometry.streams.get(&revision);
                    }
                    tracer.cache.stream(revision, stream, previous);
                }
            }
            let Lighting {
                environment,
                materials,
                lights,
            } = sample.lighting;
            let limit = tracer.device.limits().max_storage_buffer_binding_size as usize;
            ensure!(environment.texels.len() <= limit / 16, "environment exceeds device storage limit");
            ensure!(lights.len() <= limit / size_of::<super::lights::Panel>(), "too many area lights");
            if let Some(lens) = sample.lens {
                lens.validate()?;
            }
            tracer.lens = sample.lens;
            tracer.lights = lights;
            tracer.env_size = environment.size;
            tracer.sky_flags = environment.sampling_flags;
            tracer.portal = environment.portal;
            let reused = previous_sky.as_ref().is_some_and(|previous| {
                std::sync::Arc::ptr_eq(previous, &environment.texels)
            });
            if !reused {
                tracer.environment = upload(&tracer.device, &environment.texels);
                previous_sky = Some(environment.texels);
            }
            tracer.emitters = Self::emitter_weights(&materials);
            tracer.refractors = super::caustics::refractors(&materials);
            tracer.boundaries = super::light_paths::boundaries(&materials);
            let optics = Self::pack(&tracer.device, materials)?;
            tracer.opaque_only = super::specialized::eligible(&optics);
            tracer.materials = upload(&tracer.device, &optics);
            tracer.grid = match (sample.volume, volume) {
                (Some(volume), None) => Grid::new(&tracer.device, volume)?,
                (None, Some(volume)) => volume.grid(&tracer.device)?,
                (None, None) => Grid::empty(&tracer.device),
                _ => anyhow::bail!("choose one medium per sample"),
            };
            Ok((sample.scene, sample.view))
        });
        self.cache.clear_streams();
        (
            self.environment,
            self.env_size,
            self.sky_flags,
            self.portal,
            self.materials,
            self.opaque_only,
            self.emitters,
            self.refractors,
            self.boundaries,
            self.grid,
            self.lights,
            self.lens,
        ) = saved;
        result
    }

    fn expose(
        &mut self,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
        shutter: Shutter,
        mut evaluate: impl FnMut(&mut Self, f64) -> Result<(Scene, View)>,
    ) -> Result<Output> {
        shutter.validate()?;
        ensure!(
            (1..=1 << 24).contains(&samples) && samples.is_multiple_of(shutter.strata),
            "samples must be positive and divisible by shutter strata"
        );
        let previous = self.history.take();
        self.previous_direct = previous.as_ref().and_then(|history| history.direct_frame.clone());
        self.shutter_counts = [samples, samples / shutter.strata];
        let result = (|| {
            let mut builds = [0; 3];
            let mut last = None;
            let mut exposure = None;
            let multiple = shutter.strata > 1;
            let midpoint = shutter.open_s + shutter.duration_s * 0.5;
            for index in 0..shutter.strata {
                let guides = multiple && self.sampling.is_some() && index == shutter.strata / 2;
                if guides && shutter.strata.is_multiple_of(2) {
                    let (scene, view) = evaluate(self, midpoint)?;
                    ensure!(exposure == Some(view.exposure), "inconsistent midpoint exposure");
                    let pass = self.submit(&scene, &view, size, settings, 0, true)?;
                    builds[0] += pass.stats.blas_builds;
                    builds[1] += pass.stats.tlas_builds;
                    builds[2] += pass.stats.uploaded_vertices;
                }
                let u = (f64::from(index) + 0.5) / f64::from(shutter.strata);
                let (scene, view) = evaluate(self, shutter.open_s + shutter.duration_s * u)?;
                ensure!(
                    *exposure.get_or_insert(view.exposure) == view.exposure,
                    "exposure must stay fixed across shutter strata"
                );
                if guides && !shutter.strata.is_multiple_of(2) {
                    let pass = self.submit(&scene, &view, size, settings, 0, true)?;
                    builds[0] += pass.stats.blas_builds;
                    builds[1] += pass.stats.tlas_builds;
                    builds[2] += pass.stats.uploaded_vertices;
                }
                let frame =
                    self.integrate(&scene, &view, size, settings, samples / shutter.strata, multiple)?;
                builds[0] += frame.stats.blas_builds;
                builds[1] += frame.stats.tlas_builds;
                builds[2] += frame.stats.uploaded_vertices;
                last = Some(frame);
            }
            let mut frame = last.expect("positive number of time samples");
            frame.stats.blas_builds = builds[0];
            frame.stats.tlas_builds = builds[1];
            frame.stats.uploaded_vertices = builds[2];
            Ok(frame)
        })();
        self.previous_direct = None;
        self.shutter_counts = [0; 2];
        if result.is_err() {
            self.history = previous;
        } else if let Some(history) = &mut self.history {
            // A still must never continue a completed exposure with stale lights.
            history.key = None;
        }
        result
    }
}
