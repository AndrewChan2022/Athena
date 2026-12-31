//! One film output pipeline for cached geometry and live simulations.
use anyhow::{Result, bail};
use athena_prism::{
    capture::{Headless, read_texture},
    raytracing::path::{ColorSpace, ExrChannels, LightMethod, Motion, PatchTemporal, PathTracer, Sampling, Temporal},
};
use std::path::Path;

pub struct Output {
    pub(super) macro_lens: bool,
    pub(super) mist_only: bool,
    space: ColorSpace,
    channels: Option<ExrChannels>,
    motion: Motion,
    grade: Option<super::curve::Look>,
}

impl Output {
    pub fn reference_beauty(mode: &str) -> Result<Self> {
        let mut output = Self::from_environment(mode)?;
        if output.channels.is_some() {
            output.channels = Some(ExrChannels::Beauty);
        }
        Ok(output)
    }

    pub fn from_environment(mode: &str) -> Result<Self> {
        let space = match std::env::var("PRISM_EXR_SPACE").as_deref() {
            Ok("acescg") => ColorSpace::AcesCg,
            Ok("srgb") | Err(std::env::VarError::NotPresent) => ColorSpace::LinearSrgb,
            _ => bail!("expected PRISM_EXR_SPACE=srgb or acescg"),
        };
        let channels = match std::env::var("PRISM_EXR_CHANNELS").as_deref() {
            Ok("beauty") => Some(ExrChannels::Beauty),
            Ok("composite") => Some(ExrChannels::Composite),
            Ok("full") => Some(ExrChannels::Full),
            Err(std::env::VarError::NotPresent) => None,
            _ => bail!("expected PRISM_EXR_CHANNELS=beauty, composite or full"),
        };
        if mode == "raw" && channels.is_some() {
            bail!("EXR output requires film sampling");
        }
        Ok(Self {
            space,
            channels,
            motion: Motion::default(),
            macro_lens: false,
            mist_only: false,
            grade: super::look::grade(mode)?,
        })
    }
}

pub enum Delivery {
    Raw,
    Spatial,
    RestirDirect,
    Light(LightMethod),
    HaltonRaw,
    HaltonSpatial,
    HaltonPatch,
    Interference,
    Interior,
    HaltonAdaptive,
    HaltonTemporal(PatchTemporal),
    Robust,
    Shutter,
    Linear(Motion),
    Filtered {
        temporal: Temporal,
        exr: bool,
    },
}

impl Delivery {
    pub fn new(mode: &str, liquid: bool, strata: u32) -> Result<Self> {
        match mode {
            "raw" => Ok(Self::Raw),
            "spatial" if liquid && strata > 1 => Ok(Self::Shutter),
            "spatial" if liquid => Ok(Self::Robust),
            "spatial" => Ok(Self::Spatial),
            "restir-di" => Ok(Self::RestirDirect),
            "photon" => Ok(Self::Light(LightMethod::Photon)),
            "focused" => Ok(Self::Light(LightMethod::Focused)),
            "sppm" => Ok(Self::Light(LightMethod::Sppm)),
            "bdpt" => Ok(Self::Light(LightMethod::Bidirectional)),
            "combined" => Ok(Self::Light(LightMethod::Combined)),
            "halton-raw" => Ok(Self::HaltonRaw),
            "halton" => Ok(Self::HaltonSpatial),
            "interference" => Ok(Self::Interference),
            "interior" => Ok(Self::Interior),
            "halton-patch" => Ok(Self::HaltonPatch),
            "halton-adaptive" if strata == 1 => Ok(Self::HaltonAdaptive),
            "halton-adaptive" => bail!("halton-adaptive requires one shutter time"),
            "halton-temporal" => Ok(Self::HaltonTemporal(PatchTemporal::default())),
            "linear" => Ok(Self::Linear(Motion::default())),
            "svgf" | "exr" => Ok(Self::Filtered {
                temporal: Temporal::default(),
                exr: mode == "exr",
            }),
            _ => bail!(
                "expected raw, spatial, restir-di, photon, focused, sppm, bdpt, combined, halton-raw, halton, interference, interior, halton-patch, halton-adaptive, halton-temporal, linear, svgf or exr"
            ),
        }
    }

    pub fn uses_direct_reuse(&self) -> bool {
        matches!(self, Self::RestirDirect)
    }

    pub fn uses_halton(&self) -> bool {
        matches!(
            self,
            Self::Light(_) | Self::Interference | Self::Interior | Self::HaltonRaw | Self::HaltonSpatial | Self::HaltonPatch
                | Self::HaltonAdaptive | Self::HaltonTemporal(_)
        )
    }

    pub fn sampling(&self, strata: u32) -> Option<Sampling> {
        match self {
            Self::Raw => None,
            Self::HaltonAdaptive | Self::Filtered {
                ..
            } if strata == 1 => Some(Sampling::Adaptive {
                minimum: 32,
                relative: 0.06,
                absolute: 0.0005,
            }),
            _ => Some(Sampling::Fixed),
        }
    }

    pub fn seed(&self, frame: u32) -> u32 {
        match self {
            // Common sample coordinates across frames. Trace the current
            // shutter geometry again for every photon iteration.
            Self::Raw | Self::Linear(_) | Self::Light(LightMethod::Focused) => 17,
            _ => 17 + frame * 65537,
        }
    }

    pub fn write(
        &mut self,
        gpu: &Headless,
        tracer: &PathTracer,
        image: &wgpu::Texture,
        path: &Path,
        exposure: f32,
        output: &mut Output,
    ) -> Result<[f64; 3]> {
        let start = std::time::Instant::now();
        if matches!(self, Self::Raw) {
            let rgb = read_texture(&gpu.device, &gpu.queue, image)?;
            let save = std::time::Instant::now();
            rgb.save(path)?;
            return Ok([(save - start).as_secs_f64(), 0., save.elapsed().as_secs_f64()]);
        }
        let mut film = tracer.read_film()?;
        // Optional matched control from the very same radiance samples.
        // Keep the main sequence and its directory layout unchanged.
        if matches!(self, Self::HaltonPatch) && std::env::var("PRISM_SAVE_RAW").as_deref() == Ok("1") {
            let directory = path.with_file_name("unfiltered");
            std::fs::create_dir_all(&directory)?;
            let raw = directory.join(path.file_name().expect("frame filename"));
            film.write_png(&raw, &film.beauty(), exposure)?;
        }
        let filter = std::time::Instant::now();
        let (mut rgb, exr) = match self {
            Self::Raw => unreachable!(),
            Self::Shutter => (film.spatial_shutter(), false),
            Self::Robust => (film.spatial_robust(), false),
            Self::RestirDirect | Self::HaltonRaw => (film.beauty(), false),
            Self::Spatial | Self::HaltonSpatial => (film.spatial(), false),
            Self::Light(_) | Self::HaltonPatch | Self::HaltonAdaptive => (film.spatial_patch(), false),
            Self::Interference => (film.spatial_interference(), false),
            Self::Interior => (film.spatial_interior(), false),
            Self::HaltonTemporal(temporal) => (temporal.filter(&mut film), false),
            Self::Linear(motion) => {
                motion.update(&mut film);
                (film.beauty(), true)
            }
            Self::Filtered {
                temporal,
                exr,
            } => (temporal.filter(&mut film), *exr),
        };
        if output.macro_lens && matches!(self, Self::HaltonPatch | Self::HaltonSpatial | Self::Spatial) {
            if output.mist_only {
                super::tealight::optics::resolve_mist(
                    &mut rgb,
                    film.pixels(),
                    film.size()[0] as usize,
                    exposure,
                );
            }
            super::tealight::optics::develop(&mut rgb, film.size(), exposure);
        }
        let save = std::time::Instant::now();
        if let Some(grade) = &output.grade {
            let display = grade.apply(&rgb, film.size())?;
            film.write_png(path, &display, exposure)?;
        } else {
            film.write_png(path, &rgb, exposure)?;
        }
        if exr || output.channels.is_some() {
            let preset = output.channels.unwrap_or(ExrChannels::Full);
            if !exr && preset == ExrChannels::Full && !matches!(self, Self::HaltonTemporal(_)) {
                output.motion.update(&mut film);
            }
            film.write_exr_channels(&path.with_extension("exr"), &rgb, output.space, preset)?;
        }
        Ok([(filter - start).as_secs_f64(), (save - filter).as_secs_f64(), save.elapsed().as_secs_f64()])
    }
}
