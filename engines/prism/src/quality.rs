//! Sampling policy shared by interactive hosts and offline captures.
use crate::{AntiAliasing, Mode, Scene, View};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QualityPreset {
    Performance,
    Balanced,
    #[default]
    Quality,
    Ultra,
    Fixed(AntiAliasing),
}

impl QualityPreset {
    pub const SETTLE_MS: u32 = 180;

    pub fn sampling(self, moving: bool) -> AntiAliasing {
        match (self, moving) {
            (Self::Fixed(aa), _) => aa,
            (Self::Performance, true) => AntiAliasing::Off,
            (Self::Performance | Self::Balanced, _) | (Self::Quality, true) => AntiAliasing::Fxaa,
            (Self::Quality, false) => AntiAliasing::Msaa4,
            (Self::Ultra, _) => AntiAliasing::Ssaa4,
        }
    }

    /// Crossover measured with repeated coupling instances. A conservative floor
    /// avoids using a large G-buffer for small models in thumbnails.
    pub fn for_scene(self, scene: &Scene, view: &View, size: [u32; 2], moving: bool) -> AntiAliasing {
        if self == Self::Quality && !moving && view.mode == Mode::Studio
            && view.ao && view.edges == 0.
        {
            let pixels = u64::from(size[0]) * u64::from(size[1]);
            let threshold = pixels.div_ceil(4).max(200_000);
            if scene.has_opaque_triangles(threshold) {
                return AntiAliasing::Selective4;
            }
        }
        self.sampling(moving)
    }

    pub fn tolerance(self) -> Option<f64> {
        match self {
            Self::Fixed(_) => None,
            Self::Performance => Some(0.85),
            Self::Balanced => Some(0.45),
            Self::Quality => Some(0.125),
            Self::Ultra => Some(0.05),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
            Self::Ultra => "ultra",
            Self::Fixed(AntiAliasing::Off) => "off",
            Self::Fixed(AntiAliasing::Fxaa) => "fxaa",
            Self::Fixed(AntiAliasing::Ssaa4) => "ssaa4",
            Self::Fixed(AntiAliasing::Msaa4) => "msaa4",
            Self::Fixed(AntiAliasing::Deferred4) => "deferred4",
            Self::Fixed(AntiAliasing::Selective4) => "selective4",
        }
    }
}

impl std::str::FromStr for QualityPreset {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "performance" => Ok(Self::Performance),
            "balanced" => Ok(Self::Balanced),
            "quality" => Ok(Self::Quality),
            "ultra" => Ok(Self::Ultra),
            _ => anyhow::bail!("choose performance, balanced, quality or ultra"),
        }
    }
}
