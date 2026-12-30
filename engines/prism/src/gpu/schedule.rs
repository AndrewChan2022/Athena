//! Each input port maps to one texture binding. Render targets follow declaration order.
use crate::{
    AntiAliasing, Mode, View,
    graph::{Graph, Pass, Plan},
};
use anyhow::Result;
use wgpu::TextureFormat as F;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub size: [u32; 2],
    pub format: F,
    pub samples: u32,
}

impl Target {
    /// Native readback lays the four samples out as a 2 by 2 tile per pixel.
    pub fn capture_size(self) -> [u32; 2] {
        if self.samples == 4 {
            self.size.map(|dimension| {
                dimension * 2
            })
        } else {
            self.size
        }
    }

    pub fn bytes(self) -> u64 {
        let bytes = self.format.block_copy_size(None).unwrap_or(4);
        u64::from(self.size[0]) * u64::from(self.size[1]) * u64::from(self.samples) * u64::from(bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    Shadow,
    Opaque,
    OpaqueIds,
    Scalar,
    ScalarIds,
    Occlusion,
    Lighting,
    Ghosts,
    Composite,
    Finish,
    Fxaa,
    Resolve,
    Strokes,
    Ink,
    Prepass,
    PrepassIds,
    Forward,
    MultiOpaque,
    MultiOcclusion,
    MultiGhosts,
    ForwardResolve,
    FullResolve,
    SelectiveResolve,
}

impl Stage {
    pub(crate) fn samples(self) -> u32 {
        match self {
            Self::Forward | Self::MultiOpaque | Self::MultiGhosts => 4,
            _ => 1,
        }
    }

    pub(crate) fn reads_samples(self) -> bool {
        matches!(self, Self::MultiOcclusion | Self::ForwardResolve | Self::FullResolve | Self::SelectiveResolve)
    }

    pub(crate) fn ghosts(self) -> bool {
        matches!(self, Self::Ghosts | Self::MultiGhosts)
    }

    pub(crate) fn geometry(self) -> bool {
        matches!(
            self,
            Self::Shadow
                | Self::Opaque
                | Self::OpaqueIds
                | Self::Scalar
                | Self::ScalarIds
                | Self::Ghosts
                | Self::MultiGhosts
                | Self::MultiOpaque
                | Self::Forward
                | Self::Prepass
                | Self::PrepassIds
        )
    }

    pub(crate) fn colors(self) -> &'static [F] {
        use F::*;
        match self {
            Self::Shadow => &[],
            Self::Opaque | Self::MultiOpaque => &[Rgba8Unorm, Rgba16Float, Rgba8Unorm],
            Self::Prepass => &[Rgba16Float, Rgba8Unorm],
            Self::PrepassIds => &[Rgba16Float, Rgba8Unorm, R32Uint],
            Self::Forward => &[Rgba16Float],
            Self::ForwardResolve | Self::FullResolve | Self::SelectiveResolve => &[Rgba8Unorm],
            Self::OpaqueIds => &[Rgba8Unorm, Rgba16Float, Rgba8Unorm, R32Uint],
            Self::ScalarIds => &[Rgba16Float, Rgba8Unorm, R32Uint],
            Self::Scalar => &[Rgba16Float, Rgba8Unorm],
            Self::Occlusion | Self::MultiOcclusion => &[R8Unorm],
            Self::Ghosts | Self::MultiGhosts => &[Rgba16Float, R16Float],
            Self::Lighting | Self::Composite => &[Rgba16Float],
            Self::Finish | Self::Fxaa | Self::Resolve | Self::Strokes | Self::Ink => &[Rgba8Unorm],
        }
    }

    pub(crate) fn entry(self) -> &'static str {
        match self {
            Self::Shadow => "shadow",
            Self::Opaque | Self::MultiOpaque => "opaque",
            Self::Prepass => "prepass",
            Self::PrepassIds => "prepass_ids",
            Self::Forward => "forward",
            Self::ForwardResolve => "forward_resolve",
            Self::FullResolve => "full_resolve",
            Self::SelectiveResolve => "selective_resolve",
            Self::OpaqueIds => "opaque_ids",
            Self::ScalarIds => "scalar_ids",
            Self::Scalar => "scalar",
            Self::Occlusion => "occlusion",
            Self::MultiOcclusion => "ms_occlusion",
            Self::Lighting => "lighting",
            Self::Ghosts | Self::MultiGhosts => "ghost",
            Self::Composite => "composite",
            Self::Finish => "finish",
            Self::Fxaa => "fxaa",
            Self::Resolve => "downsample",
            Self::Strokes => "stroke",
            Self::Ink => "ink",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub size: [u32; 2],
    pub scalar: bool,
    pub ao: bool,
    pub shadows: bool,
    pub ghosts: bool,
    pub aa: AntiAliasing,
    pub object_ids: bool,
    pub metadata: bool,
    pub lines: bool,
}

impl Variant {
    pub fn new(size: [u32; 2], v: &View, ghosts: bool) -> Self {
        let scalar = v.mode == Mode::Scalar;
        Self {
            size,
            scalar,
            ao: v.ao && v.mode == Mode::Studio,
            shadows: v.shadows && v.mode == Mode::Studio,
            ghosts,
            aa: if scalar {
                AntiAliasing::Off
            } else {
                v.aa
            },
            object_ids: false,
            metadata: !scalar && v.aa.multisampled() && (v.selection.is_some() || v.edges > 0.
                || (v.aa == AntiAliasing::Msaa4 && v.ao && v.mode == Mode::Studio)),
            lines: v.edges > 0. && v.lines.mode != crate::LineMode::Legacy,
        }
    }

    pub fn scale(self) -> u32 {
        match self.aa {
            AntiAliasing::Ssaa4 => 2,
            _ => 1,
        }
    }

    pub fn raster_size(self) -> [u32; 2] {
        self.size.map(|dimension| {
            dimension.saturating_mul(self.scale())
        })
    }

    pub fn compile(self) -> Result<Plan<Stage, Target>> {
        use Stage::*;
        let mut g = Graph::default();
        let target = |format| Target {
            size: self.raster_size(),
            format,
            samples: 1,
        };
        let hdr = target(F::Rgba16Float);
        let rgb = target(F::Rgba8Unorm);
        let depth = target(F::Depth32Float);
        let object = target(F::R32Uint);
        if self.scalar {
            let mut fields = Pass::new("Field colors", Scalar)
                .write("base", hdr)
                .write("flags", rgb)
                .write("depth", depth);
            if self.object_ids {
                fields.op = ScalarIds;
                fields = fields.write("object", object);
            }
            g.add(fields);
        } else {
            if self.shadows {
                let shadow_size = if self.aa == AntiAliasing::Ssaa4 && self.size[0] >= 1920 {
                    3072
                } else {
                    1536
                };
                g.add(Pass::new("Key shadow", Shadow).write(
                    "sun",
                    Target {
                        size: [shadow_size; 2],
                        ..depth
                    },
                ));
            }
            if self.aa.multisampled() {
                return self.compile_msaa(g);
            }
            let mut opaque = Pass::new("G-buffer", Opaque)
                .write("paint", rgb)
                .write("normal", hdr)
                .write("flags", rgb)
                .write("depth", depth);
            if self.object_ids {
                opaque.op = OpaqueIds;
                opaque = opaque.write("object", object);
            }
            g.add(opaque);
            let mut shading = Pass::new("Deferred studio", Lighting)
                .read("paint")
                .read("normal")
                .read("flags")
                .read("depth");
            if self.ao {
                g.add(
                    Pass::new("Ambient occlusion", Occlusion)
                        .read("normal")
                        .read("depth")
                        .write("ao", target(F::R8Unorm)),
                );
                shading = shading.read("ao");
            }
            if self.shadows {
                shading = shading.read("sun");
            }
            g.add(shading.write("base", hdr));
        }
        let mut color = "base";
        if self.ghosts {
            g.add(
                Pass::new("Weighted transparency", Ghosts)
                    .read("depth")
                    .write("weighted", hdr)
                    .write("reveal", target(F::R16Float)),
            );
            g.add(
                Pass::new("Composite", Composite)
                    .read("base")
                    .read("weighted")
                    .read("reveal")
                    .write("blend", hdr),
            );
            color = "blend";
        }
        let resolved = if self.aa == AntiAliasing::Ssaa4 {
            "supersampled"
        } else {
            "output"
        };
        let surface = if self.lines {
            "surface"
        } else {
            resolved
        };
        let output = if self.aa == AntiAliasing::Fxaa {
            "display"
        } else {
            surface
        };
        g.add(
            Pass::new("Edges and display", Finish)
                .read(color)
                .read("flags")
                .read("depth")
                .write(output, rgb),
        );
        if self.aa == AntiAliasing::Fxaa {
            g.add(Pass::new("FXAA", Fxaa).read("display").write(surface, rgb));
        }
        if self.lines {
            g.add(Pass::new("Line coverage", Strokes).read("depth").write("lines", rgb));
            g.add(Pass::new("Line overlay", Ink).read(surface).read("lines").write(resolved, rgb));
        }
        if self.aa == AntiAliasing::Ssaa4 {
            g.add(Pass::new("4x SSAA resolve", Resolve).read(resolved).write(
                "output",
                Target {
                    size: self.size,
                    ..rgb
                },
            ));
        }
        // The cached shadow must survive aliasing and subsequent frames.
        if self.shadows && !self.scalar {
            g.compile(&["output", "sun"])
        } else {
            g.compile(&["output"])
        }
    }
}
