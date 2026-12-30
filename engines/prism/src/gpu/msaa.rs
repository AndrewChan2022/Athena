//! Multisampled color and visibility stay distinct from pixel-center metadata.
use super::schedule::{Stage, Target, Variant};
use crate::{AntiAliasing, graph::{Graph, Pass, Plan}};
use anyhow::Result;
use wgpu::TextureFormat as F;

impl Variant {
    pub(super) fn compile_msaa(self, mut graph: Graph<Stage, Target>) -> Result<Plan<Stage, Target>> {
        use Stage::*;
        let target = |format, samples| {
            Target {
                size: self.size,
                format,
                samples,
            }
        };
        // Deferred MSAA can read visibility directly. Keep exact center depth for strokes.
        let reuse = self.aa != AntiAliasing::Msaa4 && !self.lines;
        let meta = (self.ao && !reuse) || self.metadata || self.object_ids;
        if meta {
            let mut pass = Pass::new("Center visibility", Prepass)
                .write("normal", target(F::Rgba16Float, 1))
                .write("flags", target(F::Rgba8Unorm, 1))
                .write("depth", target(F::Depth32Float, 1));
            if self.object_ids {
                pass.op = PrepassIds;
                pass = pass.write("object", target(F::R32Uint, 1));
            }
            graph.add(pass);
        }
        if self.ao && reuse {
            graph.add(
                Pass::new("MSAA occlusion", MultiOcclusion)
                    .read("ms_normal")
                    .read("ms_depth")
                    .write("ao", target(F::R8Unorm, 1)),
            );
        } else if self.ao {
            graph.add(
                Pass::new("Ambient occlusion", Occlusion)
                    .read("normal")
                    .read("depth")
                    .write("ao", target(F::R8Unorm, 1)),
            );
        }
        let lit = |mut pass: Pass<Stage, Target>| {
            if self.ao {
                pass = pass.read("ao");
            }
            if self.shadows {
                pass = pass.read("sun");
            }
            pass
        };
        let mut resolve = if self.aa == AntiAliasing::Msaa4 {
            graph.add(
                lit(Pass::new("Forward PBR 4x", Forward))
                    .write("ms_color", target(F::Rgba16Float, 4))
                    .write("ms_depth", target(F::Depth32Float, 4)),
            );
            Pass::new("Forward resolve", ForwardResolve).read("ms_color")
        } else {
            graph.add(
                Pass::new("MSAA G-buffer", MultiOpaque)
                    .write("ms_paint", target(F::Rgba8Unorm, 4))
                    .write("ms_normal", target(F::Rgba16Float, 4))
                    .write("ms_flags", target(F::Rgba8Unorm, 4))
                    .write("ms_depth", target(F::Depth32Float, 4)),
            );
            let pass = if self.aa == AntiAliasing::Selective4 {
                Pass::new("Selective lighting", SelectiveResolve)
            } else {
                Pass::new("Per-sample lighting", FullResolve)
            };
            lit(pass.read("ms_paint").read("ms_normal").read("ms_flags"))
        };
        resolve = resolve.read("ms_depth");
        if meta {
            resolve = resolve.read("flags");
        }
        if self.ghosts {
            graph.add(
                Pass::new("MSAA transparency", MultiGhosts)
                    .read("ms_depth")
                    .write("ms_weight", target(F::Rgba16Float, 4))
                    .write("ms_reveal", target(F::R16Float, 4)),
            );
            resolve = resolve.read("ms_weight").read("ms_reveal");
        }
        let rgb = target(F::Rgba8Unorm, 1);
        if self.lines {
            graph.add(resolve.write("surface", rgb));
            graph.add(Pass::new("Line coverage", Strokes).read("depth").write("lines", rgb));
            graph.add(Pass::new("Line overlay", Ink).read("surface").read("lines").write("output", rgb));
        } else {
            graph.add(resolve.write("output", rgb));
        }
        if self.shadows {
            graph.compile(&["output", "sun"])
        } else {
            graph.compile(&["output"])
        }
    }
}
