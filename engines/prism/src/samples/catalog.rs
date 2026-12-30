//! Showcase metadata is shared by the desktop browser, CLI and static gallery.
use std::path::PathBuf;

pub struct Example {
    pub id: &'static str,
    pub group: &'static str,
    pub title: &'static str,
    pub note: &'static str,
    pub file: Option<&'static str>,
}

impl Example {
    pub fn source(&self) -> Option<PathBuf> {
        let stem = self.file?;
        let root = std::env::var_os("PRISM_MODELS").map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models")
        });
        Some(root.join(stem).join("result/structured.msh"))
    }

    pub fn available(&self) -> bool {
        self.source().is_none_or(|p| {
            p.is_file()
        })
    }
}

const fn sample(
    id: &'static str,
    group: &'static str,
    title: &'static str,
    note: &'static str,
) -> Example {
    Example {
        id,
        group,
        title,
        note,
        file: None,
    }
}

pub static CATALOG: &[Example] = &[
    sample(
        "coupling",
        "CAD",
        "Precision coupling",
        "Orbit a bolted flange with a stepped bore, socket heads and a brass seat.",
    ),
    sample(
        "bearing",
        "CAD",
        "Radial bearing",
        "Explore shared geometry across a ball train and two machined races.",
    ),
    sample(
        "section",
        "CAD",
        "Section plane",
        "Drag the section control to cut the flange. The cap preserves the bore and bolt holes.",
    ),
    sample(
        "ghost",
        "CAD",
        "Ghost housing",
        "Weighted transparency exposes the bearing under a translucent sleeve.",
    ),
    sample(
        "contours",
        "Lines",
        "Feature edges",
        "Trace the coupling's creases and moving silhouette. Compare hidden edges and visible contours.",
    ),
    sample(
        "grid",
        "Lines",
        "Subpixel grid",
        "A tilted Hex8 field with thin lines. Inspect line continuity without filtering scalar colors.",
    ),
    sample(
        "explode",
        "Motion",
        "Exploded assembly",
        "Scrub the timeline to lift the fasteners and separate the mating faces.",
    ),
    sample(
        "gears",
        "Motion",
        "Gear train",
        "A pair of stylized counter-rotating spur gears with shared tooth geometry.",
    ),
    sample(
        "sequence",
        "Motion",
        "Sweep sequence",
        "Compare four simulated sweep orders on a shared timeline. Timings are illustrative.",
    ),
    sample(
        "beam",
        "CAE",
        "Cantilever field",
        "Inspect an analytic displacement field on a bent Hex8 beam. Values are illustrative.",
    ),
    sample(
        "bands",
        "CAE",
        "Discrete contours",
        "Compare nine color bands on the same analytic field with smooth interpolation.",
    ),
    sample(
        "vortex",
        "CAE",
        "Vector glyphs",
        "Instanced arrows encode local direction and magnitude in an analytic vortex.",
    ),
    sample(
        "annulus",
        "CAE",
        "Twisted annulus",
        "A cutaway of a generated Hex8 sweep colored by minimum normalized corner Jacobian.",
    ),
    sample(
        "materials",
        "Shading",
        "Metal and roughness",
        "Roughness increases left to right. Metal fraction increases from front to back.",
    ),
    sample(
        "matcap",
        "Shading",
        "MatCap study",
        "A view-space studio response reveals edges without a shadow pass.",
    ),
    sample(
        "normals",
        "Shading",
        "Surface normals",
        "World-space normal components map to red, green and blue.",
    ),
    sample(
        "shadow",
        "Shading",
        "Contact and depth",
        "Compare a filtered directional shadow with short-range ambient occlusion.",
    ),
];

pub fn find(id: &str) -> Option<&'static Example> {
    CATALOG.iter().find(|case| {
        case.id == id
    })
}
