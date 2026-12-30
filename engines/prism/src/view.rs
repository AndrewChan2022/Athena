//! Camera-relative coordinates with a Z-up engineering convention.
use crate::scene::{Bounds, NodeId};
use glam::{DMat4, DVec2, DVec3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineMode {
    Mesh,
    Features,
    Legacy,
}

impl std::str::FromStr for LineMode {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> anyhow::Result<Self> {
        match name {
            "mesh" => Ok(Self::Mesh),
            "features" => Ok(Self::Features),
            "legacy" => Ok(Self::Legacy),
            _ => anyhow::bail!("choose mesh, features or legacy"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineStyle {
    pub mode: LineMode,
    /// Fade interior mesh lines below this projected cell spacing in output pixels.
    /// Zero keeps constant opacity. Feature lines retain full coverage.
    pub fade_below_px: f32,
    pub crease_degrees: f32,
    pub hidden: bool,
    pub depth_bias: f32,
    pub color: [u8; 3],
    pub opacity: f32,
}

impl Default for LineStyle {
    fn default() -> Self {
        Self {
            mode: LineMode::Mesh,
            fade_below_px: 0.,
            crease_degrees: 32.,
            hidden: false,
            depth_bias: 0.000003,
            color: [10, 32, 52],
            opacity: 0.84,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AntiAliasing {
    Off,
    Fxaa,
    Ssaa4,
    /// Hardware 4x coverage with forward fragment shading.
    Msaa4,
    /// Multisampled G-buffer with four lighting evaluations per covered pixel.
    Deferred4,
    /// Multisampled G-buffer with lighting shared across coherent samples.
    Selective4,
}

impl AntiAliasing {
    pub fn multisampled(self) -> bool {
        matches!(self, Self::Msaa4 | Self::Deferred4 | Self::Selective4)
    }
}

impl std::str::FromStr for AntiAliasing {
    type Err = anyhow::Error;

    fn from_str(name: &str) -> anyhow::Result<Self> {
        match name {
            "off" => Ok(Self::Off),
            "fxaa" => Ok(Self::Fxaa),
            "ssaa4" => Ok(Self::Ssaa4),
            "msaa4" => Ok(Self::Msaa4),
            "deferred4" => Ok(Self::Deferred4),
            "selective4" => Ok(Self::Selective4),
            _ => anyhow::bail!("choose off, fxaa, ssaa4, msaa4, deferred4 or selective4"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: DVec3,
    pub radius: f64,
    pub azimuth: f64,
    pub elevation: f64,
    pub zoom: f64,
    pub perspective: bool,
}

impl Camera {
    pub fn fit(bounds: Bounds) -> Self {
        Self {
            target: bounds.center(),
            radius: bounds.radius().max(1e-8),
            azimuth: -1.03,
            elevation: 0.60,
            zoom: 1.08,
            perspective: false,
        }
    }

    pub fn axis(self) -> DVec3 {
        let (s, c) = self.azimuth.sin_cos();
        let (z, h) = self.elevation.sin_cos();
        DVec3::new(c * h, s * h, z)
    }

    pub fn orbit(&mut self, delta: DVec2) {
        self.azimuth -= delta.x * 0.008;
        let limit = std::f64::consts::FRAC_PI_2 - 1e-6;
        self.elevation = (self.elevation + delta.y * 0.008).clamp(-limit, limit);
    }

    pub fn pan(&mut self, delta: DVec2, size: DVec2) {
        let right = DVec3::Z.cross(self.axis()).normalize();
        let up = self.axis().cross(right);
        self.target +=
            (up * delta.y - right * delta.x) * 2. * self.radius / (size.min_element() * self.zoom);
    }

    /// Input positions are relative to target.
    pub fn matrix(self, aspect: f64) -> DMat4 {
        let r = self.radius;
        let half = r / self.zoom / aspect.min(1.);
        let distance = r * 3.6;
        let view = DMat4::look_at_rh(self.axis() * distance, DVec3::ZERO, DVec3::Z);
        let projection = if self.perspective {
            DMat4::perspective_rh(2. * (half / distance).atan(), aspect, 0.05 * r, 12. * r)
        } else {
            DMat4::orthographic_rh(-half * aspect, half * aspect, -half, half, 0.05 * r, 12. * r)
        };
        projection * view
    }

    pub fn project(self, point: DVec3, size: DVec2) -> DVec2 {
        let ndc = self.matrix(size.x / size.y).project_point3(point - self.target);
        (ndc.truncate() * DVec2::new(1., -1.) + DVec2::ONE) * 0.5 * size
    }

    pub fn ray(self, pixel: DVec2, size: DVec2) -> (DVec3, DVec3) {
        let ndc = (pixel / size * 2. - DVec2::ONE) * DVec2::new(1., -1.);
        let inverse = self.matrix(size.x / size.y).inverse();
        let start = inverse.project_point3(ndc.extend(0.));
        let end = inverse.project_point3(ndc.extend(1.));
        (start + self.target, (end - start).normalize())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Studio,
    MatCap,
    Scalar,
    Normals,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Field {
    pub range: [f32; 2],
    pub logarithmic: bool,
    pub bands: u32,
    pub threshold: f32,
    pub invalid: bool,
}

impl Default for Field {
    fn default() -> Self {
        Self {
            range: [0., 1.],
            logarithmic: false,
            bands: 0,
            threshold: f32::MAX,
            invalid: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub camera: Camera,
    pub mode: Mode,
    pub field: Field,
    /// Stroke radius in output pixels. Zero bypasses all line passes.
    pub edges: f32,
    pub lines: LineStyle,
    pub ao: bool,
    pub shadows: bool,
    pub aa: AntiAliasing,
    pub exposure: f32,
    pub selection: Option<NodeId>,
    pub key: [f32; 3],
    pub background: [u8; 3],
}

impl View {
    pub fn new(camera: Camera) -> Self {
        Self {
            camera,
            mode: Mode::Studio,
            field: Field::default(),
            edges: 0.,
            lines: LineStyle::default(),
            ao: true,
            shadows: false,
            aa: AntiAliasing::Msaa4,
            exposure: 1.,
            selection: None,
            key: [-0.45, -0.55, 0.80],
            background: [231, 237, 244],
        }
    }
}

/// Display sRGB samples shared by the UI legend and the GPU ramp.
pub const RAMP: [[u8; 3]; 6] =
    [[194, 44, 71], [246, 129, 48], [251, 212, 83], [57, 191, 167], [33, 136, 196], [48, 61, 142]];

pub fn palette(t: f32, bands: u32) -> [u8; 3] {
    let mut t = t.clamp(0., 1.);
    if bands > 1 {
        let n = bands as f32;
        t = (t * n).floor().min(n - 1.) / (n - 1.);
    }
    let p = t * 5.;
    let a = (p as usize).min(4);
    std::array::from_fn(|i| {
        (RAMP[a][i] as f32 * (1. - (p - a as f32)) + RAMP[a + 1][i] as f32 * (p - a as f32)).round()
            as u8
    })
}
