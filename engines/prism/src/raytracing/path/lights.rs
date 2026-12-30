//! Linear lat-long radiance. Each texel is constant over its exact solid angle.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DVec3, Vec3};
use std::{
    f64::consts::{PI, TAU},
    path::Path,
};

#[derive(Clone)]
pub struct Environment {
    // Frame.di.w bits shared with the path shaders.
    pub(super) sampling_flags: u32,
    pub(super) portal: Option<Rectangle>,
    pub(super) size: [u32; 2],
    pub(super) texels: std::sync::Arc<[[f32; 4]]>,
}

impl Environment {
    /// Radiance RGBE panorama. The top row is +Z and longitude zero is +X.
    pub fn load_hdr(file: &Path) -> Result<Self> {
        Self::load_hdr_oriented(file, 0., 0.)
    }

    /// Rotate around +Z to the nearest texel and adjust radiance in stops.
    pub fn load_hdr_oriented(file: &Path, yaw_degrees: f32, stops: f32) -> Result<Self> {
        let gain = stops.exp2();
        ensure!(
            yaw_degrees.is_finite() && gain.is_finite() && gain > 0.,
            "invalid HDR orientation or gain"
        );
        let image = image::ImageReader::open(file)?.with_guessed_format()?.decode()?.into_rgb32f();
        let size = [image.width(), image.height()];
        ensure!(size[0] > 0 && size[1] > 0, "empty HDR image");
        let width = size[0] as usize;
        let offset = (yaw_degrees.rem_euclid(360.) / 360. * width as f32).round() as usize;
        let mut pixels = Vec::with_capacity(width * size[1] as usize);
        for row in image.rows() {
            let first = pixels.len();
            for pixel in row {
                pixels.push((Vec3::from(pixel.0) * gain).to_array());
            }
            pixels[first..].rotate_right(offset % width);
        }
        Self::new(size, pixels)
    }

    /// Modify incident radiance in world space and rebuild the sampling CDF.
    pub fn map_directions(&self, map: impl Fn(Vec3, Vec3) -> Vec3) -> Result<Self> {
        self.map_directions_at(self.size, map)
    }

    /// Evaluate procedural illumination on its own angular grid. Resample
    /// the input HDR in linear light with a wrapped longitude and clamped poles.
    pub fn map_directions_at(
        &self,
        size: [u32; 2],
        map: impl Fn(Vec3, Vec3) -> Vec3,
    ) -> Result<Self> {
        let [sw, sh] = self.size;
        let [w, h] = size;
        ensure!(sw > 0 && sh > 0, "missing environment");
        ensure!(w > 0 && h > 0 && w.checked_mul(h).is_some(), "invalid environment size");
        let mut pixels = Vec::with_capacity((w * h) as usize);
        let texel = |x: u32, y: u32| {
            let [red, green, blue, _] = self.texels[(y * sw + x) as usize];
            Vec3::new(red, green, blue)
        };
        for y in 0..h {
            let theta = std::f32::consts::PI * (y as f32 + 0.5) / h as f32;
            let (r, z) = theta.sin_cos();
            let v = ((y as f32 + 0.5) * sh as f32 / h as f32 - 0.5).clamp(0., (sh - 1) as f32);
            let row = v as u32;
            let next = (row + 1).min(sh - 1);
            for x in 0..w {
                let phi = std::f32::consts::TAU * (x as f32 + 0.5) / w as f32;
                let (s, c) = phi.sin_cos();
                let direction = Vec3::new(r * c, r * s, z);
                let rgb = if size == self.size {
                    texel(x, y)
                } else {
                    let u = (x as f32 + 0.5) * sw as f32 / w as f32 - 0.5;
                    let left = (u.floor() as i64).rem_euclid(i64::from(sw)) as u32;
                    let right = (left + 1) % sw;
                    let a = texel(left, row).lerp(texel(right, row), u - u.floor());
                    let b = texel(left, next).lerp(texel(right, next), u - u.floor());
                    a.lerp(b, v.fract())
                };
                pixels.push(map(direction, rgb).to_array());
            }
        }
        Self::new(size, pixels)
    }

    /// Filter radiance across the longitude seam. Keep the existing cell PDF.
    pub fn bilinear(mut self) -> Self {
        self.sampling_flags |= 1;
        self
    }

    /// Average spectral film reflectance over unresolved thickness variation.
    /// This is independent of the environment sampler and echo filtering.
    pub fn film_variance(mut self) -> Self {
        self.sampling_flags |= 4;
        self
    }

    /// Integrate straight panel connections through spectral soap sheets.
    /// This uses an extra visibility walk only for ordinary surface MIS.
    pub fn film_shadows(mut self) -> Self {
        self.sampling_flags |= 8;
        self
    }

    /// Use a shifted four-dimensional tent footprint for the image and
    /// aperture while keeping Halton dimensions for film and lighting.
    /// Fixed guide captures trace four paths per sample at grazing sheets.
    pub fn film_footprint(mut self) -> Self {
        self.sampling_flags |= 32;
        self
    }

    /// A rectangular sampling guide for parallel area lights behind an
    /// opening. Full edge vectors, like Rectangle. It emits no light.
    pub fn panel_portal(mut self, center: DVec3, u: Vec3, v: Vec3) -> Self {
        self.portal = Some(Rectangle {
            center,
            u,
            v,
            radiance: Vec3::ZERO,
        });
        self.sampling_flags |= 16;
        self
    }

    /// Append a broad, normalized spherical filter for higher-order film
    /// images only. The original importance table and primary lookup remain
    /// byte-identical. This is an opt-in photographic approximation.
    pub fn diffuse_film_echoes(mut self) -> Self {
        let [w, h] = self.size;
        let start = (w * h) as usize;
        if start == 0 || self.texels.len() != start {
            return self;
        }
        let mut texels = self.texels.to_vec();
        // Bin the complete panorama by solid angle before convolution.
        let mut bins = vec![(Vec3::ZERO, 0.0_f32); 64 * 32];
        for y in 0..h {
            let area = (std::f32::consts::PI * (y as f32 + 0.5) / h as f32).sin();
            for x in 0..w {
                let i = (y * w + x) as usize;
                let [r, g, b, _] = texels[i];
                let j = (((2 * y + 1) * 16 / h) * 64 + (2 * x + 1) * 32 / w) as usize;
                bins[j].0 += Vec3::new(r, g, b) * area;
                bins[j].1 += area;
            }
        }
        let directions: Vec<_> = (0..64 * 32).map(|i| {
            let angle = (i % 64) as f32 + 0.5;
            let theta = ((i / 64) as f32 + 0.5) * std::f32::consts::PI / 32.;
            let (s, c) = (angle * std::f32::consts::TAU / 64.).sin_cos();
            Vec3::new(c * theta.sin(), s * theta.sin(), theta.cos())
        }).collect();
        for &dir in &directions {
            let mut sum = Vec3::ZERO;
            let mut total = 0.;
            for (&n, &(rgb, area)) in directions.iter().zip(&bins) {
                let weight = (8. * (dir.dot(n) - 1.)).exp();
                sum += rgb * weight;
                total += weight * area;
            }
            texels.push((sum / total).extend(0.).to_array());
        }
        self.texels = texels.into();
        self.sampling_flags |= 1 | 2;
        self
    }

    pub fn new(size: [u32; 2], pixels: Vec<[f32; 3]>) -> Result<Self> {
        let [w, h] = size;
        ensure!(
            w > 0 && h > 0 && u64::from(w) * u64::from(h) == pixels.len() as u64,
            "invalid environment dimensions"
        );
        let mut total = 0.0;
        let mut row_area = Vec::with_capacity(h as usize);
        for (y, row) in pixels.chunks_exact(w as usize).enumerate() {
            let a = PI * y as f64 / f64::from(h);
            let b = PI * (y + 1) as f64 / f64::from(h);
            let area = TAU / f64::from(w) * (a.cos() - b.cos());
            row_area.push(area);
            for &rgb in row {
                let value = Vec3::from(rgb);
                ensure!(value.is_finite() && value.min_element() >= 0.0, "invalid environment radiance");
                total += luminance(rgb) * area;
            }
        }
        if total == 0.0 {
            return Ok(Self::default());
        }
        let mut texels = Vec::with_capacity(pixels.len());
        let mut integral = 0.0;
        for (i, rgb) in pixels.into_iter().enumerate() {
            integral += luminance(rgb) * row_area[i / w as usize];
            texels.push([rgb[0], rgb[1], rgb[2], (integral / total) as f32]);
        }
        Ok(Self {
            size,
            sampling_flags: 0,
            portal: None,
            texels: texels.into(),
        })
    }
}

fn luminance([r, g, b]: [f32; 3]) -> f64 {
    0.2126 * f64::from(r) + 0.7152 * f64::from(g) + 0.0722 * f64::from(b)
}

impl Default for Environment {
    fn default() -> Self {
        Self {
            size: [0, 0],
            sampling_flags: 0,
            portal: None,
            texels: [[0.0; 4]].into(),
        }
    }
}

/// Full edge vectors span the emitter. Their cross product points toward its lit side.
#[derive(Clone, Copy, Debug)]
pub struct Rectangle {
    pub center: DVec3,
    pub u: Vec3,
    pub v: Vec3,
    pub radiance: Vec3,
}

#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub(super) struct Panel {
    center: [f32; 3],
    area: f32,
    u: [f32; 4],
    v: [f32; 4],
    emission: [f32; 4],
}

// Store the conditional CDF and its actual rounded mass in unused lanes.
// Mesh tree and portal records are appended only after this step.
pub(super) fn panel_distribution(panels: &mut [Panel]) {
    let power = |panel: &Panel| {
        let [r, g, b, _] = panel.emission.map(f64::from);
        f64::from(panel.area) * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    };
    let total: f64 = panels.iter().map(power).sum();
    let n = panels.len();
    let mut sum = 0.;
    let mut previous = 0.;
    for (index, panel) in panels.iter_mut().enumerate() {
        let uniform = 1. / n as f64;
        let mass = if total > 0. {
            0.9 * power(panel) / total + 0.1 * uniform
        } else {
            uniform
        };
        sum += mass;
        let cdf = if index + 1 == n {
            1.
        } else {
            sum as f32
        };
        panel.u[3] = cdf;
        panel.emission[3] = cdf - previous;
        previous = cdf;
    }
}

impl Rectangle {
    pub(super) fn pack(self, origin: DVec3) -> Result<Panel> {
        let center = (self.center - origin).as_vec3();
        let area = self.u.cross(self.v).length();
        ensure!(
            center.is_finite()
                && area.is_finite()
                && area > 0.0
                && self.u.dot(self.v).abs() < 1e-5 * area,
            "expected a finite orthogonal area light"
        );
        ensure!(
            self.radiance.is_finite() && self.radiance.min_element() >= 0.0,
            "invalid area light radiance"
        );
        Ok(Panel {
            center: center.to_array(),
            area,
            u: self.u.extend(0.).to_array(),
            v: self.v.extend(0.).to_array(),
            emission: self.radiance.extend(0.).to_array(),
        })
    }
}

#[test]
fn hdr_orientation_rotates_radiance_before_building_distribution() -> Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/path-tests");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("oriented.hdr");
    let mut pixels = [image::Rgb([0.; 3]); 16];
    pixels[0] = image::Rgb([1., 2., 4.]);
    pixels[8] = image::Rgb([1., 2., 4.]);
    image::codecs::hdr::HdrEncoder::new(std::fs::File::create(&path)?).encode(&pixels, 8, 2)?;
    let env = Environment::load_hdr_oriented(&path, -90., 1.)?;
    assert_eq!(env.texels[0], [0.; 4]);
    assert_eq!(env.texels[6], [2., 4., 8., 0.5]);
    assert_eq!(env.texels[14], [2., 4., 8., 1.]);
    assert!(Environment::load_hdr_oriented(&path, f32::NAN, 0.).is_err());
    Ok(())
}


#[test]
fn studio_resampling_wraps_longitude_and_clamps_poles() -> Result<()> {
    let sky = Environment::new([2, 2], vec![[0.; 3], [4.; 3], [8.; 3], [12.; 3]])?;
    let unchanged = sky.map_directions(|_, rgb| {
        rgb
    })?;
    assert_eq!(sky.texels.as_ref(), unchanged.texels.as_ref());
    let mapped = sky.map_directions_at([4, 4], |dir, rgb| {
        assert!((dir.length() - 1.).abs() < 1e-6);
        rgb
    })?;
    assert_eq!(mapped.size, [4, 4]);
    for (i, expected) in [(0, 1.), (3, 3.), (4, 3.), (8, 7.), (15, 11.)] {
        assert_eq!(mapped.texels[i][0], expected);
    }
    assert_eq!(mapped.texels[15][3], 1.);
    assert!(sky.map_directions_at([0, 4], |_, rgb| {
        rgb
    }).is_err());
    Ok(())
}

#[test]
fn secondary_film_level_preserves_constant_radiance_and_primary_pdf() -> anyhow::Result<()> {
    let original = Environment::new([16, 8], vec![[0.23, 0.74, 1.18]; 128])?;
    let filtered = original.clone().diffuse_film_echoes().diffuse_film_echoes();
    assert_eq!(original.sampling_flags, 0);
    assert_eq!(original.clone().film_variance().sampling_flags, 4);
    assert_eq!(filtered.sampling_flags, 3);
    assert_eq!(filtered.clone().film_variance().sampling_flags, 7);
    assert_eq!(filtered.texels.len(), 128 + 2048);
    assert_eq!(&filtered.texels[..128], original.texels.as_ref());
    for color in &filtered.texels[128..] {
        for i in 0..3 {
            assert!((color[i] - original.texels[0][i]).abs() < 1e-5);
        }
    }
    Ok(())
}
