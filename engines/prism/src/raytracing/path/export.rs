//! Lossless, layered scene-linear EXR and display-referred PNG delivery.
use super::{Film, Pixel};
use anyhow::{Result, ensure};
use exr::{meta::attribute::Chromaticities, prelude::*};
use glam::Vec3;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ColorSpace {
    LinearSrgb,
    AcesCg,
}

/// Beauty is three half-float channels. Composite adds linear lighting
/// passes, normals, depth and labels. Full retains the original 43 AOVs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExrChannels {
    Beauty,
    Composite,
    Full,
}

impl ColorSpace {
    fn convert(self, v: Vec3) -> Vec3 {
        if self == Self::LinearSrgb {
            return v;
        }
        // Linear sRGB D65 to AP1 D60, including Bradford white adaptation.
        Vec3::new(
            v.dot(Vec3::new(0.613_097_4, 0.339_523_1, 0.047_379_5)),
            v.dot(Vec3::new(0.070_193_7, 0.916_353_9, 0.013_452_4)),
            v.dot(Vec3::new(0.020_615_6, 0.109_569_8, 0.869_814_6)),
        )
    }

    fn primaries(self) -> Chromaticities {
        match self {
            Self::LinearSrgb => Chromaticities {
                red: Vec2(0.64, 0.33),
                green: Vec2(0.30, 0.60),
                blue: Vec2(0.15, 0.06),
                white: Vec2(0.3127, 0.329),
            },
            Self::AcesCg => Chromaticities {
                red: Vec2(0.713, 0.293),
                green: Vec2(0.165, 0.830),
                blue: Vec2(0.128, 0.044),
                white: Vec2(0.32168, 0.33767),
            },
        }
    }
}

fn display(x: f32) -> u8 {
    let x = x.max(0.);
    let y = ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0., 1.);
    let srgb = if y <= 0.0031308 {
        12.92 * y
    } else {
        1.055 * y.powf(1. / 2.4) - 0.055
    };
    (srgb * 255.).round() as u8
}

impl Film {
    fn validate_rgb(&self, rgb: &[Vec3]) -> Result<()> {
        ensure!(rgb.len() == self.pixels.len(), "invalid output pixel count");
        for color in rgb {
            ensure!(color.is_finite(), "non-finite pixel");
        }
        Ok(())
    }

    /// Exposure is a linear multiplier, identical to View::exposure.
    pub fn write_png(&self, path: &Path, rgb: &[Vec3], exposure: f32) -> Result<()> {
        write_display(path, rgb, self.size(), exposure)
    }
}

pub fn write_display(path: &Path, rgb: &[Vec3], [w, h]: [u32; 2], exposure: f32) -> Result<()> {
    ensure!(rgb.len() == w as usize * h as usize, "invalid image dimensions");
    for pixel in rgb {
        ensure!(pixel.is_finite(), "non-finite pixel");
    }
    ensure!(exposure.is_finite() && exposure >= 0., "invalid exposure");
    let mut bytes = Vec::with_capacity(rgb.len() * 3);
    for &value in rgb {
        bytes.extend((value * exposure).to_array().map(display));
    }
    ::image::save_buffer_with_format(
        path,
        &bytes,
        w,
        h,
        ::image::ColorType::Rgb8,
        ::image::ImageFormat::Png,
    )?;
    Ok(())
}

/// Load the unprefixed beauty channels. AOVs can independently use integer labels.
pub fn read_linear_beauty(path: &Path) -> Result<([u32; 2], Vec<Vec3>)> {
    let image = read_first_rgba_layer_from_file(
        path,
        |size, _| {
            (size.width(), vec![Vec3::ZERO; size.area()])
        },
        |(width, pixels), pos, (r, g, b, _): (f32, f32, f32, f32)| {
            pixels[pos.y() * *width + pos.x()] = Vec3::new(r, g, b);
        },
    )?;
    ensure!(
        image.attributes.chromaticities == Some(ColorSpace::LinearSrgb.primaries()),
        "expected scene-linear sRGB primaries"
    );
    let layer = image.layer_data;
    let pixels = layer.channel_data.pixels.1;
    for pixel in &pixels {
        ensure!(pixel.is_finite(), "non-finite EXR sample");
    }
    Ok(([layer.size.width() as u32, layer.size.height() as u32], pixels))
}

impl Film {
    /// RGB contains the selected output. Raw and its component passes are
    /// preserved independently. Geometric data is never colour transformed.
    pub fn write_exr(&self, path: &Path, rgb: &[Vec3], space: ColorSpace) -> Result<()> {
        self.write_exr_channels(path, rgb, space, ExrChannels::Full)
    }

    pub fn write_exr_channels(
        &self,
        path: &Path,
        rgb: &[Vec3],
        space: ColorSpace,
        preset: ExrChannels,
    ) -> Result<()> {
        self.validate_rgb(rgb)?;
        let mut channels = Vec::new();
        for name in [
            "",
            "Raw.",
            "Emission.",
            "Direct.",
            "Indirect.",
            "Diffuse.",
            "Specular.",
            "Transmission.",
            "Volume.",
            "Albedo.",
            "Normal.",
        ] {
            if preset == ExrChannels::Beauty && !name.is_empty() {
                continue;
            }
            if preset == ExrChannels::Composite
                && matches!(name, "Raw." | "Diffuse." | "Specular." | "Transmission." | "Albedo.")
            {
                continue;
            }
            let mut data = [
                Vec::with_capacity(rgb.len()),
                Vec::with_capacity(rgb.len()),
                Vec::with_capacity(rgb.len()),
            ];
            for (&output, p) in rgb.iter().zip(&self.pixels) {
                let color = match name {
                    "" => output,
                    "Raw." => p.beauty,
                    "Emission." => p.emission,
                    "Direct." => p.direct,
                    "Indirect." => p.indirect,
                    "Diffuse." => p.diffuse,
                    "Specular." => p.specular,
                    "Transmission." => p.transmission,
                    "Volume." => p.volume,
                    "Albedo." => p.albedo,
                    _ => p.normal,
                };
                let mut value = color;
                if name != "Normal." {
                    value = space.convert(color);
                }
                for i in 0..3 {
                    data[i].push(value[i]);
                }
            }
            let mut suffix = ["R", "G", "B"];
            if name == "Normal." {
                suffix = ["X", "Y", "Z"];
            }
            for (axis, samples) in suffix.into_iter().zip(data) {
                let key = format!("{name}{axis}");
                let values = if preset == ExrChannels::Beauty {
                    let mut half = Vec::with_capacity(samples.len());
                    for sample in samples {
                        let value = f16::from_f32(sample);
                        ensure!(
                            value.is_finite(),
                            "beauty exceeds half-float range, use composite or full"
                        );
                        half.push(value);
                    }
                    FlatSamples::F16(half)
                } else {
                    FlatSamples::F32(samples)
                };
                channels.push(AnyChannel::new(key.as_str(), values));
            }
        }
        for key in ["Z", "Roughness", "Variance", "Motion.X", "Motion.Y"] {
            if preset != ExrChannels::Full && !(preset == ExrChannels::Composite && key == "Z") {
                continue;
            }
            let values = self
                .pixels
                .iter()
                .map(|p| match key {
                    "Z" => p.depth,
                    "Roughness" => p.roughness,
                    "Variance" => p.variance,
                    "Motion.X" => p.motion.x,
                    _ => p.motion.y,
                })
                .collect();
            channels.push(AnyChannel::new(key, FlatSamples::F32(values)));
        }
        for key in ["Object", "Material", "Samples", "History", "Motion.Valid"] {
            if preset == ExrChannels::Beauty
                || (preset == ExrChannels::Composite && !matches!(key, "Object" | "Material"))
            {
                continue;
            }
            let values = self
                .pixels
                .iter()
                .map(|p: &Pixel| match key {
                    "Object" => p.object,
                    "Material" => p.material,
                    "Samples" => p.samples,
                    "Motion.Valid" => u32::from(p.motion_valid),
                    _ => u32::from(p.accepted),
                })
                .collect();
            channels.push(AnyChannel::new(key, FlatSamples::U32(values)));
        }
        let [w, h] = self.size();
        let attrs = LayerAttributes {
            comments: Some(Text::from(
                "Prism scene-linear RGB. Motion is previous minus current pixels.",
            )),
            ..Default::default()
        };
        let layer = Layer::new(
            (w as usize, h as usize),
            attrs,
            Encoding::SMALL_LOSSLESS,
            AnyChannels::sort(channels.into_iter().collect()),
        );
        let mut image = Image::from_layer(layer);
        image.attributes.chromaticities = Some(space.primaries());
        image.write().to_file(path)?;
        Ok(())
    }
}
