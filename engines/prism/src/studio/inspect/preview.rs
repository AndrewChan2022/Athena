//! Display transforms for inspection only. Keep the native bytes alongside these views.
use anyhow::{Result, bail};
use half::f16;
use athena_prism::{Mode, capture::Inspection};
use image::{Rgb, RgbImage};
use wgpu::TextureFormat;

const BACK: [u8; 3] = [19, 33, 51];

fn byte(x: f32) -> u8 {
    (255. * x.clamp(0., 1.)).round() as u8
}

fn half(p: &[u8], i: usize) -> f32 {
    f16::from_le_bytes([p[2 * i], p[2 * i + 1]]).to_f32()
}

fn depth_values(data: &[u8]) -> impl Iterator<Item = f32> + '_ {
    data.as_chunks::<4>().0.iter().map(|v| {
        f32::from_le_bytes(*v)
    })
}

fn depth_range(data: &[u8]) -> (f32, f32) {
    let mut near = 1.0_f32;
    let mut far = 0.0_f32;
    for z in depth_values(data) {
        if z < 1. {
            near = near.min(z);
            far = far.max(z);
        }
    }
    (near, (far - near).max(1e-7))
}

fn label(id: u32) -> [u8; 3] {
    if id == 0 {
        return BACK;
    }
    let h = id.wrapping_mul(2654435769);
    std::array::from_fn(|i| {
        63 + ((h >> (i * 8)) % 190) as u8
    })
}

fn hdr_channel(x: f32) -> u8 {
    // Simple inspection transform independent of Prism's presentation curve.
    let v = x.max(0.);
    byte((v / (1. + v)).powf(1. / 2.2))
}

pub fn image(data: &Inspection, key: &str, mode: Mode) -> Result<RgbImage> {
    let descriptor = data.plan.slots[data.plan.resources[key].slot];
    let [w, h] = descriptor.capture_size();
    let bytes = &data.buffers[key];
    let mut img = RgbImage::new(w, h);
    use TextureFormat::*;
    match descriptor.format {
        Depth32Float => {
            let (near, span) = depth_range(bytes);
            for (out, z) in img.pixels_mut().zip(depth_values(bytes)) {
                out.0 = if z >= 1. {
                    BACK
                } else {
                    [byte(1. - 0.81 * (z - near) / span); 3]
                };
            }
        }
        Rgba8Unorm => {
            for (out, p) in img.pixels_mut().zip(bytes.as_chunks::<4>().0) {
                out.0 = [p[0], p[1], p[2]];
            }
        }
        R32Uint => {
            for (out, p) in img.pixels_mut().zip(bytes.as_chunks::<4>().0) {
                out.0 = label(u32::from_le_bytes(*p));
            }
        }
        R8Unorm => {
            for (out, p) in img.pixels_mut().zip(bytes) {
                // Make subtle occlusion variations visible.
                out.0 = [255u8.saturating_sub((255 - p).saturating_mul(4)); 3];
            }
        }
        R16Float => {
            for (out, p) in img.pixels_mut().zip(bytes.as_chunks::<2>().0) {
                out.0 = [byte(half(p, 0)); 3];
            }
        }
        Rgba16Float => {
            for (out, p) in img.pixels_mut().zip(bytes.as_chunks::<8>().0) {
                let c = [half(p, 0), half(p, 1), half(p, 2)];
                out.0 = match key {
                    "normal" | "ms_normal" if half(p, 3) == 0. => BACK,
                    "normal" | "ms_normal" => c.map(|v| {
                        byte(0.5 + v * 0.5)
                    }),
                    "weighted" | "ms_weight" if half(p, 3) <= 0. => BACK,
                    "weighted" | "ms_weight" => c.map(|v| {
                        byte((v / half(p, 3)).max(0.).powf(1. / 2.2))
                    }),
                    _ if mode == Mode::Studio => c.map(hdr_channel),
                    _ => c.map(byte),
                };
            }
        }
        other => bail!("unhandled inspection format {other:?}"),
    }
    Ok(img)
}

pub fn difference(before: &RgbImage, after: &RgbImage) -> RgbImage {
    let mut out = RgbImage::new(before.width(), before.height());
    for ((a, b), dst) in before.pixels().zip(after.pixels()).zip(out.pixels_mut()) {
        let mut maximum = 0;
        for i in 0..3 {
            maximum = maximum.max(a[i].abs_diff(b[i]));
        }
        let delta = maximum.saturating_mul(8);
        *dst = Rgb([delta; 3]);
    }
    out
}
