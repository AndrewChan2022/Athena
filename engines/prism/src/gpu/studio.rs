//! Bake a neutral photographic studio once. Values are stored as linear RGB / 4.
use glam::{Vec2, Vec3};
use std::f32::consts::TAU;
use std::sync::OnceLock;
use wgpu::*;

fn radiance(d: Vec3) -> Vec3 {
    let t = d.z * 0.5 + 0.5;
    let mut color = Vec3::new(0.23, 0.26, 0.32).lerp(Vec3::new(0.68, 0.77, 0.88), t);
    if d.z.abs() < 0.14 {
        color *= 0.45;
    }
    if d.z > 0.6 && (d.x + 0.28).abs() < 0.21 && d.y.abs() < 0.78 {
        color += Vec3::new(3.2, 3.0, 2.85);
    }
    if d.y > 0.35 && d.x.abs() < 0.72 && (d.z - 0.38).abs() < 0.095 {
        color += Vec3::splat(2.75);
    }
    if d.x > 0.8 && (d.y - 0.19).abs() < 0.075 {
        color += Vec3::new(2., 2.4, 2.9);
    }
    color
}

fn direction(face: u32, u: f32, v: f32) -> Vec3 {
    match face {
        0 => Vec3::new(1., -v, -u),
        1 => Vec3::new(-1., -v, u),
        2 => Vec3::new(u, 1., v),
        3 => Vec3::new(u, -1., -v),
        4 => Vec3::new(u, -v, 1.),
        _ => Vec3::new(-u, -v, -1.),
    }
    .normalize()
}

fn sample(i: u32, n: u32, rough: f32, diffuse: bool) -> Vec3 {
    let x = i.reverse_bits() as f32 / 4294967296.;
    let z = if diffuse {
        (1. - x).sqrt()
    } else {
        ((1. - x) / (1. + (rough.powi(4) - 1.) * x)).sqrt()
    };
    let (s, c) = (TAU * i as f32 / n as f32).sin_cos();
    Vec3::new(c, s, 0.) * (1. - z * z).max(0.).sqrt() + Vec3::Z * z
}

fn cube(base: u32, levels: u32, diffuse: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    for side in 0..6 {
        for mip in 0..levels {
            let n = base >> mip;
            let rough = mip as f32 / (levels - 1).max(1) as f32;
            let count = if mip == 0 && !diffuse {
                1
            } else {
                96
            };
            let directions: Vec<_> = (0..count)
                .map(|i| {
                    let h = sample(i, count, rough, diffuse);
                    if diffuse {
                        h
                    } else {
                        2. * h.z * h - Vec3::Z
                    }
                })
                .collect();
            for y in 0..n {
                for x in 0..n {
                    let uv = |i: u32| {
                        (2. * i as f32 + 1.) / n as f32 - 1.
                    };
                    let normal = direction(side, uv(x), uv(y));
                    let (t, b) = normal.any_orthonormal_pair();
                    let mut sum = Vec3::ZERO;
                    let mut total = 0.;
                    for &l in &directions {
                        let weight = if diffuse {
                            1.
                        } else {
                            l.z.max(0.)
                        };
                        sum += radiance(t * l.x + b * l.y + normal * l.z) * weight;
                        total += weight;
                    }
                    let rgb = (sum / (total * 4.)).clamp(Vec3::ZERO, Vec3::ONE);
                    bytes.extend(rgb.to_array().map(|c| {
                        (c * 255.).round() as u8
                    }));
                    bytes.push(255);
                }
            }
        }
    }
    bytes
}

fn brdf() -> Vec<u8> {
    let mut bytes = Vec::new();
    for y in 0..64 {
        let r = (y as f32 + 0.5) / 64.;
        let k = r * r / 2.;
        for x in 0..64 {
            let nv = (x as f32 + 0.5) / 64.;
            let v = Vec3::new((1. - nv * nv).sqrt(), 0., nv);
            let mut terms = Vec2::ZERO;
            for i in 0..128 {
                let h = sample(i, 128, r, false);
                let vh = v.dot(h).max(0.);
                let nl = 2. * vh * h.z - nv;
                if nl > 0. {
                    let smith = |u: f32| {
                        u / (u * (1. - k) + k)
                    };
                    let g = smith(nv) * smith(nl) * vh / (h.z * nv);
                    let f = (1. - vh).powi(5);
                    terms += Vec2::new(1. - f, f) * g;
                }
            }
            bytes.extend((terms / 128.).to_array().map(|t| {
                (t * 255.).round() as u8
            }));
        }
    }
    bytes
}

pub fn environment(device: &Device, queue: &Queue) -> [TextureView; 3] {
    use wgpu::util::{DeviceExt, TextureDataOrder};
    static MAPS: OnceLock<[Vec<u8>; 3]> = OnceLock::new();
    let maps = MAPS.get_or_init(|| {
        [cube(16, 1, true), cube(64, 7, false), brdf()]
    });
    std::array::from_fn(|i| {
        let size = if i == 0 {
            16
        } else {
            64
        };
        let texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("Prism studio"),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: if i == 2 {
                        1
                    } else {
                        6
                    },
                },
                dimension: TextureDimension::D2,
                format: if i == 2 {
                    TextureFormat::Rg8Unorm
                } else {
                    TextureFormat::Rgba8Unorm
                },
                mip_level_count: if i == 1 {
                    7
                } else {
                    1
                },
                sample_count: 1,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            TextureDataOrder::LayerMajor,
            &maps[i],
        );
        texture.create_view(&TextureViewDescriptor {
            dimension: Some(if i == 2 {
                TextureViewDimension::D2
            } else {
                TextureViewDimension::Cube
            }),
            ..Default::default()
        })
    })
}
