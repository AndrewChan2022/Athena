//! Shot-specific lighting and material bindings.
use super::{
    bridge::{Role, Stage},
    lighting,
};
use anyhow::{Result, bail};
use glam::{DVec3, Vec3};
use athena_prism::{
    Scene,
    raytracing::path::{Bsdf, Environment, Lighting, Rectangle, Volume},
};

pub fn shot_id(name: &str) -> Result<u32> {
    match name {
        "impact" => Ok(1),
        "splash" => Ok(4),
        "bubbles" => Ok(5),
        "candle" => Ok(6),
        "dawn" => Ok(7),
        _ => bail!("unknown study, use impact, splash, bubbles, candle or dawn"),
    }
}

// Broad soft sources give the curved films a continuous reflected gradient.
fn bubble_sky() -> Result<Environment> {
    let mut pixels = Vec::new();
    for y in 0..128 {
        let theta = std::f32::consts::PI * (y as f32 + 0.5) / 128.;
        for x in 0..256 {
            let phi = std::f32::consts::TAU * (x as f32 + 0.5) / 256.;
            let dir = Vec3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos());
            let key = dir.dot(Vec3::new(0.68, -0.6, 0.42).normalize()).max(0.).powi(6);
            let rim = (-32. * (dir.z - 0.48).powi(2)).exp();
            let rgb = Vec3::new(0.12, 0.17, 0.26)
                + Vec3::new(5.2, 4.6, 4.1) * key
                + Vec3::new(2.7, 3.2, 3.8) * rim;
            pixels.push(rgb.to_array());
        }
    }
    Environment::new([256, 128], pixels)
}

fn haze(center: DVec3) -> Volume {
    let mut cells = Vec::new();
    for z in 0..24 {
        for y in 0..24 {
            for x in 0..24 {
                let p = (Vec3::new(x as f32, y as f32, z as f32) - 11.5) / 12.;
                let density = (1. - p.length_squared()).max(0.).powi(3);
                cells.push([0., 0., 0., 0.58 * density]);
            }
        }
    }
    Volume {
        min: center - DVec3::splat(1.45),
        max: center + DVec3::splat(1.45),
        size: [24; 3],
        cells,
        albedo: [0.96, 0.8, 0.59],
    }
}

pub fn studio(
    id: u32,
    scene: &Scene,
    stage: &Stage,
    mut volume: Option<Volume>,
    environment: Option<&Environment>,
    seconds: f64,
) -> Result<(Lighting, Option<Volume>)> {
    let mut lamps = lighting()?;
    if stage.fine {
        lamps.environment = Environment::new([1, 1], vec![[0.046, 0.065, 0.1]])?;
        lamps.lights[0].radiance = Vec3::new(13., 10.2, 8.7);
        lamps.lights[1] = Rectangle {
            center: DVec3::new(-1.38, 2.7, 2.6),
            u: Vec3::X * 3.15,
            v: Vec3::new(0., -0.36, 0.29),
            radiance: Vec3::new(16., 20., 25.),
        };
        lamps.lights[2] = Rectangle {
            center: DVec3::new(3.25, -0.8, 1.82),
            u: Vec3::Z * 2.52,
            v: Vec3::Y * 0.52,
            radiance: Vec3::new(7., 11., 15.),
        };
    }
    if let Some(hdr) = environment {
        lamps.environment = hdr.clone();
        lamps.lights.clear();
    } else if id == 5 {
        lamps.environment = bubble_sky()?;
        lamps.lights.truncate(1);
        lamps.lights.push(Rectangle {
            center: DVec3::new(-2.8, -5.8, 4.4),
            u: Vec3::X * 3.5,
            v: -Vec3::Z * 1.6,
            radiance: Vec3::new(8., 9., 11.),
        });
        lamps.lights.push(Rectangle {
            center: DVec3::new(-4.1, -0.6, 1.6),
            u: Vec3::Y * 1.1,
            v: Vec3::Z * 4.,
            radiance: Vec3::new(10., 8., 7.),
        });
    } else if id == 6 {
        lamps.environment = Environment::new([1, 1], vec![[0.026, 0.04, 0.085]])?;
        for light in &mut lamps.lights {
            light.radiance *= 0.19;
        }
        lamps.lights[1].radiance = Vec3::new(3., 5.4, 9.);
        lamps.lights[2] = Rectangle {
            center: DVec3::new(6.1, -0.45, 2.7),
            u: Vec3::Z * 2.4,
            v: Vec3::Y * 1.8,
            radiance: Vec3::new(11., 19., 38.),
        };
    }
    if id == 7 {
        lamps.environment = Environment::new([1, 1], vec![[0.022, 0.033, 0.068]])?;
        for light in &mut lamps.lights {
            light.radiance *= 0.16;
        }
        lamps.lights[1].radiance = Vec3::new(1.8, 3.2, 6.1);
    }
    for draw in scene.draws() {
        let Some(role) = stage.bindings.get(&draw.id) else {
            continue;
        };
        let bsdf = match role {
            Role::Sun(latitude) => Bsdf::Emitter {
                radiance: super::morning::emission(seconds, *latitude),
            },
            Role::Lacquer => Bsdf::Layered {
                ior: 1.49,
                anisotropy: 0.,
                rotation: 0.,
                clearcoat: 0.58,
                coat_roughness: 0.19,
            },
            Role::Oak => Bsdf::Oak {
                transported: false,
            },
            Role::Finish(super::materials::Finish::Wax) if stage.coupled_wick => {
                super::materials::candle_wax()
            }
            Role::Yolk if stage.twilight => Bsdf::Emitter {
                radiance: super::dawn::radiance(seconds),
            },
            Role::Spark if stage.twilight => Bsdf::Emitter {
                radiance: [0.54, 0.18, 0.028],
            },
            Role::Yolk => {
                volume = Some(haze(draw.transform.transform_point3(DVec3::ZERO)));
                Bsdf::Emitter {
                    radiance: [11., 3.2, 0.28],
                }
            }
            Role::Spark if matches!(id, 1 | 7) => Bsdf::Emitter {
                radiance: [14., 5.8, 0.9],
            },
            Role::Water | Role::Crown if stage.fine => Bsdf::FiguredWood {
                spacing: 0.026,
            },
            Role::Droplet => Bsdf::FiguredWood {
                spacing: 0.39,
            },
            Role::Water => Bsdf::Wood {
                spacing: 0.095,
            },
            Role::Bubble => Bsdf::ThinFilm {
                ior: 1.333,
                thickness_nm: 404.,
                variation_nm: 262.,
            },
            _ => continue,
        };
        lamps.materials.insert(draw.id, bsdf);
    }
    Ok((lamps, volume))
}
