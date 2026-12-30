//! A macro tea-light shot. Geometry and light are authored in solver units.
//! Neither the solver nor the path tracer consumes the reference photographs.
pub(super) mod optics;
mod surfaces;
use super::burner::Candle;
use anyhow::Result;
use athena_prism::{
    Camera, Material, Mesh, NodeId, Scene, Vertex, View,
    capture::Headless,
    geometry::solids,
    raytracing::path::{Bsdf, Environment, Lens, Lighting, Rectangle, ResidentSample, SceneSample},
};
use glam::{DMat4, DVec3, Vec2, Vec3};
use impulse_fields::combustion::candle::{Drive, Jet};
use std::f64::consts::FRAC_PI_2;

const WAX: f64 = 1.409;
const DISTANCE: f64 = 7.8;
const HEIGHT: f64 = 2.10;
const PITCH: f64 = 0.105;

// The wick sits near the right side of the gas domain, leaving room
// for a leftward puff. Keep the emitter proposal in the same units.
const SCALE: f32 = 0.554;
const EXTENT: [f32; 3] = [3.5, 1.6, 2.56];
const TIP: [f32; 3] = [3.03, 0.8, 0.513];

pub(super) const EXTINCTION: f32 = 885.;
pub(super) const PRE_ROLL: f32 = 2.5;

pub(super) fn mist(device: &wgpu::Device, dt: f32) -> Result<athena::rt::volume::Mist> {
    athena::rt::volume::Mist::new(device, EXTENT, TIP, dt)
}

pub(super) fn gas(
    device: &wgpu::Device,
    mut domain: impulse_fields::combustion::Domain,
) -> Box<impulse_fields::combustion::candle::Candle> {
    use impulse_fields::combustion::candle;
    domain.confinement = 7.3;
    domain.spacing = EXTENT.map(|length| {
        length / 128.
    });
    let mut gas = candle::Candle::new(device, domain, TIP, candle::Material::default());
    gas.set_mixing_length(0.682);
    gas.set_reaction_rate(44.);
    gas.set_soot_kinetics(103., 0.001);
    Box::new(gas)
}

pub(super) fn calibrate(flame: &mut athena::rt::Flame) -> Result<()> {
    let origin =
        DVec3::new(0.003, -0.009, WAX + 0.119) - DVec3::from_array(TIP.map(f64::from)) * f64::from(SCALE);
    let extent = EXTENT.map(|length| {
        length * SCALE
    });
    flame.reaction_response(1., 15., TIP[2] * SCALE, 0.081)?;
    flame.calibrate(origin, extent, [440000., 880000., 2190000.], 1. / SCALE, 1.92)
}

// Approximate pressure-driven release with a fitted crosswind threshold.
// Keep unreleased tracer in the wick reservoir between gusts.
pub(super) fn permeability(air: Drive, jet: Jet) -> f32 {
    let speed = (air.wind[0] + jet.velocity[0]).abs();
    let q = ((speed - 4.96) / 2.2).clamp(0., 1.);
    0.057 + 0.46 * q * q * (3. - 2. * q)
}

pub(super) fn draught(t: f32, mut air: Drive, mut jet: Jet) -> (Drive, Jet) {
    let t = t - 0.136;
    let gust = (-((t - 2.78) / 0.122).powi(2)).exp();
    let wake = ((t - 2.71) * 8.0).clamp(0.0, 1.0);
    air.wind[0] = air.wind[0] * 0.26 - wake * (1.38 + 0.64 * (t * 13.0).cos());
    air.wind[1] = air.wind[1] * 0.33 + wake * (0.76 * (21. * t).sin() + 0.32 * (39. * t).cos());
    // The initial chimney draft subsides before the cross-flow arrives.
    let settling = 1. - (-3. * t.max(0.)).exp();
    air.wind[2] -= 0.68 * settling * (1. - wake);
    air.wind[2] -= wake * (0.18 + 2.23 * (14. * t).sin());
    let recovery = ((t - 3.16) * 4.6).clamp(0.0, 1.0);
    let eddy = 1.18 + recovery * 1.09 + 0.49 * (21. * t).cos();
    air.wind[0] -= 0.52 * recovery;
    air.wind[2] += 0.17 * recovery;
    jet.radius = 0.084 + 0.088 * wake;
    // A warm, buoyant core remains near the wick as the cold jet passes.
    let shear = 0.72 * (10. * t).sin() - 0.73;
    let lift = 0.69 - air.wind[2] * 0.79 + 0.13 * (16. * t).sin();
    let trailing = (-((t - 3.64) / 0.163).powi(2)).exp();
    air.wind[0] -= 3.08 * trailing;
    air.wind[2] += 0.85 * trailing;
    jet.velocity = [
        -2.45 * gust - wake * eddy - 2.45 * trailing,
        0.32 * gust + 0.88 * wake * (16. * t).sin(),
        0.11 * gust + wake * (shear + (lift - shear) * recovery) + 0.55 * trailing,
    ];
    (air, jet)
}

// The background is an analytic far-field light rig. Integrate the defocused
// highlights against a clipped exit pupil once, independently of the near lens.
fn sky() -> Result<Environment> {
    let [width, height] = [3072_u32, 1536];
    let pitch = PITCH as f32;
    let mut pixels = vec![[0.00032, 0.00030, 0.00018]; (width * height) as usize];
    let lights = [
        (Vec2::new(624., 21.), 106., Vec3::new(1.35, 0.82, 0.14)),
        (Vec2::new(485., 132.), 111., Vec3::new(0.006, 0.0047, 0.0016)),
        (Vec2::new(136., 311.), 126., Vec3::new(0.0013, 0.00085, 0.00026)),
        (Vec2::new(585., 376.), 105., Vec3::new(0.005, 0.004, 0.002)),
        (Vec2::new(429., 408.), 98., Vec3::new(0.054, 0.041, 0.025)),
        (Vec2::new(612., 41.), 115., Vec3::new(0.023, 0.017, 0.007)),
        (Vec2::new(-131., 205.), 200., Vec3::new(0.007, 0.005, 0.001)),
        (Vec2::new(422., -321.), 144., Vec3::new(0.022, 0.016, 0.006)),
        (Vec2::new(514., -246.), 124., Vec3::new(0.029, 0.02, 0.01)),
        (Vec2::new(282., -117.), 149., Vec3::new(0.009, 0.007, 0.001)),
        (Vec2::new(440., 116.), 117., Vec3::new(0.0016, 0.0015, 0.00041)),
        (Vec2::new(817., 29.), 139., Vec3::new(0.024, 0.014, 0.005)),
    ];
    let center = Vec2::new(384., 216.);
    let k = (DISTANCE / HEIGHT) as f32 * 432.;
    for row in height / 3..height * 2 / 3 {
        let latitude = std::f32::consts::PI * (0.5 - (row as f32 + 0.5) / height as f32);
        for col in width / 6..width / 3 {
            let longitude = std::f32::consts::TAU * ((col as f32 + 0.5) / width as f32 - 0.25);
            let y = latitude.cos() * longitude.cos();
            let z = latitude.sin();
            let forward = y * pitch.cos() - z * pitch.sin();
            let p = center
                + k * Vec2::new(-longitude.sin() * latitude.cos(), -z * pitch.cos() - y * pitch.sin())
                    / forward;
            let mut color = Vec3::new(0.00158, 0.00207, 0.00025);
            color += Vec3::new(0.00464, 0.00198, 0.00026)
                * (-p.distance_squared(Vec2::new(614., 134.)) / 115000.).exp();
            for (light, radius, tint) in lights {
                let offset = (light - center) * 0.105;
                let outside = p.distance(light - offset) / radius;
                let inside = p.distance(light + offset) / radius;
                let r = outside.max(inside);
                if r > 1.12 {
                    continue;
                }
                // Field-dependent vignetting and a narrow dispersive rim
                // at the far aperture. Use angular coordinates for both
                // the direct background and its reflection through glass.
                let disk = 1. / (1. + ((r - 1.) * 206.).exp());
                let edge = (-((r - 0.977) * 48.).powi(2)).exp();
                let highlight = (-((outside - 0.982) * 49.).powi(2)).exp() * disk;
                let glass = Vec3::new(0.18, 0.32, 0.37) * edge;
                // Partial internal reflections collect on the outside rim,
                // strongest on the side opposite the optical axis.
                let radial = (light - center).normalize_or_zero();
                let azimuth = radial.dot((p - light) / radius);
                let glint = ((azimuth - 0.17) * 1.8).clamp(0., 1.);
                let rim = (-((outside - 0.99) * 30.).powi(2)).exp() * disk;
                let illumination = (1.1 - 0.44 * r.powi(2)) * disk;
                color += tint * (Vec3::splat(illumination + 0.48 * highlight + 1.14 * glint * rim) + glass);
            }
            pixels[(row * width + col) as usize] = color.to_array();
        }
    }
    Ok(Environment::new([width, height], pixels)?.bilinear())
}

fn add(scene: &mut Scene, name: &str, mesh: Mesh, center: DVec3, material: Material) -> NodeId {
    let id = scene.add_mesh(mesh);
    scene.add(name, Some(id), None, DMat4::from_translation(center), material)
}

fn studio() -> Result<Lighting> {
    let lights = vec![
        // A high warm bounce card lights the opposite face of the foil
        // in the mirror. Keep the lower edge clear of the viewing cone.
        Rectangle {
            center: DVec3::new(5.1, -9.25, 2.64),
            u: Vec3::X * 4.81,
            v: -Vec3::Z * 1.02,
            radiance: Vec3::new(0.293, 0.277, 0.24),
        },
        Rectangle {
            center: DVec3::new(1.96, -2.23, 1.43),
            u: Vec3::new(0.31, 0.235, 0.),
            v: -Vec3::Z * 1.83,
            radiance: Vec3::new(0.80, 0.81, 0.75),
        },
        Rectangle {
            center: DVec3::new(2.88, -1.35, 1.47),
            u: Vec3::new(2.6, 1.55, 0.),
            v: -Vec3::Z * 1.75,
            radiance: Vec3::new(0.081, 0.089, 0.085),
        },
        Rectangle {
            center: DVec3::new(2.8, 0.9, 1.7),
            u: Vec3::Z * 1.8,
            v: Vec3::Y * 0.56,
            radiance: Vec3::new(0.13, 0.171, 0.3),
        },
        Rectangle {
            center: DVec3::new(-3.15, 1.7, 1.8),
            u: Vec3::X * 0.81,
            v: Vec3::Z * 1.34,
            radiance: Vec3::new(0.23, 0.194, 0.166),
        },
        Rectangle {
            center: DVec3::new(0.92, 2.45, 3.89),
            u: Vec3::X * 0.64,
            v: Vec3::Z * 0.76,
            radiance: Vec3::new(4.35, 4.12, 3.94),
        },
    ];
    Ok(Lighting {
        lights,
        environment: sky()?,
        ..Default::default()
    })
}

// A soft flag crosses the narrow side light ahead of the draught.
// Model the penumbra and core separately from the candle bounce.
fn side_visibility(seconds: f32) -> f32 {
    let cover = |start: f32, end: f32| {
        let f = ((seconds - start) / (end - start)).clamp(0., 1.);
        f * f * (3. - 2. * f)
    };
    1. - (0.32 * cover(0.95, 1.33) + 0.68 * cover(1.21, 1.57))
}

pub(super) struct Study {
    candle: Candle,
    scene: Scene,
    lighting: Lighting,
    ember: [NodeId; 2],
}

impl Study {
    pub(super) fn new(gpu: &Headless) -> Result<Self> {
        let mut scene = Scene::default();
        let mut lighting = studio()?;
        let center = DVec3::Z * WAX;
        let metal = add(
            &mut scene,
            "Pressed aluminum",
            surfaces::sleeve()?,
            center,
            Material {
                roughness: 0.405,
                metallic: 0.899,
                ..Material::metal([221, 223, 232])
            },
        );
        lighting.materials.insert(
            metal,
            Bsdf::Layered {
                ior: 1.4,
                anisotropy: 0.07,
                rotation: 0.,
                clearcoat: 0.,
                coat_roughness: 0.1,
            },
        );
        let pool = solids::lathe(
            &[
                (0., -0.33),
                (0.479, -0.33),
                (0.495, -0.007),
                (0.494, -0.001),
                (0.483, -0.006),
                (0.45, -0.009),
                (0.16, -0.007),
                (0.07, -0.005),
                (0.03, -0.005),
                (0., -0.003),
            ],
            240,
        );
        let wax = add(
            &mut scene,
            "Wax meniscus",
            pool,
            center,
            Material {
                metallic: 0.,
                roughness: 0.114,
                ..Material::paint([250, 223, 187])
            },
        );
        lighting.materials.insert(
            wax,
            Bsdf::Diffusion {
                ior: 1.43,
                transport: [0.094, 0.064, 0.038],
                transmission: 0.41,
            },
        );
        add(
            &mut scene,
            "Burnished foot",
            surfaces::foot()?,
            center,
            Material {
                metallic: 0.34,
                roughness: 0.455,
                ..Material::metal([247, 197, 134])
            },
        );
        let wick = solids::lathe(
            &[
                (0., -0.012),
                (0.02, -0.012),
                (0.012, 0.036),
                (0.018, 0.072),
                (0.022, 0.094),
                (0.018, 0.106),
                (0., 0.108),
            ],
            42,
        );
        add(
            &mut scene,
            "Carbonized cotton",
            wick,
            center + DVec3::new(0.003, -0.009, 0.),
            Material::paint([29, 21, 17]),
        );
        let ember = [(-0.009, 0.113), (0.015, 0.117)].map(|(x, z)| {
            add(
                &mut scene,
                "Wick tip",
                solids::sphere(0.009),
                center + DVec3::new(x, -0.013, z),
                Material::paint([236, 87, 25]),
            )
        });
        let floor = solids::extrude(&solids::rounded_rect(Vec2::new(4., 3.), 0.015), &[], 0.025, false);
        let glass = add(
            &mut scene,
            "Smoked mirror",
            floor,
            DVec3::new(0., -2.08, WAX - 0.4395),
            Material {
                metallic: 0.,
                roughness: 0.,
                ..Material::paint([255, 255, 255])
            },
        );
        lighting.materials.insert(
            glass,
            Bsdf::Medium {
                ior: 1.61,
                absorption: [2.7, 3., 4.4],
            },
        );
        add(
            &mut scene,
            "Back edge of glass",
            solids::extrude(&solids::rounded_rect(Vec2::new(4.01, 0.045), 0.013), &[], 0.082, false),
            DVec3::new(0., 0.967, WAX - 0.45),
            Material {
                roughness: 0.51,
                metallic: 0.63,
                ..Material::metal([48, 44, 32])
            },
        );
        add(
            &mut scene,
            "Surface residue",
            surfaces::residue()?,
            center - DVec3::Z * 0.427,
            Material {
                roughness: 0.97,
                ..Material::paint([40, 34, 25])
            },
        );
        Ok(Self {
            candle: Candle::tea_light(gpu)?,
            lighting,
            scene,
            ember,
        })
    }

    pub(super) fn sample(
        &mut self,
        gpu: &Headless,
        seconds: f64,
        f_number: f32,
        focus: Option<f32>,
    ) -> Result<ResidentSample> {
        let (gas, _) = self.candle.sample(gpu, seconds as f32)?;
        let drift = (1. - (-seconds / 2.15).exp()) / (1. - (-4.0_f64 / 2.15).exp());
        let mut view = View::new(Camera {
            target: DVec3::new(-0.028 - drift * 0.047, 0., WAX + 0.16 + drift * 0.085),
            radius: DISTANCE / 3.6,
            azimuth: -FRAC_PI_2 + 0.0054 * drift,
            elevation: PITCH - 0.011 * drift,
            zoom: 1.,
            perspective: true,
        });
        // A small camera exposure recovery after extinction.
        let frame_time = (seconds * 24.).round() as f32 / 24.;
        let recovery = 1. - (-3. * (frame_time - 2.82).max(0.)).exp();
        view.exposure = 3.4 + 0.42 * recovery;
        let mut lighting = self.lighting.clone();
        // Overhead bounce fades at extinction.
        let bounce = ((2.86 - frame_time) / 0.09).clamp(0., 1.);
        lighting.lights.push(Rectangle {
            center: DVec3::new(1.93, -1.36, 1.256),
            u: Vec3::new(0.104, 0.181, 0.),
            v: -Vec3::Z * 0.52,
            radiance: Vec3::new(0.9, 0.906, 0.85) * (0.03 + side_visibility(frame_time)),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(-2.08, -8.8, 1.99),
            u: Vec3::X * 9.6,
            v: -Vec3::Z * 4.8,
            radiance: Vec3::new(0.015, 0.013, 0.011),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(-2.68, -2.26, 1.46),
            u: Vec3::X * 2.35,
            v: -Vec3::Z * 2.1,
            radiance: Vec3::new(0.033, 0.026, 0.02),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(0., 0.15, 4.2),
            u: Vec3::X * 1.4,
            v: -Vec3::Y * 1.6,
            radiance: Vec3::new(3.44, 3.45, 3.29) + Vec3::new(3.8, 3.28, 2.4) * bounce,
        });
        let cooling = (-1.1 * (seconds as f32 - 2.97).max(0.)).exp();
        for ember in self.ember {
            lighting.materials.insert(
                ember,
                Bsdf::Emitter {
                    radiance: [6.7 * cooling, 1.81 * cooling, 0.53 * cooling],
                },
            );
        }
        Ok(ResidentSample {
            meshes: Vec::new(),
            volume: Some(gas),
            sample: SceneSample {
                scene: self.scene.clone(),
                view,
                volume: None,
                lighting,
                lens: Some(Lens {
                    focal_mm: (DISTANCE * 36. / HEIGHT) as f32,
                    sensor_height_mm: 36.,
                    f_number,
                    focus_m: focus.unwrap_or(DISTANCE as f32),
                }),
            },
        })
    }
}
