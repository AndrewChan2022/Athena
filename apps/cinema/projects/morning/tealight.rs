//! A macro tea-light shot. Geometry and light are authored in solver units.
//! Neither the solver nor the path tracer consumes the reference photographs.
pub(super) mod optics;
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
const PITCH: f64 = 0.106;

// The wick sits near the right side of the gas domain, leaving room
// for a leftward puff. Keep the emitter proposal in the same units.
const SCALE: f32 = 0.554;
const EXTENT: [f32; 3] = [3.5, 1.6, 2.56];
const TIP: [f32; 3] = [3.03, 0.8, 0.513];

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
    gas.set_mixing_length(0.607);
    gas.set_reaction_rate(44.);
    gas.set_soot_kinetics(103., 0.001);
    Box::new(gas)
}

pub(super) fn calibrate(flame: &mut athena::rt::Flame) -> Result<()> {
    let origin = DVec3::new(0.003, -0.009, WAX + 0.113)
        - DVec3::from_array(TIP.map(f64::from)) * f64::from(SCALE);
    let extent = EXTENT.map(|length| {
        length * SCALE
    });
    flame.reaction_response(1., 15., TIP[2] * SCALE, 0.081)?;
    flame.calibrate(origin, extent, [298000., 623000., 1540000.], 1. / SCALE, 1.92)
}

pub(super) fn draught(t: f32, mut air: Drive, mut jet: Jet) -> (Drive, Jet) {
    let t = t - 0.136;
    let gust = (-((t - 2.78) / 0.122).powi(2)).exp();
    let wake = ((t - 2.71) * 8.0).clamp(0.0, 1.0);
    air.wind[0] = air.wind[0] * 0.26 - wake * (1.68 + 0.54 * (t * 13.0).cos());
    air.wind[1] = air.wind[1] * 0.33 + wake * (0.76 * (21. * t).sin() + 0.32 * (39. * t).cos());
    // The initial chimney draft subsides before the cross-flow arrives.
    let settling = 1. - (-3. * t.max(0.)).exp();
    air.wind[2] -= 0.68 * settling * (1. - wake);
    air.wind[2] -= wake * (-0.04 + 2.74 * (14. * t).sin());
    let eddy = 1.77 + 1.51 * (21. * t).cos();
    jet.radius = 0.084 + 0.10 * wake;
    // A warm, buoyant core remains near the wick as the cold jet passes.
    let recovery = ((t - 3.24) * 4.0).clamp(0.0, 1.0);
    let shear = 1.62 * (10. * t).sin() + 0.82 * (9. * t + 4.5).sin();
    let lift = 0.72 - air.wind[2] * 0.78 + 0.36 * (19. * t).sin();
    jet.velocity = [
        -2.45 * gust - wake * eddy,
        0.32 * gust + 0.88 * wake * (16. * t).sin(),
        0.11 * gust + wake * (shear + (lift - shear) * recovery),
    ];
    (air, jet)
}

// The background is an analytic far-field light rig. Integrate the defocused
// highlights against a clipped exit pupil once, independently of the near lens.
fn sky() -> Result<Environment> {
    let [width, height] = [2048_u32, 1024];
    let pitch = PITCH as f32;
    let mut pixels = vec![[0.00032, 0.00030, 0.00018]; (width * height) as usize];
    let lights = [
        (Vec2::new(623., 14.), 110., Vec3::new(1.38, 0.77, 0.153)),
        (Vec2::new(486., 129.), 113., Vec3::new(0.012, 0.010, 0.004)),
        (Vec2::new(122., 315.), 117., Vec3::new(0.002, 0.001, 0.0002)),
        (Vec2::new(588., 384.), 113., Vec3::new(0.017, 0.012, 0.004)),
        (Vec2::new(614., 45.), 109., Vec3::new(0.022, 0.016, 0.005)),
        (Vec2::new(-102., 201.), 179., Vec3::new(0.006, 0.005, 0.0009)),
        (Vec2::new(432., -363.), 164., Vec3::new(0.014, 0.011, 0.004)),
        (Vec2::new(561., -281.), 161., Vec3::new(0.001, 0.001, 0.0005)),
        (Vec2::new(282., -117.), 149., Vec3::new(0.009, 0.007, 0.001)),
        (Vec2::new(411., 110.), 123., Vec3::new(0.001, 0.001, 0.0002)),
        (Vec2::new(810., 26.), 133., Vec3::new(0.018, 0.013, 0.005)),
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
            let mut color = Vec3::new(0.0016, 0.0021, 0.00018);
            color += Vec3::new(0.004, 0.0018, 0.0002)
                * (-p.distance_squared(Vec2::new(614., 134.)) / 115000.).exp();
            for (light, radius, tint) in lights {
                let offset = (light - center) * 0.106;
                let r = p.distance(light - offset).max(p.distance(light + offset)) / radius;
                let disk = 1. / (1. + ((r - 1.) * 174.).exp());
                let edge = (-((r - 0.96) * 24.).powi(2)).exp();
                color += tint * (disk * (1.01 - 0.31 * r * r) + 0.19 * edge);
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

fn sleeve() -> Result<Mesh> {
    let mut profile = vec![
        (0., -0.427),
        (0.435, -0.427),
        (0.468, -0.426),
        (0.481, -0.423),
        (0.490, -0.412),
        (0.494, -0.394),
        (0.494, -0.375),
    ];
    for k in 1..=44 {
        let f = k as f32 / 44.;
        profile.push((0.494 + 0.011 * f, -0.375 + 0.362 * f));
    }
    profile.extend([
        (0.508, -0.007),
        (0.508, 0.000),
        (0.506, 0.005),
        (0.503, 0.006),
        (0.500, 0.004),
        (0.499, -0.004),
        (0.488, -0.396),
        (0., -0.396),
    ]);
    let body = solids::lathe(&profile, 384);
    let mut vertices = body.vertices().to_vec();
    for v in &mut vertices {
        let p = Vec3::from(v.position);
        let a = p.y.atan2(p.x);
        let radial = Vec3::new(a.cos(), a.sin(), 0.);
        let ripple = (a * 13. + p.z * 4.).sin() * 0.00055 + (a * 31. - p.z * 7.).sin() * 0.00022;
        if p.truncate().length() > 0.43 {
            let crease = (7. * a + 1.3).cos() * (5. * a - 2.2).sin();
            let heel = (-((p.z + 0.384) / 0.036).powi(2)).exp();
            let wrinkle = 0.006 * crease * heel;
            let free_edge = ((p.z + 0.404) / 0.04).clamp(0., 1.);
            let lift = free_edge * (0.002 * (6. * a).cos() + 0.0012 * (15. * a).cos());
            v.position = (p + radial * (ripple + wrinkle) + Vec3::Z * lift).to_array();
            let slope = (a * 13. + p.z * 4.).cos() * 0.014 + (a * 31. - p.z * 7.).cos() * 0.013;
            let n = Vec3::from(v.normal);
            let dimple = (41. * a + 12. * p.z).sin() * (36. * p.z + 19. * a).cos();
            // Break up regular tool marks without a time-varying noise texture.
            let drift = 1.5 * (31. * a + 62. * p.z).sin() + 2.1 * dimple;
            let grain = (137. * a + 174. * p.z + drift).sin() * (102. * a - 263. * p.z - drift).cos();
            let pit = (74. * a - 153. * p.z).cos() * (33. * a + 97. * p.z).sin();
            let tangent = Vec3::Z.cross(radial) * (slope + 0.052 * dimple + 0.088 * grain + 0.063 * pit);
            let vertical = 0.066 * grain + 0.048 * pit - wrinkle * (p.z + 0.384) * 1543.;
            v.normal = (n - (tangent + vertical * Vec3::Z) * n.dot(radial)).normalize().to_array();
        }
    }
    Mesh::new(vertices)
}

// Sparse residue and hairline scratches on the mirror. Keep positions
// stable in world space so they follow focus and perspective during the dolly.
fn residue() -> Result<Mesh> {
    let mut state = 3731_u32;
    let mut unit = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    let mut marks = Vec::new();
    for _ in 0..3700 {
        let x = 4.1 * (unit() - 0.5);
        let y = 4.6 * unit() - 3.65;
        let p = Vec3::new(x, y, 0.00061);
        if p.truncate().length_squared() < 0.25 {
            continue;
        }
        let angle = std::f32::consts::TAU * unit();
        let size = 0.002 + 0.006 * unit().powi(4);
        let mut length = size;
        if unit() < 0.06 {
            length *= 6.;
        }
        let axis = Vec3::new(angle.cos(), angle.sin(), 0.);
        let u = length * axis;
        let v = size * Vec3::Z.cross(axis);
        for corner in [p - u, p - v, p + u, p - u, p + u, p + v] {
            marks.push(Vertex::new(corner, Vec3::Z));
        }
    }
    Mesh::new(marks)
}

fn studio() -> Result<Lighting> {
    let lights = vec![
        Rectangle {
            center: DVec3::new(1.96, -2.23, 1.43),
            u: Vec3::new(0.31, 0.235, 0.),
            v: -Vec3::Z * 1.83,
            radiance: Vec3::new(0.68, 0.67, 0.58),
        },
        Rectangle {
            center: DVec3::new(2.88, -1.35, 1.47),
            u: Vec3::new(2.6, 1.55, 0.),
            v: -Vec3::Z * 1.75,
            radiance: Vec3::new(0.114, 0.124, 0.118),
        },
        Rectangle {
            center: DVec3::new(2.8, 0.9, 1.7),
            u: Vec3::Z * 1.8,
            v: Vec3::Y * 0.56,
            radiance: Vec3::new(0.102, 0.136, 0.27),
        },
        Rectangle {
            center: DVec3::new(-3.15, 2.6, 1.8),
            u: Vec3::X * 0.48,
            v: Vec3::Z * 1.34,
            radiance: Vec3::new(0.43, 0.33, 0.225),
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
            sleeve()?,
            center,
            Material {
                roughness: 0.46,
                metallic: 0.917,
                ..Material::metal([201, 202, 205])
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
                (0.07, -0.008),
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
                roughness: 0.36,
                ..Material::paint([223, 203, 171])
            },
        );
        lighting.materials.insert(
            wax,
            Bsdf::Diffusion {
                ior: 1.43,
                transport: [0.07, 0.049, 0.031],
                transmission: 0.54,
            },
        );
        let crimp = solids::lathe(
            &[(0.476, -0.426), (0.487, -0.423), (0.493, -0.412), (0.495, -0.403), (0.493, -0.394), (0.488, -0.389)],
            384,
        );
        add(
            &mut scene,
            "Burnished foot",
            crimp,
            center,
            Material {
                metallic: 0.8,
                roughness: 0.56,
                ..Material::metal([198, 159, 112])
            },
        );
        let wick = solids::lathe(
            &[
                (0., -0.012),
                (0.02, -0.012),
                (0.012, 0.036),
                (0.017, 0.072),
                (0.022, 0.094),
                (0.017, 0.106),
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
        let ember = [(-0.007, 0.107), (0.014, 0.112)].map(|(x, z)| {
            add(
                &mut scene,
                "Wick tip",
                solids::sphere(0.009),
                center + DVec3::new(x, -0.013, z),
                Material::paint([236, 87, 25]),
            )
        });
        let floor = solids::extrude(&solids::rounded_rect(Vec2::new(4., 3.), 0.015), &[], 0.025, false);
        add(
            &mut scene,
            "Smoked mirror",
            floor,
            DVec3::new(0., -2.02, WAX - 0.4395),
            Material {
                metallic: 0.959,
                roughness: 0.061,
                ..Material::metal([228, 218, 184])
            },
        );
        add(
            &mut scene,
            "Surface residue",
            residue()?,
            center - DVec3::Z * 0.427,
            Material::paint([38, 32, 21]),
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
        view.exposure = 3.4;
        let mut lighting = self.lighting.clone();
        lighting.lights.push(Rectangle {
            center: DVec3::new(-2.34, -2.6, 1.64),
            u: Vec3::X * 1.41,
            v: -Vec3::Z * 2.,
            radiance: Vec3::new(0.049, 0.035, 0.019),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(0., 0.15, 4.2),
            u: Vec3::X * 1.4,
            v: -Vec3::Y * 1.6,
            radiance: Vec3::new(3.35, 3.27, 3.1),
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
