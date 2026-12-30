//! Tabletop geometry, lens and lighting for the two 3D liquid studies.
use super::liquid::{Capillary, HALF, RADIUS};
use anyhow::Result;
use glam::{DMat4, DVec3, Vec2, Vec3};
use athena_prism::{
    Camera, Material, Mesh, NodeId, Scene, Vertex, View,
    geometry::{Surface, solids},
    raytracing::path::{Bsdf, Environment, Lens, Lighting, Rectangle},
};
use std::f32::consts::{PI, TAU};

fn ceramic(color: [u8; 3], roughness: f32) -> Material {
    Material {
        metallic: 0.,
        roughness,
        ..Material::paint(color)
    }
}

fn insert(scene: &mut Scene, name: &str, mesh: Mesh, transform: DMat4, paint: Material) -> NodeId {
    let id = scene.add_mesh(mesh);
    scene.add(name, Some(id), None, transform, paint)
}

fn table() -> Mesh {
    let mut surface = Surface::default();
    let inner = HALF - 0.077;
    for (x0, y0, x1, y1) in [
        (-12., -12., 12., -inner),
        (-12., inner, 12., 12.),
        (-12., -inner, -inner, inner),
        (inner, -inner, 12., inner),
    ] {
        surface.flat([
            Vec3::new(x0, y0, -0.0001),
            Vec3::new(x1, y0, -0.0001),
            Vec3::new(x1, y1, -0.0001),
            Vec3::new(x0, y1, -0.0001),
        ]);
    }
    surface.finish()
}

// Smooth ceramic rim, throwing grooves and the curved underside of the cup.
pub(super) fn cup() -> Mesh {
    let mut path = vec![(0., 0.02), (0.22, 0.02), (0.23, 0.), (0.29, 0.)];
    for i in 0..=144 {
        let t = i as f32 / 144.;
        let r = 0.29 + 0.22 * (1. - (-5.2 * t).exp()) + 0.02 * t;
        path.push((r + 0.0012 * (t * 105.).sin(), 0.012 + t * 0.973));
    }
    for i in 0..=16 {
        let a = i as f32 * PI / 16.;
        path.push((0.506 + 0.023 * a.cos(), 0.987 + 0.023 * a.sin()));
    }
    path.extend([(0.48, 0.74), (0.41, 0.22), (0.24, 0.11), (0., 0.11)]);
    solids::lathe(&path, 128)
}

pub(super) fn handle() -> Mesh {
    let mut body = Surface::default();
    let point = |i: u32, j: u32| {
        let t = PI * (i as f32 / 80. * 1.14 - 0.07);
        let a = TAU * j as f32 / 32.;
        let center = Vec3::new(0.472 + 0.335 * t.sin(), 0., 0.54 + 0.331 * t.cos());
        let normal = Vec3::new(t.sin(), 0., t.cos()) * a.cos() + Vec3::Y * a.sin();
        Vertex::new(center + 0.043 * normal, normal)
    };
    for i in 0..80 {
        for j in 0..32 {
            body.quad([point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)]);
        }
    }
    body.finish()
}

fn speckle(v: &mut Vertex, frequency: f32, intensity: f32) {
    let p = Vec3::from(v.position);
    let noise = (p.dot(Vec3::new(23.94, 16.7, 31.45)) * frequency).sin() * 4917.54;
    let a = noise.fract().abs();
    let factor = 1. - intensity * (a.powi(26) + 0.14 * a);
    v.color = [(255. * factor) as u8, (255. * factor) as u8, (255. * factor) as u8, 255];
}

pub(super) fn egg() -> Mesh {
    let mut shell = Surface::default();
    let point = |i: u32, j: u32| {
        let t = PI * (i as f32 / 128. - 0.5);
        let dir = Vec2::from_angle(TAU * j as f32 / 256.);
        let r = 0.349 * (1. - 0.123 * t.sin());
        let x = 0.435 * t.sin();
        let dr = -r * t.sin() - 0.043 * t.cos().powi(2);
        let normal = Vec3::new(-dr, 0.435 * t.cos() * dir.x, 0.435 * t.cos() * dir.y);
        let side = dir * (r * t.cos());
        let mut v = Vertex::new(Vec3::new(x, side.x, side.y), normal.normalize());
        speckle(&mut v, 14., 0.42);
        v
    };
    for i in 0..128 {
        for j in 0..256 {
            shell.quad([point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j)]);
        }
    }
    shell.finish()
}

fn cork(photographic: bool) -> Mesh {
    let mut body = Surface::default();
    let point = |i: u32, j: u32| {
        let dir = Vec2::from_angle(TAU * j as f32 / 112.);
        let x = (i as f32 / 152. - 0.5) * 0.633;
        let mut v = Vertex::new((dir * 0.156).extend(x), dir.extend(0.));
        speckle(&mut v, 47., 0.68);
        if photographic {
            let p = Vec3::from(v.position);
            let pore = (28. * p.x + 51. * p.y + 7. * (p.z * 9.).sin()).sin()
                + (41. * p.x - 29. * p.y + 50. * p.z).cos()
                + 0.35 * (130. * p.z + 122. * p.y).sin();
            let color = (f32::from(v.color[0]) * (1. - 0.77 * ((pore - 1.3) / 0.61).clamp(0., 1.))) as u8;
            v.color = [color, color, color, 255];
        }
        v
    };
    for j in 0..112 {
        for i in 0..152 {
            body.quad([point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j)]);
        }
        for (i, sign) in [(0, -1.), (152, 1.)] {
            let normal = Vec3::Z * sign;
            let cap = |k: u32, sector: u32| {
                let dir = Vec2::from_angle(TAU * sector as f32 / 112.);
                let pos = (dir * (0.156 * k as f32 / 32.)).extend(0.3165 * sign);
                let mut v = Vertex::new(pos, normal);
                speckle(&mut v, 30., 0.52);
                v
            };
            for k in 0..32 {
                let mut face = [cap(k, j), cap(k + 1, j), cap(k + 1, j + 1), cap(k, j + 1)];
                if i == 0 {
                    face.reverse();
                }
                body.quad(face);
            }
        }
    }
    body.finish()
}

pub struct Studio {
    photographic: bool,
    pub scene: Scene,
    pub water: NodeId,
    pub ball: NodeId,
    table: NodeId,
}

impl Studio {
    fn tabletop(photographic: bool) -> Self {
        let mut scene = Scene::default();
        let wood = if photographic {
            ceramic([158, 131, 106], 0.56)
        } else {
            ceramic([157, 126, 96], 0.465)
        };
        let mut flag = Surface::default();
        flag.flat([
            Vec3::new(-12., 2.09, 1.65),
            Vec3::new(12., 2.09, 1.65),
            Vec3::new(12., 12., 1.65),
            Vec3::new(-12., 12., 1.65),
        ]);
        insert(&mut scene, "window shade", flag.finish(), DMat4::IDENTITY, ceramic([32; 3], 0.85));
        let table = insert(&mut scene, "oak", table(), DMat4::IDENTITY, wood);
        let water = insert(&mut scene, "liquid oak", solids::sphere(1.), DMat4::IDENTITY, wood);
        let ball = insert(
            &mut scene,
            "impactor",
            solids::sphere(RADIUS),
            DMat4::IDENTITY,
            Material::metal([183, 199, 203]),
        );
        let glaze = ceramic([216, 206, 195], 0.245);
        let base = DMat4::from_translation(DVec3::new(-1.5, 1.09, 0.));
        insert(&mut scene, "stoneware", cup(), base, glaze);
        insert(&mut scene, "handle", handle(), base, glaze);
        let milk = solids::extrude(&solids::circle(0.484, 128), &[], 0.02, true);
        insert(
            &mut scene,
            "milk",
            milk,
            base * DMat4::from_translation(0.89 * DVec3::Z),
            ceramic([243, 234, 217], 0.2),
        );
        let shell =
            DMat4::from_translation(DVec3::new(1.51, 0.52, 0.352)) * DMat4::from_rotation_z(-0.55);
        insert(&mut scene, "egg", egg(), shell, ceramic([237, 192, 158], 0.41));
        let stopper = DMat4::from_translation(DVec3::new(1.01, -0.69, 0.156))
            * DMat4::from_rotation_z(0.63)
            * DMat4::from_rotation_y(std::f64::consts::FRAC_PI_2);
        insert(&mut scene, "cork", cork(photographic), stopper, ceramic([219, 178, 124], 0.73));
        Self {
            photographic,
            scene,
            water,
            ball,
            table,
        }
    }

    pub fn lighting(&self) -> Result<Lighting> {
        let mut lighting = Lighting {
            environment: Environment::new([1, 1], vec![[0.086, 0.092, 0.10]])?,
            lights: vec![
                Rectangle {
                    center: DVec3::new(0., 3.52, 1.56),
                    u: Vec3::X * 4.2,
                    v: -Vec3::Y * 1.7,
                    radiance: Vec3::new(0.24, 0.191, 0.148),
                },
                Rectangle {
                    center: DVec3::new(-6.2, 2.12, 4.45),
                    u: Vec3::Y * 0.45,
                    v: Vec3::new(0.35, 0., 0.45),
                    radiance: Vec3::new(939., 830., 747.),
                },
                Rectangle {
                    center: DVec3::new(-2.8, -3., 2.4),
                    u: Vec3::X * 2.,
                    v: Vec3::new(0., -1.4, -1.85),
                    radiance: Vec3::new(1.27, 1.17, 1.08),
                },
            ],
            ..Default::default()
        };
        if self.photographic {
            // Preserve a warm side key and a very narrow penumbra. The
            // smaller front bounce keeps the shadow side of the crown dark.
            lighting.lights[1] = Rectangle {
                center: DVec3::new(-6.2, 1.70, 4.50),
                u: Vec3::Y * 0.255,
                v: Vec3::new(0.20, 0., 0.255),
                radiance: Vec3::new(2880., 2510., 2120.),
            };
            lighting.lights[2].radiance *= 0.67;
        }
        lighting.materials.insert(
            self.water,
            Bsdf::Oak {
                transported: true,
            },
        );
        lighting.materials.insert(
            self.table,
            Bsdf::Oak {
                transported: false,
            },
        );
        lighting.materials.insert(
            self.ball,
            Bsdf::Glass {
                ior: 1.51,
            },
        );
        Ok(lighting)
    }

    pub fn camera(&self, f_number: f32, focus: Option<f32>) -> (View, Lens) {
        let distance = 5.85;
        let mut view = View::new(Camera {
            target: DVec3::new(0., 0.24, 0.26),
            radius: distance / 3.6,
            azimuth: -std::f64::consts::FRAC_PI_2,
            elevation: 0.365,
            zoom: 1.395,
            perspective: true,
        });
        if self.photographic {
            view.camera.target = DVec3::new(0.069, 0.20, 0.29);
        }
        view.exposure = 1.;
        let lens = Lens {
            focal_mm: 24. * distance as f32 / 2.29,
            sensor_height_mm: 24.,
            f_number,
            focus_m: focus.unwrap_or(5.69),
        };
        (view, lens)
    }
}

pub struct LiquidStudy {
    studio: Studio,
    pub(super) solver: super::liquid::Liquid,
    surface: super::reconstruct::Surface,
    cached: Option<(u32, athena_prism::raytracing::path::ResidentMesh)>,
}

impl LiquidStudy {
    pub fn new(gpu: &athena_prism::capture::Headless, mode: &str, capillary: Capillary) -> Self {
        use impulse_fields::grid::Method;
        let method = if mode == "flip" {
            Method::Flip(0.94)
        } else {
            Method::Apic
        };
        let solver = super::liquid::Liquid::for_mode(gpu, method, capillary);
        Self {
            studio: Studio::tabletop(std::env::var("PRISM_OAK_STUDIO").as_deref() == Ok("side-lit")),
            surface: super::reconstruct::Surface::new(&gpu.device, &solver),
            solver,
            cached: None,
        }
    }

    pub fn sample(
        &mut self,
        gpu: &athena_prism::capture::Headless,
        seconds: f64,
        f_number: f32,
        focus: Option<f32>,
        readback: &mut u64,
    ) -> Result<athena_prism::raytracing::path::ResidentSample> {
        use super::liquid::DT;
        use athena_prism::raytracing::path::{ResidentSample, SceneSample};
        let time = super::liquid::shot_time(seconds as f32);
        let phase = time.max(0.) / DT;
        let tick = phase.to_bits();
        if self.cached.as_ref().map(|(step, _)| {
            *step
        }) != Some(tick) {
            let previous = self.solver.readback;
            self.surface.advance(gpu, &mut self.solver, phase)?;
            *readback += self.solver.readback - previous;
            let mesh = self.surface.publish(gpu, &self.solver, self.studio.water, phase)?;
            *readback += 4;
            self.cached = Some((tick, mesh));
        }
        let ball = self.studio.scene.node_mut(self.studio.ball);
        let position = if time <= 0. {
            self.solver.approach(time)
        } else {
            self.surface.ball(&self.solver, phase)
        };
        ball.local = DMat4::from_translation(position.as_dvec3());
        let (view, lens) = self.studio.camera(f_number, focus);
        Ok(ResidentSample {
            meshes: vec![self.cached.as_ref().unwrap().1.clone()],
            volume: None,
            sample: SceneSample {
                scene: self.studio.scene.clone(),
                view,
                lens: Some(lens),
                lighting: self.studio.lighting()?,
                volume: None,
            },
        })
    }
}

/// A matched-seed-pair diagnostic on actual moving geometry. Retain the
/// shutter snapshots while swapping the random seed. No simulation or
/// vertex correspondence differences can enter a within-pair measurement.
#[test]
#[ignore = "requires Vulkan ray queries and storage for 29 shutter meshes"]
fn repeated_exposure_on_moving_oak() -> Result<()> {
    use athena_prism::capture::Headless;
    use athena_prism::raytracing::path::{
        PathTracer, ResidentSample, Sampling, SceneSample, Settings, Shutter,
    };
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_caustic_limit(3.)?;
    let mut reference_edges = Vec::new();
    let mut measurements = Vec::new();
    for (filtered, strata) in [(false, 7), (true, 29)] {
        let mut study = LiquidStudy::new(&gpu, "flip", Capillary::Cells);
        let shutter = Shutter::from_angle(87. / 48., 48., 270., strata)?;
        tracer.set_filtered_camera(filtered);
        let mut snapshots = Vec::new();
        let mut bytes = 0;
        for i in 0..strata {
            let fraction = (f64::from(i) + 0.5) / f64::from(strata);
            let time = shutter.open_s + fraction * shutter.duration_s;
            snapshots.push(study.sample(&gpu, time, 1.25, None, &mut bytes)?);
        }
        // The captured meshes own immutable vertex buffers. The solver
        // and reconstruction scratch can be released before path tracing.
        drop(study.solver);
        drop(study.surface);
        let mut exposures = Vec::new();
        for seed in [17, 65_554] {
            let settings = Settings {
                seed,
                bounces: 10,
                ..Default::default()
            };
            let mut samples = snapshots.iter();
            tracer.render_resident_exposure([1920, 1080], settings, 203, shutter, |_| {
                let step = samples.next().unwrap();
                Ok(ResidentSample {
                    meshes: step.meshes.clone(),
                    volume: None,
                    sample: SceneSample {
                        scene: step.sample.scene.clone(),
                        view: step.sample.view,
                        lens: step.sample.lens,
                        lighting: study.studio.lighting()?,
                        volume: None,
                    },
                })
            })?;
            assert!(samples.next().is_none());
            let film = tracer.read_film()?;
            if reference_edges.is_empty() {
                let pixels = film.pixels();
                for y in 272..560 {
                    for x in 640..1280 {
                        let i = y * 1920 + x;
                        let edge = [i - 1, i + 1, i - 1920, i + 1920].iter().any(|&j| {
                            (pixels[i].depth - pixels[j].depth).abs() > 0.06
                        });
                        if edge {
                            reference_edges.push(i);
                        }
                    }
                }
                assert!(reference_edges.len() > 200);
            }
            let luminance = Vec3::new(0.2126, 0.7152, 0.0722);
            let mut values = Vec::new();
            for &i in &reference_edges {
                values.push(film.pixels()[i].beauty.dot(luminance));
            }
            exposures.push(values);
        }
        let mut error = 0.;
        let mut absolute = 0.;
        let mut peak = (0f32, 0usize);
        for (k, (&a, &b)) in exposures[0].iter().zip(&exposures[1]).enumerate() {
            let delta = (a - b).abs();
            error += f64::from(delta).powi(2);
            absolute += f64::from(delta);
            if delta > peak.0 {
                peak = (delta, reference_edges[k]);
            }
        }
        let rms = (error / reference_edges.len() as f64).sqrt();
        eprintln!(
            "mean absolute {}, peak {} at ({}, {}), fraction of squared error {}",
            absolute / reference_edges.len() as f64,
            peak.0,
            peak.1 % 1920,
            peak.1 / 1920,
            f64::from(peak.0).powi(2) / error
        );
        eprintln!("frame 87, {} depth-edge pixels, {strata} times, seed RMS {rms}", reference_edges.len());
        measurements.push(rms);
    }
    assert!(measurements[0].is_finite() && measurements[1] < 0.9 * measurements[0]);
    Ok(())
}
