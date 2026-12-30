//! Render a cantilever with time-varying nodal loads. Only the film and
//! end-of-run PCG report come back to the CPU.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec2, Vec3};
use athena_impulse::{
    core::snapshot::Skin,
    fem::{Boundary, Elastic, Element, Model},
};
use athena_prism::{
    Camera, Material, Scene, View,
    capture::Headless,
    geometry::solids,
    raytracing::path::{
        Environment, Lighting, PathTracer, Rectangle, ResidentSample, Sampling, SceneSample, Settings,
        Shutter,
    },
};
use athena::{bead, rt::LiveFem};
use impulse_fields::compute::upload;
use std::path::PathBuf;

struct Beam {
    model: Model,
    boundary: Skin,
    support: Vec<Boundary>,
    forces: Vec<[f32; 4]>,
}

fn beam() -> Result<Beam> {
    const N: usize = 12;
    let mut boundary = Skin::default();
    let mut cells = Vec::new();
    let mut support = Vec::new();
    let mut forces = Vec::new();
    for i in 0..=N {
        let x = -0.7 + 1.5 * i as f64 / N as f64;
        for (y, z) in [(-0.12, -0.05), (0.12, -0.05), (0.12, 0.05), (-0.12, 0.05)] {
            if i == 0 {
                support.extend(Boundary::fixed(boundary.points.len()));
            }
            boundary.points.push(DVec3::new(x, y, z));
            let load = if i == N {
                -2.5
            } else {
                0.
            };
            forces.push([0., 0., load, 0.]);
        }
        if i == N {
            continue;
        }
        let j = i * 4;
        cells.push(Element::Hex8([j, j + 4, j + 5, j + 1, j + 3, j + 7, j + 6, j + 2]));
        for k in 0..4 {
            let a = j + k;
            let b = j + (k + 1) % 4;
            boundary.faces.extend([[a, b, b + 4], [a, b + 4, a + 4]]);
        }
    }
    let end = 4 * N;
    boundary.faces.extend([[0, 2, 1], [0, 3, 2], [end, end + 1, end + 2], [end, end + 2, end + 3]]);
    let model = Model::new(
        boundary.points.clone(),
        cells,
        Elastic {
            young: 2e6,
            poisson: 0.25,
            density: 500.,
        },
    )
    .map_err(|e| {
        anyhow::anyhow!("invalid beam {e:?}")
    })?;
    Ok(Beam {
        model,
        boundary,
        support,
        forces,
    })
}

fn lighting() -> Result<Lighting> {
    Ok(Lighting {
        environment: Environment::new([1, 1], vec![[0.32, 0.39, 0.51]])?,
        lights: vec![
            Rectangle {
                center: DVec3::new(-0.4, -0.6, 1.7),
                u: Vec3::X * 1.8,
                v: -Vec3::Y,
                radiance: Vec3::new(9., 8., 7.),
            },
            Rectangle {
                center: DVec3::new(0.2, 1., 0.9),
                u: Vec3::X * 1.9,
                v: -Vec3::Y * 0.5,
                radiance: Vec3::new(4., 7., 12.),
            },
        ],
        ..Default::default()
    })
}

fn main() -> Result<()> {
    let folder = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from("target/live-fem")
        });
    std::fs::create_dir_all(&folder)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let beam = beam()?;
    let mut scene = Scene::default();
    for (center, half, height, color) in [
        (DVec3::new(-0.79, 0., -0.12), Vec2::new(0.11, 0.21), 0.52, [72, 87, 105]),
        (DVec3::new(0., 0., -0.41), Vec2::splat(10.), 0.06, [63, 76, 91]),
    ] {
        let mesh =
            scene.add_mesh(solids::extrude(&solids::rounded_rect(half, 0.025), &[], height, false));
        scene.add("support", Some(mesh), None, DMat4::from_translation(center), Material::paint(color));
    }
    let proxy = scene.add_mesh(bead());
    let node =
        scene.add("cantilever", Some(proxy), None, DMat4::IDENTITY, Material::paint([227, 142, 48]));
    let mut live = LiveFem::new(d, &beam.model, &beam.boundary, &beam.support, 1. / 384., node, 1)?;
    let loaded = upload(d, &beam.forces);
    let free = upload(d, &vec![[0f32; 4]; beam.forces.len()]);
    let mut tracer = PathTracer::new(d, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let view = View::new(Camera {
        target: DVec3::new(-0.05, 0., -0.06),
        radius: 0.9,
        azimuth: -1.2,
        elevation: 0.34,
        zoom: 1.4,
        perspective: true,
    });
    for i in 0..48 {
        let mut encoder = d.create_command_encoder(&Default::default());
        if i > 0 {
            let loads = if i <= 9 {
                &loaded
            } else {
                &free
            };
            for _ in 0..16 {
                live.step(d, &mut encoder, loads, 64)?;
            }
        }
        let mesh = live.sample(d, &mut encoder)?;
        gpu.queue.submit([encoder.finish()]);
        let shutter = Shutter::from_angle(f64::from(i) / 24., 24., 0., 1)?;
        tracer.render_resident_exposure([960, 540], Settings::default(), 32, shutter, |_| {
            Ok(ResidentSample {
                sample: SceneSample {
                    scene: scene.clone(),
                    view,
                    lighting: lighting()?,
                    volume: None,
                    lens: None,
                },
                meshes: vec![mesh.clone()],
                volume: None,
            })
        })?;
        let film = tracer.read_film()?;
        film.write_png(&folder.join(format!("beam-{i:03}.png")), &film.spatial(), view.exposure)?;
    }
    let (report, failures) = live.solver().report(d, &gpu.queue);
    println!("752 steps, {failures} rejected, final PCG {report:?}");
    ensure!(failures == 0 && report.converged, "one or more FEM steps failed");
    Ok(())
}
