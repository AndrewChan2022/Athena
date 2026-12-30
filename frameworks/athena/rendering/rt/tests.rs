use super::*;
use glam::{DMat4, Vec3, Vec4};
use athena_prism::{
    Camera, Material, Scene, View,
    capture::Headless,
    raytracing::path::{
        Lighting, Motion, PathTracer, ResidentSample, Sampling, SceneSample, Settings, Shutter,
    },
};
use impulse_fields::compute::download;

#[test]
#[ignore = "requires Vulkan ray queries"]
fn plume_reduces_and_resets_extinction_without_host_intervention() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let pack = Plume::new(&gpu.device)?;
    let mut cells = vec![[0f32; 4]; CELLS as usize];
    for (smoke, heat, rate) in [(0.5, 0.8, 14.), (0., 0.8, 5.), (0., 0., 0.)] {
        let i = 3 * 4096;
        cells[i] = [smoke, heat, 0., 0.];
        let source = upload(&gpu.device, &cells);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let medium = pack.encode(&gpu.device, &mut encoder, &source)?;
        gpu.queue.submit([encoder.finish()]);
        let data = download::<[f32; 4]>(&gpu.device, &gpu.queue, &medium.buffer, cells.len() + 1);
        assert_eq!(data[cells.len()][0], rate);
        assert_eq!(data[i][3], (22. * smoke + 3. * (heat / 0.64).min(1.)));
        assert_eq!(data[i][0] > 0., heat > 0.);
        assert_eq!(data[0], [0.; 4]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn closed_height_mesh_matches_cpu_corner_order_and_smooth_normals() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let heights = [-0.1, 0.25, 0.0, 0.1, 0.03, -0.14];
    let data = heights.map(|h| [h, 0., 0., 0.]);
    let source = upload(&gpu.device, &data);
    let cpu = crate::geometry::meshing::height_surface([3, 2], &heights, 0.5, -1.)?;
    let reference = crate::scene::snapshot::triangles(&cpu)?;
    let stream = SurfaceStream::water(&gpu.device, [3, 2], 0.5, -1.)?;
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let short = upload(&gpu.device, &data[..5]);
    assert!(stream.encode_deformation(&gpu.device, &mut encoder, &short, NodeId(0), 0).is_err());
    let mesh = stream.encode_deformation(&gpu.device, &mut encoder, &source, NodeId(0), 0)?;
    gpu.queue.submit([encoder.finish()]);
    assert_eq!(mesh.vertices.size(), reference.len() as u64 * 32);
    let corners = download::<[f32; 8]>(&gpu.device, &gpu.queue, &mesh.vertices, reference.len());
    for (expected, corner) in reference.iter().zip(corners) {
        assert_eq!(expected.position, corner[..3]);
        let normal = Vec3::from_slice(&corner[4..7]);
        assert!(normal.abs_diff_eq(Vec3::from(expected.normal), 0.0001));
    }
    Ok(())
}

fn view() -> View {
    View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    })
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn streamed_midpoint_tracks_fixed_slots_and_rejects_rebirth() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut scene = Scene::default();
    let sphere = crate::bead();
    let spray = Spray::new(&gpu.device, 2, 10000)?;
    let mesh = scene.add_mesh(sphere);
    let node = scene.add("drops", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut motion = Motion::default();
    for (frame, epoch) in [(0, 1), (1, 1), (2, 2)] {
        let shutter = Shutter::from_angle(f64::from(frame), 1., 360., 2)?;
        let output =
            tracer.render_resident_exposure([64, 64], Settings::default(), 4, shutter, |t| {
                let x = (t as f32 - 0.5) * 0.25;
                let data = [Vec4::ZERO, Vec4::ZERO, Vec4::new(x, 0., 0., 0.4), Vec4::ZERO];
                let source = upload(&gpu.device, &data);
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                let stream = spray.encode(&gpu.device, &mut encoder, &source, node, epoch)?;
                gpu.queue.submit([encoder.finish()]);
                Ok(ResidentSample {
                    sample: SceneSample {
                        scene: scene.clone(),
                        view: view(),
                        lighting: Lighting::default(),
                        lens: None,
                        volume: None,
                    },
                    volume: None,
                    meshes: vec![stream],
                })
            })?;
        assert_eq!(output.stats.blas_builds, usize::from(frame == 0));
        assert_eq!(output.stats.instances, 2);
        let mut film = tracer.read_film()?;
        motion.update(&mut film);
        let p = film.pixels()[32 * 64 + 32 + frame as usize * 8];
        assert_eq!(p.object, 10001);
        assert_eq!(p.samples, 4);
        assert_eq!(p.motion_valid, frame == 1);
        if frame == 1 {
            assert!((p.motion.x + 8.).abs() < 0.005);
            assert!(p.motion.y.abs() < 0.005);
        }
        for pixel in film.pixels() {
            assert_ne!(pixel.object, 10000);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn compacted_pool_keeps_16384_particle_slots_and_invalidates_recycled_history() -> Result<()> {
    use athena_prism::{Mesh, Vertex};
    use impulse_fields::particles::{Particle, ParticlePool, Step};

    let gpu = pollster::block_on(Headless::open_rt())?;
    let device = &gpu.device;
    let mut tracer = PathTracer::new(device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut scene = Scene::default();
    let mut corners = Vec::new();
    let rim = [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y, Vec3::X];
    for pair in rim.windows(2) {
        for v in [pair[0], pair[1], Vec3::Z, pair[1], pair[0], -Vec3::Z] {
            corners.push(Vertex::new(v, v));
        }
    }
    let prototype = Mesh::new(corners)?;
    let count = 128 * 128;
    let pool = ParticlePool::new(device, count);
    let spray = Spray::new(device, count, 10000)?;
    let mesh = scene.add_mesh(prototype);
    let node = scene.add("pool", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut particles = Vec::new();
    for i in 0..count {
        let x = (i % 128) as f32 - 63.5;
        let z = (i / 128) as f32 - 63.5;
        particles.push(Particle {
            position: [(x + 0.06) / 64., 0., (z + 0.05) / 64.],
            radius: 0.006,
            lifetime: 1.,
            velocity: [0.; 3],
        });
    }
    let reborn = particles[0];
    particles[0].lifetime = 0.001;
    let mut tracker = Motion::default();
    for frame in 0..2 {
        let mut encoder = device.create_command_encoder(&Default::default());
        if frame == 0 {
            pool.emit(device, &mut encoder, &particles);
        } else {
            pool.step(
                device,
                &mut encoder,
                Step {
                    acceleration: [0.; 3],
                    floor: None,
                    ..Default::default()
                },
            );
            pool.emit(device, &mut encoder, &[reborn]);
        }
        let stream = spray.encode_pool(device, &mut encoder, &pool, node, 1)?;
        gpu.queue.submit([encoder.finish()]);
        let shutter = Shutter::from_angle(f64::from(frame), 24., 0., 1)?;
        let output =
            tracer.render_resident_exposure([128, 128], Settings::default(), 1, shutter, |_| {
                Ok(ResidentSample {
                    sample: SceneSample {
                        scene: scene.clone(),
                        view: view(),
                        lighting: Lighting::default(),
                        lens: None,
                        volume: None,
                    },
                    volume: None,
                    meshes: vec![stream.clone()],
                })
            })?;
        assert_eq!(output.stats.triangles, 8 * count as usize);
        assert_eq!(output.stats.instances, count as usize);
        assert_eq!(output.stats.blas_builds, usize::from(frame == 0));
        assert_eq!(stream.vertices.size(), 32 * u64::from(count));
        let mut film = tracer.read_film()?;
        tracker.update(&mut film);
        let mut labels = std::collections::BTreeSet::new();
        for p in film.pixels() {
            assert!(p.object >= 10000 && p.object <= 10000 + count);
            assert!(labels.insert(p.object));
            assert_eq!(p.motion_valid, frame == 1 && p.object != 10000 + count);
        }
        assert_eq!(labels.len(), count as usize);
        assert_eq!(labels.contains(&10000), frame == 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn hex8_boundary_matches_impulse_affine_patch() -> Result<()> {
    use athena_impulse::{
        core::snapshot::Skin,
        fem::{Elastic, Element, Model},
    };
    let points = vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ];
    let model = Model::new(
        points.clone(),
        vec![Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])],
        Elastic {
            young: 1e6,
            poisson: 0.25,
            density: 1000.,
        },
    )
    .unwrap();
    let mut boundary = Skin {
        points,
        ..Default::default()
    };
    for [a, b, c, d] in
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    {
        boundary.faces.extend([[a, b, c], [a, c, d]]);
    }
    let gpu = pollster::block_on(Headless::open_rt())?;
    let stream = SurfaceStream::fem(&gpu.device, &boundary)?;
    for strain in [0.0, 0.002] {
        let mut displacements = Vec::new();
        let mut field = Vec::new();
        for (i, &p) in model.nodes().iter().enumerate() {
            let u = p * DVec3::new(1., -0.25, -0.25) * strain;
            displacements.push(u);
            field.push(u.as_vec3().extend(0.));
            boundary.points[i] = p + u;
        }
        for r in model.response(&displacements).unwrap() {
            assert!((r.stress.x_axis.x - strain * 1e6).abs() < 1e-8);
        }
        let source = upload(&gpu.device, &field);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let mesh = stream.encode_deformation(&gpu.device, &mut encoder, &source, NodeId(0), 1)?;
        gpu.queue.submit([encoder.finish()]);
        let data = download::<[f32; 8]>(&gpu.device, &gpu.queue, &mesh.vertices, 36);
        for (v, actual) in crate::scene::snapshot::triangles(&boundary)?.iter().zip(data) {
            assert!(Vec3::from(v.position).abs_diff_eq(Vec3::from_slice(&actual), 1e-6));
            assert!(Vec3::from(v.normal).abs_diff_eq(Vec3::from_slice(&actual[4..]), 1e-4));
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn live_implicit_hex8_and_tet4_match_cpu_and_drive_motion() -> Result<()> {
    use athena_impulse::{
        core::snapshot::Skin,
        fem::{Boundary, Elastic, Element, Model, State},
        math::Tolerance,
    };
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let dt = 1f32 / 96.;
    let points = vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ];
    let mut skin = Skin {
        points: points.clone(),
        ..Default::default()
    };
    for [a, b, c, d] in
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    {
        skin.faces.extend([[a, b, c], [a, c, d]]);
    }
    let mut fixed = Vec::new();
    for i in [0, 3, 4, 7] {
        fixed.extend(Boundary::fixed(i));
    }
    let mut tets = Vec::new();
    for [a, b] in [[1, 2], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]] {
        tets.push(Element::Tet4([0, a, b, 6]));
    }
    for cells in [tets, vec![Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])]] {
        let model = Model::new(
            points.clone(),
            cells,
            Elastic {
                young: 1e6,
                poisson: 0.27,
                density: 1000.,
            },
        )
        .unwrap();
        let mut cpu = State::rest(&model);
        let mut scene = Scene::default();
        let proxy = scene.add_mesh(crate::bead());
        let node = scene.add(
            "FEM",
            Some(proxy),
            None,
            DMat4::from_translation(-DVec3::splat(0.5)),
            Material::paint([170; 3]),
        );
        let mut live = LiveFem::new(d, &model, &skin, &fixed, dt, node, 1)?;
        let mut tracer = PathTracer::new(d, &gpu.queue, Lighting::default())?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let mut motion = Motion::default();
        let mut max_error = 0f64;
        for tick in 0..12 {
            let mut loads = [DVec3::ZERO; 8];
            if tick < 6 {
                loads[6] = DVec3::new(400., 0., -1500.);
            }
            model.step_implicit(&mut cpu, &loads, &fixed, f64::from(dt), Tolerance::default()).unwrap();
            let force = upload(d, &loads.map(|v| v.as_vec3().extend(0.)));
            let mut encoder = d.create_command_encoder(&Default::default());
            live.step(d, &mut encoder, &force, 20)?;
            let stream = live.sample(d, &mut encoder)?;
            assert_eq!(stream.vertices, live.sample(d, &mut encoder)?.vertices);
            gpu.queue.submit([encoder.finish()]);
            let shutter = Shutter::from_angle(f64::from(tick) * f64::from(dt), 96., 0., 1)?;
            let out =
                tracer.render_resident_exposure([64, 64], Settings::default(), 1, shutter, |_| {
                    Ok(ResidentSample {
                        sample: SceneSample {
                            scene: scene.clone(),
                            view: view(),
                            lighting: Lighting::default(),
                            volume: None,
                            lens: None,
                        },
                        volume: None,
                        meshes: vec![stream.clone()],
                    })
                })?;
            assert_eq!(out.stats.triangles, 12);
            assert_eq!(out.stats.blas_builds, 1);
            let mut film = tracer.read_film()?;
            motion.update(&mut film);
            if tick == 5 {
                assert!(film.pixels().iter().any(|p| { p.motion_valid && p.motion.length() > 0.001 }));
            }
            // Validation only, after the GPU solve and the render are complete.
            let actual = download::<Vec4>(d, &gpu.queue, live.solver().displacement(), 8);
            for (value, expected) in actual.iter().zip(&cpu.displacement) {
                max_error = max_error.max(value.truncate().as_dvec3().distance(*expected));
            }
        }
        let (report, failures) = live.solver().report(d, &gpu.queue);
        println!("{} elements, max displacement error {max_error:e} m, {report:?}", model.cells().len());
        assert!(report.converged && failures == 0);
        assert!(max_error < 2e-6);
        let before = download::<Vec4>(d, &gpu.queue, live.solver().displacement(), 8);
        let mut encoder = d.create_command_encoder(&Default::default());
        let force = upload(d, &[[1e5f32; 4]; 8]);
        live.step(d, &mut encoder, &force, 1)?;
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(live.solver().report(d, &gpu.queue).1, 1);
        assert_eq!(before, download::<Vec4>(d, &gpu.queue, live.solver().displacement(), 8));
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn fine_water_ejects_spray_and_reabsorbs_it_after_impact() -> Result<()> {
    use impulse_fields::{FINE_SIDE, FINE_SPRAY, Field, Fields, RIM_POINTS};

    let gpu = pollster::block_on(Headless::open_rt())?;
    let device = &gpu.device;
    let queue = &gpu.queue;
    let mut fields = Fields::fine_splash(device);
    let crown = Crown::new(device)?;
    let n = FINE_SIDE.pow(2) as usize;
    for (tick, airborne) in [(168, false), (249, true), (440, false)] {
        fields.advance(device, queue, Field::Splash, tick);
        let states = download::<Vec4>(device, queue, fields.current(), n + RIM_POINTS as usize);
        for state in &states {
            assert!(state.is_finite());
        }
        for h in &states[..n] {
            assert!(h.x > -1.5 && h.x < 1.5);
        }
        let spray = download::<[Vec4; 2]>(device, queue, &fields.particles, FINE_SPRAY as usize);
        let mut count = 0;
        for [p, v] in spray {
            assert!(p.is_finite() && v.is_finite());
            if p.w > 0. {
                assert!(p.w < 0.03);
                count += 1;
            }
        }
        println!("fine splash tick {tick} active drops {count}");
        if airborne {
            assert!(count > 1024);
        } else {
            assert_eq!(count, 0);
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        let mesh = crown.encode(device, &mut encoder, fields.current(), NodeId(1))?;
        queue.submit([encoder.finish()]);
        let vertices = 768 * 80 * 6;
        assert_eq!(mesh.vertices.size(), vertices * 32);
        let data = download::<[f32; 8]>(device, queue, &mesh.vertices, vertices as usize);
        let mut top = f32::NEG_INFINITY;
        for v in data {
            assert!(Vec3::from_slice(&v).is_finite());
            let normal = Vec3::from_slice(&v[4..7]);
            assert!(normal.is_normalized());
            top = top.max(v[2]);
        }
        if airborne {
            assert!(top > 0.5);
        } else {
            assert!(top < 0.);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn combustion_bounds_include_empty_brick_halo_and_interpolated_heat() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let device = &gpu.device;
    let flame = Flame::new(device)?;
    let mut cells = vec![[0_f32; 8]; CELLS as usize];
    let cold = upload(device, &cells);
    cells[8][4] = 0.5;
    cells[8][5] = 1.15;
    let lit = upload(device, &cells);
    let end = CELLS as usize;
    for t in [0., 0.5, 1.] {
        let mut encoder = device.create_command_encoder(&Default::default());
        let medium = flame.encode(device, &mut encoder, &cold, &lit, t)?;
        gpu.queue.submit([encoder.finish()]);
        let data = download::<[f32; 4]>(device, &gpu.queue, &medium.buffer, end + 513);
        let bound = data[end][0];
        assert!(bound >= data[8][3]);
        assert!((data[8][3] - 8.45 * t).abs() < 0.00001);
        assert_eq!(data[end + 1][1], bound);
        assert_eq!(data[end + 2][1], bound);
        assert_eq!(data[end + 3][1], 0.);
        assert_eq!(data[8][0] > 0., t > 0.);
        assert_eq!(bound > 0., t > 0.);
    }
    Ok(())
}

// The extra plane holds (sigma_s.rgb, g * sigma_t). A constant slab
// checks the extension independently of the gas-to-optics conversion.
#[test]
#[ignore = "requires Vulkan ray queries"]
fn thermal_slab_attenuation_scattering_and_mis() -> Result<()> {
    use athena_prism::raytracing::path::SampleSequence;
    for sequence in [SampleSequence::Independent, SampleSequence::Halton] {
        check_thermal_slab(sequence)?;
    }
    Ok(())
}

fn check_thermal_slab(sequence: athena_prism::raytracing::path::SampleSequence) -> Result<()> {
    use athena_prism::{geometry::Surface, raytracing::path::Environment};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_sequence(sequence)?;
    let mut measure = |cell: [f32; 4], optical: [f32; 4], mis: bool, white: bool| -> Result<DVec3> {
        let mut scene = Scene::default();
        let mut screen = Surface::default();
        screen.flat([
            Vec3::new(-4., 1.5, -4.),
            Vec3::new(4., 1.5, -4.),
            Vec3::new(4., 1.5, 4.),
            Vec3::new(-4., 1.5, 4.),
        ]);
        let mesh = scene.add_mesh(screen.finish());
        let material = Material {
            unlit: white,
            ..Material::paint([255; 3])
        };
        scene.add("screen", Some(mesh), None, DMat4::IDENTITY, material);
        let mut lighting = Lighting::default();
        if white {
            lighting.environment = Environment::new([1, 1], vec![[1.; 3]])?;
        }
        let sigma = cell[3].max(0.01);
        // A linear extinction ramp in the pure absorption case crosses
        // two sample centres. Its integrated thickness is exactly one.
        let ramp = cell == [0., 0., 0., 1.] && optical == [0.; 4];
        let mut data = vec![cell];
        let mut rate = sigma;
        if ramp {
            data[0][3] = 0.2;
            data.push([0., 0., 0., 1.8]);
            rate = 1.8;
        }
        let n = data.len();
        data.push([rate, 0., 0., 0.]);
        data.push([cell[0], rate, 0., 0.]);
        data.extend(std::iter::repeat_n(optical, n));
        data.push([2., 0.5, 2., 1.4]);
        let buffer = upload(&gpu.device, &data);
        let shutter = Shutter::from_angle(0., 24., 0., 1)?;
        let settings = Settings {
            bounces: 16,
            mis,
            ..Default::default()
        };
        tracer.render_resident_exposure([48, 48], settings, 128, shutter, |_| {
            Ok(ResidentSample {
                sample: SceneSample {
                    scene: scene.clone(),
                    view: view(),
                    lighting: lighting.clone(),
                    lens: None,
                    volume: None,
                },
                volume: Some(ResidentVolume {
                    min: DVec3::new(-2., -0.5, -2.),
                    max: DVec3::new(2., 0.5, 2.),
                    size: [1, n as u32, 1],
                    albedo: [0.; 3],
                    buffer: buffer.clone(),
                }),
                meshes: Vec::new(),
            })
        })?;
        let mut total = DVec3::ZERO;
        for pixel in tracer.read_linear()? {
            total += DVec3::from_array(pixel.map(f64::from));
        }
        Ok(total / (48. * 48.))
    };
    // Exercise near-vacuum, the oversampling transition, and optically
    // thick absorption with a visible surface beyond the grid.
    for depth in [0_f32, 0.009, 0.044, 0.08, 3.5] {
        let measured = measure([0., 0., 0., depth], [0.; 4], true, true)?;
        let expected = DVec3::splat((-f64::from(depth)).exp());
        println!("thermal transmission {sequence:?} depth {depth} measured {measured}");
        assert!((measured - expected).abs().max_element() < 0.005);
    }
    let ramp = measure([0., 0., 0., 1.], [0.; 4], true, true)?;
    println!("thermal ramp {sequence:?} {ramp}");
    assert!((ramp - DVec3::splat((-1_f64).exp())).abs().max_element() < 0.008);
    let attenuated = measure([1., 0., 0., 1.], [0.; 4], true, true)?;
    let expected = DVec3::new(1., (-1_f64).exp(), (-1_f64).exp());
    println!("thermal slab {attenuated} expected {expected}");
    assert!((attenuated - expected).abs().max_element() < 0.008);
    let thin = measure([0., 0., 0., 0.025], [0.025, 0.025, 0.025, 0.01], true, true)?;
    println!("thermal thin furnace {sequence:?} {thin}");
    assert!((thin - DVec3::ONE).abs().max_element() < 0.006);
    let scattering = measure([0., 0., 0., 0.6], [0.6, 0.6, 0.6, 0.27], true, true)?;
    println!("thermal furnace {scattering}");
    assert!((scattering - DVec3::ONE).abs().max_element() < 0.012);
    let emitter = [1., 0.4, 0.1, 0.7];
    let smoke = [0.4, 0.4, 0.4, 0.21];
    let guided = measure(emitter, smoke, true, false)?;
    let ordinary = measure(emitter, smoke, false, false)?;
    println!("thermal MIS {guided} continuation {ordinary}");
    assert!(ordinary.x > 0.8);
    assert!((guided - ordinary).abs().max_element() < 0.016);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn thermal_optics_follow_soot_temperature_and_oxygen() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let flame = Flame::thermal(&gpu.device)?;
    let mut cells = vec![[0_f32; 8]; CELLS as usize];
    let empty = upload(&gpu.device, &cells);
    // Adjacent hot, warm and cold parcels, then clean and oxygen-starved gas.
    for (index, scalar) in [
        (8, [0.05, 1.16, 0., 0.]),
        (9, [0.05, 0.93, 0., 0.]),
        (10, [0.05, 0., 0., 0.]),
        (11, [0., 0.64, 0.3, 0.2]),
        (12, [0., 0.64, 0.3, 1.]),
    ] {
        for i in (index - 8) * 4 + 4..(index - 8) * 4 + 7 {
            cells[i][4..8].copy_from_slice(&scalar);
        }
    }
    let lit = upload(&gpu.device, &cells);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    let hot = flame.encode(&gpu.device, &mut encoder, &empty, &lit, 1.)?;
    let cold = flame.encode(&gpu.device, &mut encoder, &empty, &lit, 0.)?;
    gpu.queue.submit([encoder.finish()]);
    let n = hot.size.iter().product::<u32>() as usize;
    let first = n + 1 + n / 512;
    let size = first + n + 1;
    let data = download::<[f32; 4]>(&gpu.device, &gpu.queue, &hot.buffer, size);
    let [bright, warm, soot, blue, starved] = [10, 18, 26, 34, 42];
    assert!(data[bright][0] > data[warm][0] && data[warm][0] > 0.);
    assert!(data[bright][2] / data[bright][0] > data[warm][2] / data[warm][0]);
    assert_eq!(data[soot][0], 0.);
    assert!(data[blue][2] > data[blue][0]);
    assert_eq!(data[starved], [0.; 4]);
    for i in bright..=starved {
        let scatter = data[first + i];
        for channel in scatter {
            assert!(channel >= 0. && channel <= data[i][3]);
        }
    }
    assert!(data[first + soot][2] / data[soot][3] > data[first + bright][2] / data[bright][3]);
    assert!(data[n + 1][0] >= data[8][0]);
    assert!(data[n + 2][1] >= data[bright][3]);
    assert!(data[n][0] >= data[n + 2][1]);
    let bounds = data[size - 1];
    assert!(bounds[0] > 0.1 && bounds[0] < 0.29 && bounds[3] > 0.);
    let reset = download::<[f32; 4]>(&gpu.device, &gpu.queue, &cold.buffer, size);
    assert_eq!(reset[n][0], 0.);
    assert_eq!(reset[size - 1][3], 0.);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn smoke_material_coordinates_follow_flow_and_replay() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut flame = Flame::thermal(&gpu.device)?;
    // A uniform aerosol with a known one-optical-voxel displacement per tick.
    let gas = upload(&gpu.device, &vec![[1.2_f32, 0., 0., 0., 0.03, 0., 0., 0.]; CELLS as usize]);
    let mut profile = |start: u32, end: u32| -> Result<Vec<f32>> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        for tick in start..end {
            flame.advance_smoke(&gpu.device, &mut encoder, &gas, tick)?;
        }
        let sample = flame.encode(&gpu.device, &mut encoder, &gas, &gas, 1.)?;
        gpu.queue.submit([encoder.finish()]);
        let values = download::<[f32; 4]>(&gpu.device, &gpu.queue, &sample.buffer, 128 * 128 * 64);
        let mut row = Vec::new();
        for cell in &values[128 * 128 * 63..128 * 128 * 64] {
            assert_eq!(cell[0], 0.);
            assert!(cell[3] > 0. && cell[3] <= 0.03 * 32. * 1.85 * 1.96);
            row.push(cell[3]);
        }
        Ok(row)
    };
    let first = profile(0, 47)?;
    let next = profile(47, 48)?;
    assert_eq!(first, profile(0, 47)?);
    let mut moving = 0.;
    let mut fixed = 0.;
    for y in 1..127 {
        for x in 60..125 {
            let i = x + 128 * y;
            moving += (first[i] - next[i + 1]).abs();
            fixed += (first[i] - next[i]).abs();
        }
    }
    println!("smoke displacement residual {moving} vs fixed {fixed}");
    assert!(fixed > 1. && moving < 0.1 * fixed);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn native_gas_preserves_a_single_voxel_above_the_legacy_grid() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let flame = Flame::resolved(&gpu.device)?;
    let count = 128_usize.pow(3);
    let mut cells = vec![[0_f32; 8]; count];
    let index = count - 130;
    cells[index][4] = 0.5;
    let gas = upload(&gpu.device, &cells);
    let small = upload(&gpu.device, &vec![[0_f32; 8]; CELLS as usize]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    assert!(flame.encode(&gpu.device, &mut encoder, &small, &gas, 0.5).is_err());
    assert!(flame.encode(&gpu.device, &mut encoder, &gas, &small, 0.5).is_err());
    let sample = flame.encode(&gpu.device, &mut encoder, &gas, &gas, 0.5)?;
    gpu.queue.submit([encoder.finish()]);
    let values = download::<[f32; 4]>(&gpu.device, &gpu.queue, &sample.buffer, count);
    assert_eq!(sample.size, [128; 3]);
    for (i, voxel) in values.iter().enumerate() {
        assert_eq!(voxel[3] > 0., i == index);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn blue_emission_requires_reaction_during_shutter() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let flame = Flame::thermal(&gpu.device)?;
    // Hold the gas composition fixed. Only the emissive reaction changes.
    let mut cells = vec![[0_f32; 8]; CELLS as usize];
    for c in &mut cells[..8] {
        c[4..8].copy_from_slice(&[0., 0.76, 0.32, 0.24]);
    }
    let gas = upload(&gpu.device, &cells);
    let rates = upload(&gpu.device, &vec![[2_f32, 0.]; CELLS as usize]);
    let blue = |fraction: f32| -> Result<f32> {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let sample =
            flame.encode_with_reaction(&gpu.device, &mut encoder, &gas, &gas, fraction, Some(&rates))?;
        gpu.queue.submit([encoder.finish()]);
        let values = download::<[f32; 4]>(&gpu.device, &gpu.queue, &sample.buffer, 1);
        Ok(values[0][2])
    };
    let start = blue(0.)?;
    let middle = blue(0.5)?;
    assert!(start > middle && middle > 0.);
    assert_eq!(blue(1.)?, 0.);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn fine_aerosol_advects_without_inventing_heat_or_cold_wick_smoke() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut flame = Flame::thermal(&gpu.device)?;
    // One fine voxel in X per step. Use a lit pilot to isolate advection
    // from the wake modes. Shut off the source immediately after one tick.
    let gas = upload(&gpu.device, &vec![[1.2_f32, 0., 0., 0., 0., 0., 0., 0.]; CELLS as usize]);
    let mut sample = |tick: u32, vent: f32| -> Result<Vec<[f32; 4]>> {
        let mut state = [[0_f32; 4]; 6];
        state[0][1] = 1.;
        state[2][3] = vent;
        let wick = upload(&gpu.device, &state);
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        flame.advance_aerosol(&gpu.device, &mut encoder, &gas, &wick, [0.8, 0.8, 0.1375], tick)?;
        let sample = flame.encode(&gpu.device, &mut encoder, &gas, &gas, 1.)?;
        gpu.queue.submit([encoder.finish()]);
        let values = download::<[f32; 4]>(&gpu.device, &gpu.queue, &sample.buffer, 6 * 128 * 128);
        Ok(values[5 * 128 * 128 + 64 * 128..][..128].to_vec())
    };
    let seeded = sample(0, 1.)?;
    let moved = sample(1, 0.)?;
    assert!(seeded[64][3] > 0. && moved[65][3] > 0.);
    for i in 1..128 {
        let actual = moved[i];
        assert_eq!(&actual[..3], &[0.; 3]);
        assert!(actual[3].is_finite() && actual[3] >= 0.);
        let expected = seeded[i - 1][3] * (-0.87_f32 / 96.).exp();
        assert!((actual[3] - expected).abs() < 0.0001);
    }
    assert_eq!(sample(0, 0.)?, vec![[0.; 4]; 128]);
    Ok(())
}
