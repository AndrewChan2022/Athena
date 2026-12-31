#![cfg(feature = "rt")]
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, Scene, View,
    capture::Headless,
    geometry::Surface,
    raytracing::path::{Bsdf, Environment, Lens, Lighting, PathTracer, Settings, Shutter, Volume},
};

fn view() -> View {
    View::new(Camera {
        target: DVec3::ZERO,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        perspective: false,
        zoom: 1.,
        radius: 1.,
    })
}

fn plane(geometry: &mut Surface, y: f32, right: f32, forward: bool) {
    let mut corners = [
        Vec3::new(-4., y, -4.),
        Vec3::new(right, y, -4.),
        Vec3::new(right, y, 4.),
        Vec3::new(-4., y, 4.),
    ];
    if !forward {
        corners.reverse();
    }
    geometry.flat(corners);
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn nested_absorption_restores_parent() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    for (half, sigma) in [(1., [0.6, 0., 0.25]), (0.5, [0., 0.8, 0.25])] {
        let mut geometry = Surface::default();
        plane(&mut geometry, -half, 4., true);
        plane(&mut geometry, half, 4., false);
        let mesh = scene.add_mesh(geometry.finish());
        let id = scene.add("slab", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
        lighting.materials.insert(
            id,
            Bsdf::Medium {
                ior: 1.,
                absorption: sigma,
            },
        );
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.render(&scene, &view(), [64, 64], Settings::default(), 32)?;
    let mut sum = DVec3::ZERO;
    for value in tracer.read_linear()? {
        sum += Vec3::from(value).as_dvec3();
    }
    let mean = sum / 4096.;
    let expected = DVec3::new(-0.6, -0.8, -0.5).exp();
    println!("Nested slab {mean}, reference {expected}");
    assert!((mean - expected).abs().max_element() < 0.005);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn nested_glass_water_transmission() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut lighting = Lighting::default();
    for (half, ior) in [(1., 1.5), (0.5, 1.333)] {
        let mut geometry = Surface::default();
        plane(&mut geometry, -half, 4., true);
        plane(&mut geometry, half, 4., false);
        let mesh = scene.add_mesh(geometry.finish());
        let id = scene.add("slab", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
        lighting.materials.insert(
            id,
            Bsdf::Glass {
                ior,
            },
        );
    }
    white_screen(&mut scene);
    // Exactly four events permit direct transmission but exclude round trips.
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let settings = Settings {
        bounces: 4,
        ..Default::default()
    };
    tracer.render(&scene, &view(), [64, 64], settings, 64)?;
    let mut sum = 0.;
    for value in tracer.read_linear()? {
        sum += f64::from(value[0]);
    }
    let mean = sum / 4096.;
    let transmit = |a: f64, b: f64| 1. - ((a - b) / (a + b)).powi(2);
    let expected = (transmit(1., 1.5) * transmit(1.5, 1.333)).powi(2);
    println!("Glass and water transmission {mean}, reference {expected}");
    assert!((mean - expected).abs() < 0.005);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn focus_and_time_integration() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 0., true);
    let mesh = scene.add_mesh(geometry.finish());
    let white = Material {
        unlit: true,
        ..Material::paint([255; 3])
    };
    let id = scene.add("edge", Some(mesh), None, DMat4::IDENTITY, white);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    let settings = Settings::default();
    let size = [128, 128];
    let mut lens = Lens {
        focal_mm: 60.,
        sensor_height_mm: 24.,
        f_number: 1.,
        focus_m: 3.6,
    };
    tracer.set_lens(Some(lens))?;
    tracer.render(&scene, &view(), size, settings, 64)?;
    let sharp = tracer.read_linear()?;
    let i = 64 * 128 + 65;
    assert_eq!(sharp[i][0], 0.);
    lens.focus_m = 1.;
    tracer.set_lens(Some(lens))?;
    assert_eq!(tracer.samples(), 0);
    tracer.render(&scene, &view(), size, settings, 256)?;
    let blurred = tracer.read_linear()?[i][0];
    println!("Defocused edge {blurred}");
    assert!((0.15..0.6).contains(&blurred));
    tracer.set_lens(None)?;
    let shutter = Shutter::from_angle(0., 1., 180., 8)?;
    let frame = tracer.render_shutter(size, settings, 32, shutter, |time| {
        scene.node_mut(id).local = DMat4::from_translation(DVec3::X * (time - 0.25));
        Ok((scene.clone(), view()))
    })?;
    assert_eq!(frame.stats.blas_builds, 0);
    assert_eq!(frame.stats.tlas_builds, 8);
    let motion = tracer.read_linear()?;
    assert_eq!(motion[i][0], 0.5);
    assert_eq!(motion[i - 35][0], 1.);
    assert_eq!(motion[i + 35][0], 0.);
    let failed = tracer.render_shutter(size, settings, 32, shutter, |t| {
        anyhow::ensure!(t < 0.2, "missing simulation data");
        Ok((scene.clone(), view()))
    });
    assert!(failed.is_err());
    assert_eq!(tracer.read_linear()?, motion);
    tracer.accumulate(&scene, &view(), size, settings, 1)?;
    assert_eq!(tracer.samples(), 1);
    Ok(())
}

fn white_screen(scene: &mut Scene) {
    let mut screen = Surface::default();
    plane(&mut screen, 1.5, 4., true);
    let screen = scene.add_mesh(screen.finish());
    let white = Material {
        unlit: true,
        ..Material::paint([255; 3])
    };
    scene.add("screen", Some(screen), None, DMat4::IDENTITY, white);
}

fn measure(tracer: &mut PathTracer, scene: &Scene) -> Result<DVec3> {
    let settings = Settings {
        bounces: 16,
        ..Default::default()
    };
    tracer.render(scene, &view(), [64, 64], settings, 128)?;
    let mut sum = DVec3::ZERO;
    for v in tracer.read_linear()? {
        sum += Vec3::from(v).as_dvec3();
    }
    Ok(sum / 4096.)
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn thin_film_matches_airy_transmission() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let id = scene.add("film", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    white_screen(&mut scene);
    for thickness in [0., 100., 380.] {
        let mut lighting = Lighting::default();
        lighting.materials.insert(
            id,
            Bsdf::ThinFilm {
                ior: 1.33,
                thickness_nm: thickness,
                variation_nm: 0.,
            },
        );
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        let observed = measure(&mut tracer, &scene)?;
        let r = (0.33_f64 / 2.33).powi(2);
        let expected = DVec3::new(650., 530., 460.).map(|lambda| {
            let delta = std::f64::consts::TAU * 1.33 * f64::from(thickness) / lambda;
            1. / (1. + 4. * r * delta.sin().powi(2) / (1. - r).powi(2))
        });
        println!("Film {thickness} nm {observed}, reference {expected}");
        assert!((observed - expected).abs().max_element() < 0.004);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn resident_smoke_splits_ballistic_and_scattered_light() -> Result<()> {
    use athena_prism::raytracing::path::{
        Rectangle, ResidentSample, ResidentVolume, SampleSequence, Sampling, SceneSample,
    };
    use wgpu::util::DeviceExt;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    scene.add(
        "off camera",
        Some(mesh),
        None,
        DMat4::from_translation(DVec3::X * 20.),
        Material::paint([255; 3]),
    );
    // Half of the camera rays terminate on a white panel and the rest
    // see white sky. Both light strategies must use complementary MIS.
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        lights: vec![Rectangle {
            center: DVec3::new(-2., 1.5, 0.),
            u: Vec3::X * 4.,
            v: Vec3::Z * 4.,
            radiance: Vec3::ONE,
        }],
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting.clone())?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let rate = 0.16_f32;
    for scattering in [0., rate] {
        let cells = [
            [0., 0., 0., rate],
            [rate, 0., 0., 0.],
            [0., rate, 0., 0.],
            [scattering, scattering, scattering, rate * 0.68],
            [0.; 4],
        ];
        let buffer = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("homogeneous resident smoke"),
            contents: bytemuck::cast_slice(&cells),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let samples = if scattering == 0. {
            1
        } else {
            128
        };
        tracer.render_resident_exposure(
            [48, 48],
            Settings::default(),
            samples,
            Shutter::from_angle(0., 24., 0., 1)?,
            |_| {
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
                        size: [1; 3],
                        buffer: buffer.clone(),
                        albedo: [0.; 3],
                    }),
                    meshes: Vec::new(),
                })
            },
        )?;
        let pixels = tracer.read_linear()?;
        let mut total = 0.;
        for pixel in &pixels {
            if scattering == 0. {
                assert!((pixel[0] - (-rate).exp()).abs() < 2e-5, "{pixel:?}");
            }
            total += f64::from(pixel[0]);
        }
        let mean = total / pixels.len() as f64;
        println!("Scattering {scattering} mean {mean}");
        if scattering > 0. {
            assert!((mean - 1.).abs() < 0.004);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn volume_transmission_emission_and_scattering() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    white_screen(&mut scene);
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let slab = |cell, albedo| Volume {
        min: DVec3::new(-2., -0.5, -2.),
        max: DVec3::new(2., 0.5, 2.),
        size: [1; 3],
        cells: vec![cell],
        albedo: [albedo; 3],
    };
    for (cell, albedo, expected) in [
        ([0., 0., 0., 0.7], 0., DVec3::splat((-0.7_f64).exp())),
        ([0.5, 0.1, 0., 0.], 0., DVec3::new(1.5, 1.1, 1.)),
        ([1., 0., 0., 1.], 0., DVec3::new(1., (-1_f64).exp(), (-1_f64).exp())),
        ([0., 0., 0., 0.6], 1., DVec3::ONE),
    ] {
        tracer.set_volume(Some(slab(cell, albedo)))?;
        assert_eq!(tracer.samples(), 0);
        let observed = measure(&mut tracer, &scene)?;
        println!("Slab {observed}, reference {expected}");
        assert!((observed - expected).abs().max_element() < 0.006);
    }
    for g in [0.6, -0.5] {
        tracer.set_volume_anisotropy(g)?;
        let white = measure(&mut tracer, &scene)?;
        println!("White furnace at g={g} {white}");
        assert!((white - DVec3::ONE).abs().max_element() < 0.008);
    }
    assert!(tracer.set_volume_anisotropy(1.).is_err());
    assert!(tracer.set_volume_anisotropy(f32::NAN).is_err());
    tracer.set_volume_anisotropy(0.)?;
    // A sheet at an 8³ boundary has half a voxel of support in the
    // preceding empty brick. Optical depth = 32 * (1 / 32).
    let mut sparse = slab([0.; 4], 0.);
    sparse.size = [16, 32, 16];
    sparse.cells = vec![[0.; 4]; 16 * 32 * 16];
    for z in 0..16 {
        for x in 0..16 {
            sparse.cells[x + 16 * (8 + 32 * z)] = [32., 0., 0., 32.];
        }
    }
    tracer.set_volume(Some(sparse))?;
    let measured = measure(&mut tracer, &scene)?;
    println!("Sparse boundary {measured}");
    let reference = DVec3::new(1., (-1_f64).exp(), (-1_f64).exp());
    assert!((measured - reference).abs().max_element() < 0.005);
    // Two layers with linearly interpolated extinction. Clamped boundary
    // cells give a total optical depth of one along the vertical camera ray.
    let mut layers = slab([0.; 4], 0.);
    layers.size = [1, 2, 1];
    layers.cells.push([0., 0., 0., 2.]);
    tracer.set_volume(Some(layers))?;
    let observed = measure(&mut tracer, &scene)?;
    assert!((observed - DVec3::splat((-1_f64).exp())).abs().max_element() < 0.004);
    let mut hidden = slab([4., 1., 0., 1.], 0.);
    hidden.min.y += 3.;
    hidden.max.y += 3.;
    tracer.set_volume(Some(hidden))?;
    assert_eq!(measure(&mut tracer, &scene)?, DVec3::ONE);
    assert!(tracer.set_volume(Some(slab([0., 0., 0., -1.], 0.))).is_err());
    assert_eq!(tracer.samples(), 128);
    tracer.set_volume(None)?;
    assert_eq!(measure(&mut tracer, &scene)?, DVec3::ONE);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn rough_glass_preserves_index_match_and_spreads_a_transmitted_edge() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut slab = Surface::default();
    plane(&mut slab, -0.25, 4., true);
    plane(&mut slab, 0.25, 4., false);
    let mesh = scene.add_mesh(slab.finish());
    let node = scene.add("pane", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let mut card = Surface::default();
    plane(&mut card, 1.5, 0., true);
    let screen = scene.add_mesh(card.finish());
    let white = Material {
        unlit: true,
        ..Material::paint([255; 3])
    };
    scene.add("half screen", Some(screen), None, DMat4::IDENTITY, white);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    let settings = Settings {
        bounces: 2,
        ..Default::default()
    };
    let matched = Bsdf::RoughGlass {
        ior: 1.,
        absorption: [0.8, 0., 0.4],
    };
    tracer.set_materials([(node, matched)].into())?;
    tracer.render(&scene, &view(), [64, 64], settings, 8)?;
    let lit = Vec3::from(tracer.read_linear()?[32 * 64 + 16]);
    assert!(lit.abs_diff_eq(Vec3::new(-0.4, 0., -0.2).exp(), 0.001));
    let glass = Bsdf::RoughGlass {
        ior: 1.5,
        absorption: [0.; 3],
    };
    tracer.set_materials([(node, glass)].into())?;
    let mut contrast = Vec::new();
    for roughness in [0.04, 0.55] {
        scene.node_mut(node).material.roughness = roughness;
        tracer.render(&scene, &view(), [64, 64], settings, 256)?;
        let pixels = tracer.read_linear()?;
        let mut left = 0.;
        let mut right = 0.;
        for y in 8..56 {
            left += pixels[y * 64 + 28][0] / 48.;
            right += pixels[y * 64 + 35][0] / 48.;
        }
        println!("roughness {roughness}: lit {left}, dark {right}");
        assert!(left.is_finite() && right.is_finite());
        contrast.push(left - right);
    }
    assert!((contrast[0] - 0.96_f32.powi(2)).abs() < 0.02);
    assert!(contrast[1] > 0.05 && contrast[1] < contrast[0] * 0.8);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn studio_film_matches_gaussian_thickness_integral() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let id = scene.add("sheet", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    white_screen(&mut scene);
    // Test the coating independently of environment interpolation and echoes.
    let lighting = Lighting {
        environment: Environment::default().film_variance(),
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    // Transmission at normal incidence. The reference uses 12,001 uniformly
    // spaced thicknesses over +/-6 sigma, Gaussian weights and the D65 table.
    for (thickness, expected) in [
        (45., [0.974802, 0.966406, 0.954431]),
        (100., [0.928745, 0.925616, 0.933511]),
        (380., [0.926874, 0.981882, 0.961382]),
        (635., [0.971616, 0.972964, 0.955869]),
    ] {
        let film = Bsdf::SpectralFilm {
            ior: 1.333,
            size: [4, 2],
            thickness_nm: vec![thickness; 8].into(),
        };
        tracer.set_materials([(id, film)].into())?;
        let mean = measure(&mut tracer, &scene)?;
        let error = (mean - DVec3::from(expected)).abs().max_element();
        println!("Studio film {thickness} nm {mean}, error {error}");
        assert!(error < 0.003);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn studio_film_resolves_grazing_resonance() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    // Light the straight-through direction (+Y) within 5.625 degrees.
    // The reflected ray is 11.48 degrees away and sees black.
    let mut sky = vec![[0.; 3]; 64];
    sky[15] = [1.; 3];
    sky[16] = [1.; 3];
    let mut lighting = Lighting {
        environment: Environment::new([64, 1], sky)?.film_variance(),
        ..Default::default()
    };
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let transform = DMat4::from_rotation_z(0.1_f64.acos());
    let id = scene.add("sheet", Some(mesh), None, transform, Material::paint([255; 3]));
    let film = Bsdf::SpectralFilm {
        ior: 1.333,
        size: [4, 2],
        thickness_nm: vec![340.; 8].into(),
    };
    lighting.materials.insert(id, film);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.render(&scene, &view(), [64, 64], Settings::default(), 512)?;
    let pixels = tracer.read_linear()?;
    let mut sum = DVec3::ZERO;
    for row in pixels.chunks_exact(64) {
        for &pixel in &row[30..34] {
            sum += Vec3::from(pixel).as_dvec3();
        }
    }
    // D65 transmission at cosine 0.1, averaged over 54.4 nm RMS.
    let reference = DVec3::new(0.554202, 0.433571, 0.220705);
    let mean = sum / 256.;
    println!("Grazing studio film {mean}");
    assert!((mean - reference).abs().max_element() < 0.006);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn shutter_reuses_only_identical_skies_and_restores_film_options() -> Result<()> {
    use athena_prism::raytracing::path::SceneSample;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    let warm = Environment::new([8, 4], vec![[1., 0.5, 0.]; 32])?.film_variance();
    let cool = Environment::new([8, 4], vec![[0., 0.5, 1.]; 32])?.film_variance();
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let id = scene.add("sheet", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    let film = Bsdf::SpectralFilm {
        ior: 1.333,
        size: [4, 2],
        thickness_nm: vec![380.; 8].into(),
    };
    tracer.set_materials([(id, film)].into())?;
    let shutter = Shutter::from_angle(0., 1., 360., 4)?;
    tracer.render_exposure([64, 64], Settings::default(), 32, shutter, |time| {
        let environment = if time < 0.5 {
            warm.clone()
        } else {
            cool.clone()
        };
        Ok(SceneSample {
            scene: scene.clone(),
            view: view(),
            lighting: Lighting {
                environment,
                materials: [(id, Bsdf::SpectralFilm {
                    ior: 1.333,
                    size: [4, 2],
                    thickness_nm: vec![0.; 8].into(),
                })].into(),
                ..Default::default()
            },
            lens: None,
            volume: None,
        })
    })?;
    for rgb in tracer.read_linear()? {
        assert!((Vec3::from(rgb) - Vec3::splat(0.5)).abs().max_element() < 1e-5);
    }
    white_screen(&mut scene);
    let coherent = measure(&mut tracer, &scene)?;
    let reference = DVec3::new(0.917057, 0.989405, 0.961068);
    assert!((coherent - reference).abs().max_element() < 0.004);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn panel_portal_preserves_full_emitter_support() -> Result<()> {
    use athena_prism::raytracing::path::Rectangle;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let wall = scene.add("receiver", Some(mesh), None, DMat4::IDENTITY, Material::paint([77; 3]));
    let mut reference = DVec3::ZERO;
    for guided in [false, true] {
        let mut lighting = Lighting {
            lights: vec![Rectangle {
                center: DVec3::new(0., -5., 0.),
                u: Vec3::X * 7.,
                v: -Vec3::Z * 7.,
                radiance: Vec3::splat(3.),
            }],
            ..Default::default()
        };
        lighting.materials.insert(wall, Bsdf::Lambert);
        if guided {
            // An intentionally undersized and offset guide. The uniform
            // part of the mixture must keep the rest of the light reachable.
            lighting.environment = Environment::default().panel_portal(
                DVec3::new(1.4, -3.9, 0.),
                Vec3::X * 3.5,
                -Vec3::Z * 2.7,
            );
        }
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        let mean = measure(&mut tracer, &scene)?;
        if guided {
            println!("Panel portal relative radiance {}", mean / reference);
            assert!((mean / reference - DVec3::ONE).abs().max_element() < 0.012);
        } else {
            assert!(mean.min_element() > 0.03);
            reference = mean;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn spectral_sheets_transmit_panel_light_once() -> Result<()> {
    use athena_prism::raytracing::path::Rectangle;
    let gpu = pollster::block_on(Headless::open_rt())?;
    // Both sheets are behind the camera, between the receiver and panel.
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let wall = scene.add("receiver", Some(mesh), None, DMat4::IDENTITY, Material::paint([77; 3]));
    let mut lighting = Lighting {
        environment: Environment::default().film_shadows(),
        lights: vec![Rectangle {
            center: DVec3::new(0., -5., 0.),
            u: Vec3::X * 7.,
            v: -Vec3::Z * 7.,
            radiance: Vec3::splat(3.),
        }],
        ..Default::default()
    };
    lighting.materials.insert(wall, Bsdf::Lambert);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let clear = measure(&mut tracer, &scene)?;
    assert!(clear.min_element() > 0.03);
    let mut sheets = Vec::new();
    for y in [-4., -4.5] {
        let pose = DMat4::from_translation(DVec3::Y * y);
        sheets.push(scene.add("sheet", Some(mesh), None, pose, Material::paint([255; 3])));
    }
    let opaque = measure(&mut tracer, &scene)?;
    assert!(opaque.max_element() < 1e-5);
    for thickness in [0., 100.] {
        let mut materials = std::collections::BTreeMap::from([(wall, Bsdf::Lambert)]);
        for &sheet in &sheets {
            materials.insert(sheet, Bsdf::SpectralFilm {
                ior: 1.333,
                size: [4, 2],
                thickness_nm: vec![thickness; 8].into(),
            });
        }
        tracer.set_materials(materials)?;
        let ratio = measure(&mut tracer, &scene)? / clear;
        println!("Two sheets {thickness} nm, relative panel lighting {ratio}");
        if thickness == 0. {
            assert!((ratio - DVec3::ONE).abs().max_element() < 0.01);
        } else {
            assert!(ratio.min_element() > 0.78 && ratio.max_element() < 0.94);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn four_studio_sheets_preserve_energy_and_stratification() -> Result<()> {
    use athena_prism::raytracing::path::SampleSequence;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut lighting = Lighting {
        environment: Environment::new([8, 4], vec![[1.; 3]; 32])?
            .diffuse_film_echoes()
            .film_variance(),
        ..Default::default()
    };
    for (index, thickness) in [240., 315., 175., 410.].into_iter().enumerate() {
        let mut geometry = Surface::default();
        plane(&mut geometry, -0.3 + 0.2 * index as f32, 4., index % 2 == 0);
        let mesh = scene.add_mesh(geometry.finish());
        let id = scene.add("sheet", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
        let film = Bsdf::SpectralFilm {
            ior: 1.333,
            size: [4, 2],
            thickness_nm: vec![thickness; 8].into(),
        };
        lighting.materials.insert(id, film);
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    let mean = measure(&mut tracer, &scene)?;
    let mut squared = DVec3::ZERO;
    for rgb in tracer.read_linear()? {
        let residual = Vec3::from(rgb).as_dvec3() - mean;
        squared += residual * residual;
    }
    let rms = (squared.max_element() / 4096.).sqrt();
    println!("Four sheets {mean}, peak channel RMS {rms}");
    assert!((mean - DVec3::ONE).abs().max_element() < 0.005);
    assert!(rms < 0.035);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn film_footprint_preserves_energy_and_exposure_counts() -> Result<()> {
    use athena_prism::raytracing::path::{SampleSequence, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let color = [0.34, 0.72, 1.21];
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 0., true);
    let mesh = scene.add_mesh(geometry.finish());
    let pose = DMat4::from_rotation_z(1.22);
    let sheet = scene.add("half sheet", Some(mesh), None, pose, Material::paint([255; 3]));
    let mut lighting = Lighting {
        environment: Environment::new([8, 4], vec![color; 32])?.film_variance().film_footprint(),
        ..Default::default()
    };
    lighting.materials.insert(sheet, Bsdf::SpectralFilm {
        ior: 1.333,
        size: [4, 2],
        thickness_nm: vec![380.; 8].into(),
    });
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mean = measure(&mut tracer, &scene)?;
    let pixels = tracer.read_film()?;
    assert!(pixels.pixels().iter().all(|p| {
        (p.samples == 128 || p.samples == 512) && p.variance.is_finite() && p.stream_coverage == 0.
    }));
    assert!(pixels.pixels().iter().any(|p| {
        p.samples == 512
    }));
    assert!(pixels.pixels().iter().any(|p| {
        p.samples == 128
    }));
    assert!((mean - Vec3::from(color).as_dvec3()).abs().max_element() < 0.004);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn studio_film_preserves_uniform_radiance_at_grazing_and_normal_incidence() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let color = [0.34, 0.72, 1.21];
    let lighting = Lighting {
        environment: Environment::new([8, 4], vec![color; 32])?
            .diffuse_film_echoes()
            .film_variance(),
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    for angle in [0., 1.4] {
        let mut scene = Scene::default();
        let mut geometry = Surface::default();
        plane(&mut geometry, 0., 4., true);
        let mesh = scene.add_mesh(geometry.finish());
        let transform = DMat4::from_rotation_z(angle) * DMat4::from_scale(DVec3::splat(4.));
        let id = scene.add("sheet", Some(mesh), None, transform, Material::paint([255; 3]));
        for thickness in [0., 45., 380., 635.] {
            let film = Bsdf::SpectralFilm {
                ior: 1.333,
                size: [4, 2],
                thickness_nm: vec![thickness; 8].into(),
            };
            tracer.set_materials([(id, film)].into())?;
            let mean = measure(&mut tracer, &scene)?;
            let error = (mean - Vec3::from(color).as_dvec3()).abs().max_element();
            assert!(error < 0.004, "angle {angle}, thickness {thickness} nm, error {error}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn spectral_film_matches_dense_d65_reference() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let id = scene.add("film", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
    white_screen(&mut scene);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    // Independent 360..830 nm integration at 1 nm, normal incidence.
    for (thickness, expected) in [
        (0., [1.; 3]),
        (100., [0.926131, 0.921386, 0.928324]),
        (380., [0.917057, 0.989405, 0.961068]),
        (530., [0.938244, 0.937388, 0.984553]),
        (1100., [0.975592, 0.955778, 0.953429]),
    ] {
        let film = Bsdf::SpectralFilm {
            ior: 1.333,
            size: [5, 3],
            thickness_nm: vec![thickness; 15].into(),
        };
        tracer.set_materials([(id, film)].into())?;
        let observed = measure(&mut tracer, &scene)?;
        println!("D65 {thickness} nm {observed}, reference {expected:?}");
        assert!((observed - DVec3::from(expected)).abs().max_element() < 0.004);
    }
    // The plane passes through local zero. Its outer quarters sample
    // opposite hemispheres, including the seam along the negative X axis.
    let mut grid = vec![100.; 16];
    grid.extend([530.; 16]);
    let split = Bsdf::SpectralFilm {
        ior: 1.333,
        size: [4, 8],
        thickness_nm: grid.into(),
    };
    tracer.set_materials([(id, split)].into())?;
    measure(&mut tracer, &scene)?;
    let pixels = tracer.read_linear()?;
    let mut upper = DVec3::ZERO;
    let mut lower = DVec3::ZERO;
    for i in 0..1024 {
        upper += Vec3::from(pixels[i]).as_dvec3();
        lower += Vec3::from(pixels[i + 3072]).as_dvec3();
    }
    assert!((upper / 1024. - DVec3::new(0.938244, 0.937388, 0.984553)).abs().max_element() < 0.005);
    assert!((lower / 1024. - DVec3::new(0.926131, 0.921386, 0.928324)).abs().max_element() < 0.005);
    for values in [vec![], vec![0.; 3], vec![f32::NAN], vec![-1.], vec![4001.]] {
        let film = Bsdf::SpectralFilm {
            ior: 1.333,
            size: [1, 1],
            thickness_nm: values.into(),
        };
        assert!(tracer.set_materials([(id, film)].into()).is_err());
    }
    Ok(())
}

fn slab(scene: &mut Scene, start: f32, end: f32) -> athena_prism::NodeId {
    let mut geometry = Surface::default();
    plane(&mut geometry, start, 4., true);
    plane(&mut geometry, end, 4., false);
    let mesh = scene.add_mesh(geometry.finish());
    scene.add("volume", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]))
}

fn boundary(ior: f32, absorption: [f32; 3], priority: u16) -> Bsdf {
    Bsdf::Boundary {
        ior,
        absorption,
        scattering: 0.,
        rough: false,
        priority,
    }
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn overlap_absorption_priority_and_non_lifo_exit() -> Result<()> {
    use athena_prism::raytracing::path::Backend;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let a = slab(&mut scene, -1., 0.25);
    let b = slab(&mut scene, -0.25, 1.);
    white_screen(&mut scene);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    let settings = Settings {
        bounces: 3,
        ..Default::default()
    };
    for (pa, pb) in [(0, 0), (1, 10), (20, 10)] {
        let red = [0.64, 0., 0.1];
        let green = [0., 0.48, 0.1];
        let mut materials = [(a, boundary(1., red, pa)), (b, boundary(1., green, pb))];
        if pa == 0 && pb == 0 {
            // Legacy equal-priority media must also support out-of-order exits.
            materials = [
                (a, Bsdf::Medium {
                    ior: 1.,
                    absorption: red,
                }),
                (b, Bsdf::Medium {
                    ior: 1.,
                    absorption: green,
                }),
            ];
        }
        tracer.set_materials(materials.into())?;
        let first = if pa > pb {
            1.25
        } else {
            0.75
        };
        let expected = DVec3::new(-0.64 * first, -0.48 * (2. - first), -0.2).exp();
        for backend in [Backend::Megakernel, Backend::Wavefront] {
            tracer.set_backend(backend)?;
            tracer.render(&scene, &view(), [32, 32], settings, 2)?;
            let mut worst = 0_f64;
            for rgb in tracer.read_linear()? {
                let error = (Vec3::from(rgb).as_dvec3() - expected).abs();
                assert!(error.is_finite());
                worst = worst.max(error.max_element());
            }
            println!("priority {pa}/{pb} {backend:?} max error {worst}");
            assert!(worst < 0.00005);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn overlap_glass_to_water_has_three_fresnel_events() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let glass = slab(&mut scene, -1., 0.25);
    let water = slab(&mut scene, -0.25, 1.);
    white_screen(&mut scene);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    let transmission = |a: f64, b: f64| {
        1. - ((a-b)/(a+b)).powi(2)
    };
    let expected = transmission(1., 1.5) * transmission(1.5, 1.333) * transmission(1.333, 1.);
    for (a, b) in [(10, 20), (20, 10)] {
        tracer.set_materials([
            (glass, boundary(1.5, [0.; 3], a)),
            (water, boundary(1.333, [0.; 3], b)),
        ].into())?;
        let settings = Settings {
            bounces: 3,
            ..Default::default()
        };
        tracer.render(&scene, &view(), [64, 64], settings, 64)?;
        let mut total = 0.;
        for pixel in tracer.read_linear()? {
            total += f64::from(pixel[0]);
        }
        let measured = total / 4096.;
        println!("priority {a}/{b} transmission {measured}, expected {expected}");
        assert!((measured-expected).abs() < 0.004);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn overlap_hidden_rough_and_scattering_layers_do_not_consume_events() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let mut lighting = Lighting::default();
    let outer = slab(&mut scene, -1., 1.);
    lighting.materials.insert(outer, boundary(1., [0.3; 3], 9));
    for i in 0..8 {
        let shift = i as f32 * 0.07;
        let id = slab(&mut scene, -0.9 + shift, 0.1 + shift);
        lighting.materials.insert(id, Bsdf::Boundary {
            ior: 1.64,
            absorption: [20.; 3],
            scattering: 35.,
            rough: true,
            priority: 2,
        });
    }
    white_screen(&mut scene);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let settings = Settings {
        bounces: 2,
        ..Default::default()
    };
    tracer.render(&scene, &view(), [32, 32], settings, 4)?;
    for pixel in tracer.read_linear()? {
        assert!((pixel[0] - (-0.6_f32).exp()).abs() < 0.00005);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn overlap_direct_light_ignores_buried_boundaries_on_the_shadow_segment() -> Result<()> {
    use athena_prism::raytracing::path::Rectangle;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let outer = slab(&mut scene, -1.25, 1.);
    let mut geometry = Surface::default();
    plane(&mut geometry, 0., 4., true);
    let mesh = scene.add_mesh(geometry.finish());
    let wall = scene.add("receiver", Some(mesh), None, DMat4::IDENTITY, Material::paint([200; 3]));
    let panel = Rectangle {
        center: DVec3::new(1.7, -0.98, 0.),
        u: Vec3::X * 0.75,
        v: -Vec3::Z * 1.5,
        radiance: Vec3::splat(7.),
    };
    let mut lighting = Lighting {
        lights: vec![panel],
        ..Default::default()
    };
    lighting.materials.insert(outer, boundary(1., [0.07; 3], 10));
    lighting.materials.insert(wall, Bsdf::Lambert);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting.clone())?;
    let settings = Settings {
        bounces: 2,
        ..Default::default()
    };
    tracer.render(&scene, &view(), [24, 24], settings, 16)?;
    let baseline = tracer.read_linear()?;
    assert!(baseline.iter().any(|pixel| {
        pixel[0] > 0.03
    }));
    // More than 64 consecutive crossings. At most two volumes are active.
    for i in 0..35 {
        let y = -0.86 + 0.022 * i as f32;
        let hidden = slab(&mut scene, y, y + 0.01);
        lighting.materials.insert(hidden, boundary(1.61, [5.; 3], 1));
    }
    tracer.set_materials(lighting.materials)?;
    tracer.render(&scene, &view(), [24, 24], settings, 16)?;
    let observed = tracer.read_linear()?;
    for (a, b) in baseline.iter().zip(&observed) {
        assert!((a[0] - b[0]).abs() < 1e-6, "{a:?} vs {b:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn diffusion_uses_measured_thickness_and_respects_blockers() -> Result<()> {
    use athena_prism::raytracing::path::Rectangle;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut camera = view();
    camera.camera.zoom = 1000.;
    let mut lighting = Lighting::default();
    lighting.lights.push(Rectangle {
        center: DVec3::new(0., 1., 0.),
        u: Vec3::X * 0.1,
        v: Vec3::Z * 0.1,
        radiance: Vec3::splat(100.),
    });
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let mut slab = |thickness: f32, blocked: bool| -> Result<DVec3> {
        let mut scene = Scene::default();
        let mut wax = Surface::default();
        plane(&mut wax, 0., 4., true);
        plane(&mut wax, thickness, 4., false);
        let mesh = scene.add_mesh(wax.finish());
        let node = scene.add("wax", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]));
        if blocked {
            let mut obstacle = Surface::default();
            plane(&mut obstacle, 0.65, 4., true);
            let mesh = scene.add_mesh(obstacle.finish());
            scene.add("flag", Some(mesh), None, DMat4::IDENTITY, Material::paint([0; 3]));
        }
        let mut materials = std::collections::BTreeMap::new();
        materials.insert(
            node,
            Bsdf::Diffusion {
                ior: 1.43,
                transport: [3.6, 8.2, 17.],
                transmission: 0.44,
            },
        );
        tracer.set_materials(materials)?;
        let settings = Settings {
            bounces: 1,
            ..Default::default()
        };
        tracer.render(&scene, &camera, [32, 32], settings, 32)?;
        let mut mean = DVec3::ZERO;
        for pixel in tracer.read_linear()? {
            mean += Vec3::from(pixel).as_dvec3();
        }
        Ok(mean / 1024.)
    };
    let thin = slab(0.05, false)?;
    let thick = slab(0.35, false)?;
    let shadow = slab(0.05, true)?;
    println!("wax thin {thin} thick {thick} shadow {shadow}");
    assert!(thin.x > thin.y && thin.y > thin.z && thin.z > 0.);
    let ratio = thick / thin;
    let reference = DVec3::new(-1.08, -2.46, -5.1).exp();
    assert!((ratio - reference).abs().max_element() < 0.005);
    assert!(shadow.max_element() < 1e-6);
    Ok(())
}
