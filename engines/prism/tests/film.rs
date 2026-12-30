#![cfg(feature = "rt")]
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, NodeId, Scene, View,
    capture::Headless,
    geometry::Surface,
    raytracing::path::{
        Bsdf, ColorSpace, Environment, ExrChannels, Lighting, PathTracer, Sampling, Settings, Temporal,
    },
};

fn panel(scene: &mut Scene, y: f32, left: f32, right: f32) -> NodeId {
    let mut geometry = Surface::default();
    geometry.flat([
        Vec3::new(left, y, -1.5),
        Vec3::new(right, y, -1.5),
        Vec3::new(right, y, 1.5),
        Vec3::new(left, y, 1.5),
    ]);
    let mesh = scene.add_mesh(geometry.finish());
    scene.add("panel", Some(mesh), None, DMat4::IDENTITY, Material::paint([255; 3]))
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
fn halton_integrates_a_half_pixel_emitter_exactly() -> Result<()> {
    use athena_prism::raytracing::path::SampleSequence;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let emitter = panel(&mut scene, 0., 0., 1.5);
    let mut lighting = Lighting::default();
    lighting.materials.insert(
        emitter,
        Bsdf::Emitter {
            radiance: [2.; 3],
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    let size = [65, 33];
    for seed in [5, 911] {
        let settings = Settings {
            seed,
            ..Default::default()
        };
        tracer.render(&scene, &view(), size, settings, 16)?;
        let linear = tracer.read_linear()?;
        for row in 10..23 {
            assert_eq!(linear[row * 65 + 32], [1.; 3]);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn adaptive_halton_matches_eight_separate_randomizations() -> Result<()> {
    use athena_prism::raytracing::path::SampleSequence;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let emitter = panel(&mut scene, 0., 0.006, 1.5);
    let mut lighting = Lighting::default();
    lighting.materials.insert(
        emitter,
        Bsdf::Emitter {
            radiance: [1.; 3],
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let size = [65, 33];
    let camera = view();
    let settings = Settings::default();
    tracer.set_sequence(SampleSequence::Halton)?;
    let mut means = Vec::new();
    for lane in 0_u32..8 {
        let mut h = (lane ^ (lane >> 16)).wrapping_mul(0x7feb352d);
        h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
        let trial = Settings {
            seed: settings.seed ^ h ^ (h >> 16),
            ..settings
        };
        tracer.render(&scene, &camera, size, trial, 4)?;
        means.push(tracer.read_linear()?);
    }
    tracer.set_sampling(Some(Sampling::Adaptive {
        minimum: 8,
        relative: 0.001,
        absolute: 0.,
    }))?;
    tracer.render(&scene, &camera, size, settings, 32)?;
    let film = tracer.read_film()?;
    let mut noisy = 0;
    for (i, p) in film.pixels().iter().enumerate() {
        let mut mean = 0.;
        for lane in &means {
            mean += lane[i][0] / 8.;
        }
        let mut variance = 0.;
        for lane in &means {
            variance += (lane[i][0] - mean).powi(2) / 56.;
        }
        assert_eq!(p.samples, 32);
        assert_eq!(p.beauty.x, mean);
        assert!((p.variance - variance).abs() < 1e-6);
        if variance > 0. {
            noisy += 1;
        }
    }
    assert!(noisy > 0);
    tracer.accumulate(&scene, &camera, size, settings, 8)?;
    let expected = tracer.read_linear()?;
    assert_eq!(expected.len(), film.pixels().len());
    tracer.reset();
    for count in [7, 12, 11, 10] {
        tracer.accumulate(&scene, &camera, size, settings, count)?;
    }
    assert_eq!(tracer.read_linear()?, expected);
    let split = tracer.read_film()?;
    for (before, after) in film.pixels().iter().zip(split.pixels()) {
        let count = if before.variance > (0.001 * before.beauty.x).powi(2) {
            40
        } else {
            32
        };
        assert_eq!(after.samples, count);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn direct_reuse_respects_object_edges_and_progressive_resets() -> Result<()> {
    use athena_prism::raytracing::path::Resampling;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    panel(&mut scene, 0., -5., 0.);
    panel(&mut scene, 0., 0., 5.);
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_resampling(Resampling::Direct)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    assert!(tracer.read_direct_reuse().is_err());
    let mut camera = view();
    let mut settings = Settings::default();
    for width in [1, 2, 65] {
        // A one-pixel viewport centred on the seam can sample different
        // objects on successive iterations. Keep it fully on one panel.
        camera.camera.target.x = if width == 1 {
            -2.
        } else {
            0.
        };
        let size = [width, 1];
        tracer.render(&scene, &camera, size, settings, 1)?;
        let initial = tracer.read_direct_reuse()?;
        assert_eq!(initial.neighbours + initial.same_pixel + initial.reused_winners, 0);
        tracer.accumulate(&scene, &camera, size, settings, 1)?;
        let second = tracer.read_direct_reuse()?;
        assert_eq!(second.mesh_winners, 0);
        if width <= 2 {
            assert_eq!(second.receivers, u64::from(width));
            assert_eq!(second.same_pixel, second.receivers);
            assert_eq!(second.neighbours, 0);
        }
        let progressive = tracer.read_linear()?;
        tracer.render(&scene, &camera, size, settings, 2)?;
        assert_eq!(tracer.read_linear()?, progressive);
        assert_eq!(tracer.read_direct_reuse()?, second);
    }
    let size = [65, 41];
    tracer.render(&scene, &camera, size, settings, 2)?;
    let reused = tracer.read_direct_reuse()?;
    assert!(reused.neighbours > 3 * reused.receivers);
    assert!(reused.reused_winners > 0);
    settings.seed += 1;
    tracer.accumulate(&scene, &camera, size, settings, 1)?;
    assert_eq!(tracer.samples(), 1);
    assert_eq!(tracer.read_direct_reuse()?.same_pixel, 0);
    tracer.set_resampling(Resampling::Off)?;
    assert!(tracer.read_direct_reuse().is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn emissive_mis_adaptive_channels_and_hdr_roundtrip() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let wall = panel(&mut scene, 0., -1.5, 1.5);
    let emitter = panel(&mut scene, -1., 0., 1.5);
    let mut lighting = Lighting::default();
    lighting.materials.insert(wall, Bsdf::Lambert);
    lighting.materials.insert(
        emitter,
        Bsdf::Emitter {
            radiance: [6., 2., 1.],
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let mut settings = Settings {
        bounces: 1,
        ..Default::default()
    };
    let size = [64, 64];
    let camera = view();
    tracer.set_sampling(Some(Sampling::Adaptive {
        minimum: 16,
        relative: 0.001,
        absolute: 0.,
    }))?;
    tracer.render(&scene, &camera, size, settings, 128)?;
    let film = tracer.read_film()?;
    let lit = film.pixels()[32 * 64 + 48];
    assert_eq!(lit.samples, 16);
    assert_eq!(lit.variance, 0.);
    assert_eq!(lit.object, emitter.0 + 1);
    assert_eq!(lit.emission, Vec3::new(6., 2., 1.));
    let receiver = film.pixels()[32 * 64 + 16];
    assert_eq!(receiver.samples, 128);
    assert!(receiver.direct.x > 0. && receiver.variance > 0.);
    assert!(receiver.diffuse.x > 0. && receiver.specular.abs().max_element() < 1e-5);
    assert_ne!(receiver.material, lit.material);
    let mut mean = 0.;
    let mut variance = 0.;
    for (p, rgb) in film.pixels().iter().zip(tracer.read_linear()?) {
        assert_eq!(p.beauty, Vec3::from(rgb));
        assert!((p.beauty - p.emission - p.direct - p.indirect - p.volume).length() < 1e-5);
        if p.object == wall.0 + 1 {
            mean += p.beauty.x / 2048.;
            variance += p.variance / 2048.;
        }
    }
    let output = std::env::temp_dir().join(format!("prism-film-{}.exr", std::process::id()));
    for space in [ColorSpace::LinearSrgb, ColorSpace::AcesCg] {
        film.write_exr(&output, &film.beauty(), space)?;
        let image = exr::prelude::read_first_flat_layer_from_file(&output)?;
        let channels = &image.layer_data.channel_data.list;
        assert_eq!(channels.len(), 43);
        let mut red = 0.;
        let mut count = 0.;
        for channel in channels {
            let value = channel.sample_data.values_as_f32().nth(32 * 64 + 48).unwrap();
            match channel.name.to_string().as_str() {
                "R" => red = value,
                "Samples" => count = value,
                _ => {}
            }
        }
        assert_eq!(count, 16.);
        let white = image.attributes.chromaticities.unwrap().white;
        if space == ColorSpace::LinearSrgb {
            assert_eq!(red, 6.);
            assert_eq!(white.0, 0.3127);
        } else {
            assert!((red - 4.40501).abs() < 0.0001);
            assert_eq!(white.0, 0.32168);
        }
        for (preset, expected) in [(ExrChannels::Beauty, 3), (ExrChannels::Composite, 21)] {
            film.write_exr_channels(&output, &film.beauty(), space, preset)?;
            let compact = exr::prelude::read_first_flat_layer_from_file(&output)?;
            let passes = &compact.layer_data.channel_data.list;
            assert_eq!(passes.len(), expected);
            assert_eq!(compact.attributes.chromaticities.unwrap().white, white);
            let mut names = Vec::new();
            for channel in passes {
                let name = channel.name.to_string();
                if preset == ExrChannels::Beauty {
                    assert!(matches!(channel.sample_data, exr::prelude::FlatSamples::F16(_)));
                }
                if name == "R" {
                    let value = channel.sample_data.values_as_f32().nth(32 * 64 + 48).unwrap();
                    assert!((red - value).abs() < 0.002);
                }
                names.push(name);
            }
            for name in ["R", "G", "B"] {
                assert!(names.contains(&name.to_owned()));
            }
            for name in ["Object", "Material", "Z", "Normal.X", "Emission.G", "Volume.B"] {
                assert_eq!(names.contains(&name.to_owned()), preset == ExrChannels::Composite);
            }
        }
    }
    std::fs::remove_file(output)?;
    settings.mis = false;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.render(&scene, &camera, size, settings, 128)?;
    let mut reference = 0.;
    let mut bsdf_variance = 0.;
    for p in tracer.read_film()?.pixels() {
        if p.object == wall.0 + 1 {
            reference += p.beauty.x / 2048.;
            bsdf_variance += p.variance / 2048.;
        }
    }
    println!("MIS {mean}, BSDF {reference}, variance {variance} vs {bsdf_variance}");
    assert!((mean - reference).abs() < 0.03);
    assert!(variance < bsdf_variance);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn temporal_reprojection_rejects_newly_visible_pixels() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    panel(&mut scene, 0., -1.5, 1.5);
    let moving = panel(&mut scene, -0.5, -0.5, 0.5);
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut temporal = Temporal::default();
    let mut sample = |scene: &Scene| {
        tracer.render(scene, &view(), [64, 64], Settings::default(), 32)?;
        tracer.read_film()
    };
    let mut a = sample(&scene)?;
    temporal.filter(&mut a);
    scene.node_mut(moving).local = DMat4::from_translation(0.25 * DVec3::X);
    let mut b = sample(&scene)?;
    temporal.filter(&mut b);
    let moved = b.pixels()[32 * 64 + 40];
    assert!(moved.accepted && moved.motion_valid);
    assert!((moved.motion.x + 8.).abs() < 0.01);
    assert!(!b.pixels()[32 * 64 + 20].accepted);
    assert!(!b.pixels()[32 * 64 + 20].motion_valid);
    temporal.reset();
    temporal.filter(&mut b);
    for p in b.pixels() {
        assert!(!p.accepted);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn temporal_patch_reprojects_subpixels_rejects_reveals_and_resets() -> Result<()> {
    use athena_prism::raytracing::path::{PatchTemporal, SampleSequence};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    panel(&mut scene, 0., -1.5, 1.5);
    let moving = panel(&mut scene, -0.5, -0.5, 0.5);
    let lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut temporal = PatchTemporal::default();
    let mut capture = |scene: &Scene, seed| {
        let settings = Settings {
            seed,
            ..Default::default()
        };
        tracer.render(scene, &view(), [64, 64], settings, 16)?;
        tracer.read_film()
    };
    let mut first = capture(&scene, 17)?;
    assert_eq!(temporal.filter(&mut first), first.spatial_patch());
    scene.node_mut(moving).local = DMat4::from_translation(8.5 / 32. * DVec3::X);
    let mut second = capture(&scene, 45)?;
    let raw = second.beauty();
    let spatial = second.spatial_patch();
    let result = temporal.filter(&mut second);
    assert_eq!(raw, second.beauty());
    let center = second.pixels()[32 * 64 + 40];
    assert!(center.motion_valid && center.accepted);
    assert!((center.motion.x + 8.5).abs() < 0.01);
    let reveal = 32 * 64 + 20;
    assert!(!second.pixels()[reveal].motion_valid);
    assert!(!second.pixels()[reveal].accepted);
    assert_eq!(spatial[reveal], result[reveal]);
    scene.node_mut(moving).material = Material::paint([63, 21, 42]);
    let mut changed = capture(&scene, 71)?;
    temporal.filter(&mut changed);
    let center = changed.pixels()[32 * 64 + 40];
    assert!(center.motion_valid && !center.accepted);
    temporal.reset();
    assert_eq!(temporal.filter(&mut second), spatial);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn temporal_moments_reduce_flicker() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let wall = panel(&mut scene, 0., -1.5, 1.5);
    let mut lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    lighting.materials.insert(wall, Bsdf::Lambert);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut history = Temporal::default();
    let mut previous: Option<[Vec<Vec3>; 2]> = None;
    let mut flicker = [0_f64; 2];
    for seed in 0..8 {
        let settings = Settings {
            seed,
            ..Default::default()
        };
        tracer.render(&scene, &view(), [64, 64], settings, 16)?;
        let mut film = tracer.read_film()?;
        let current = [film.spatial(), history.filter(&mut film)];
        if let Some(old) = previous {
            for i in 0..2 {
                for (a, b) in current[i].iter().zip(&old[i]) {
                    flicker[i] += f64::from((a.x - b.x).powi(2)) / (7. * 4096.);
                }
            }
        }
        previous = Some(current);
    }
    println!("RMS frame change spatial {} temporal {}", flicker[0].sqrt(), flicker[1].sqrt());
    assert!(flicker[1] < 0.75 * flicker[0]);
    scene.node_mut(wall).material.roughness = 0.2;
    tracer.render(&scene, &view(), [64, 64], Settings::default(), 16)?;
    let mut changed = tracer.read_film()?;
    history.filter(&mut changed);
    for p in changed.pixels() {
        assert!(!p.accepted);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn motion_tracks_deformation_and_rejects_replacement() -> Result<()> {
    use athena_prism::raytracing::path::Motion;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., -1.5, 1.5);
    let slot = scene.draws()[0].mesh;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut motion = Motion::default();
    let mut sample = |scene: &Scene, tracker: &mut Motion| {
        tracer.render(scene, &view(), [64, 64], Settings::default(), 2)?;
        let mut film = tracer.read_film()?;
        tracker.update(&mut film);
        Ok::<_, anyhow::Error>(film.pixels()[32 * 64 + 40])
    };
    assert!(!sample(&scene, &mut motion)?.motion_valid);
    let stationary = sample(&scene, &mut motion)?;
    assert!(stationary.motion_valid && stationary.motion == glam::Vec2::ZERO);
    let mut vertices = scene.meshes()[slot.index()].vertices().to_vec();
    for vertex in &mut vertices {
        vertex.position[0] = vertex.position[0] * 1.25 + 0.25;
    }
    scene.mesh_mut(slot).deform(vertices.clone())?;
    let moved = sample(&scene, &mut motion)?;
    assert!(moved.motion_valid && !moved.accepted);
    assert_eq!(moved.material, stationary.material);
    assert_eq!(moved.object, id.0 + 1);
    // x=8.5 pixels from center corresponds to (8.5 - 8) / 1.25 before deformation.
    assert!((moved.motion.x + 8.1).abs() < 0.01);
    *scene.mesh_mut(slot) = athena_prism::Mesh::new(vertices)?;
    assert!(!sample(&scene, &mut motion)?.motion_valid);
    motion.reset();
    assert!(!sample(&scene, &mut motion)?.motion_valid);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn exposure_uses_midpoint_guides_and_restores_optics() -> Result<()> {
    use athena_prism::raytracing::path::{SceneSample, Shutter, Volume};

    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., -1.5, 0.6);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let size = [32, 32];
    let settings = Settings::default();
    let shutter = Shutter::from_angle(0., 1., 360., 2)?;
    let mut times = Vec::new();
    tracer.render_exposure(size, settings, 32, shutter, |time| {
        times.push(time);
        let mut lighting = Lighting {
            environment: Environment::new([1, 1], vec![[4. * time as f32; 3]])?,
            ..Default::default()
        };
        let power = if time == 0.5 {
            1000.
        } else {
            4. * time as f32
        };
        lighting.materials.insert(
            id,
            Bsdf::Emitter {
                radiance: [power; 3],
            },
        );
        // Opaque absorbing slab extinguishes the second stratum.
        let volume = (time > 0.5).then_some(Volume {
            min: DVec3::new(-2., -1.5, -2.),
            max: DVec3::new(0.6, -0.5, 2.),
            size: [1; 3],
            cells: vec![[0., 0., 0., 100.]],
            albedo: [0.; 3],
        });
        scene.node_mut(id).local = DMat4::from_translation(DVec3::Y * time);
        Ok(SceneSample {
            scene: scene.clone(),
            view: view(),
            lighting,
            volume,
            lens: None,
        })
    })?;
    assert_eq!(times, [0.25, 0.5, 0.75]);
    let film = tracer.read_film()?;
    let p = film.pixels()[16 * 32 + 16];
    assert_eq!(p.samples, 32);
    assert_eq!(p.beauty, Vec3::splat(0.5));
    assert_eq!(p.emission, p.beauty);
    // Unobstructed sky on the right averages the two environment intensities.
    assert_eq!(film.pixels()[16 * 32 + 31].beauty, Vec3::splat(2.));
    assert!((p.depth - 4.1).abs() < 0.001);
    let failed = tracer.render_exposure(size, settings, 32, shutter, |time| {
        anyhow::ensure!(time < 0.5, "missing midpoint");
        Ok(SceneSample {
            scene: scene.clone(),
            view: view(),
            lighting: Lighting::default(),
            volume: None,
            lens: None,
        })
    });
    assert!(failed.is_err());
    assert_eq!(tracer.read_linear()?[0], [0.5; 3]);
    tracer.render(&scene, &view(), size, settings, 1)?;
    assert_eq!(tracer.read_linear()?[0], [0.; 3]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn animated_exr_motion_is_independent_of_filter() -> Result<()> {
    let root = std::env::temp_dir().join(format!("prism-gears-{}", std::process::id()));
    let mut baseline = Vec::new();
    for mode in ["none", "spatial", "svgf"] {
        let folder = root.join(mode);
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_prism"))
            .args([
                "--renderer",
                "pathtrace",
                "--scene",
                "gears",
                "--frames",
                "3",
                "--size",
                "160x96",
                "--spp",
                "8",
                "--bounces",
                "3",
                "--color-space",
                "srgb",
                "--denoise",
                mode,
                "--capture",
            ])
            .arg(&folder)
            .output()?;
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let frame = exr::prelude::read_first_flat_layer_from_file(folder.join("frame-00001.exr"))?;
        let mut values = Vec::new();
        for channel in &frame.layer_data.channel_data.list {
            let name = channel.name.to_string();
            if name.starts_with("Motion.") || name.starts_with("Raw.") {
                let samples: Vec<_> = channel.sample_data.values_as_f32().collect();
                if name.starts_with("Motion.") {
                    assert!(samples.iter().any(|x| { x.abs() > 0.01 }));
                }
                values.push((name, samples));
            }
        }
        assert_eq!(values.len(), 6);
        if baseline.is_empty() {
            baseline = values;
        } else {
            assert!(baseline == values, "raw or motion channels changed for {mode}");
        }
        for index in 0..3 {
            std::fs::remove_file(folder.join(format!("frame-{index:05}.exr")))?;
        }
        std::fs::remove_dir(folder)?;
    }
    std::fs::remove_dir(root)?;
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn animated_material_keeps_label_but_rejects_temporal_history() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., -1.5, 1.5);
    scene.node_mut(id).material_id = std::num::NonZeroU32::new(733);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut filter = Temporal::default();
    for color in [[255; 3], [120; 3]] {
        scene.node_mut(id).material = Material::paint(color);
        tracer.render(&scene, &view(), [32, 32], Settings::default(), 2)?;
        let mut film = tracer.read_film()?;
        filter.filter(&mut film);
        let p = film.pixels()[512];
        assert_eq!(p.material, 733);
        assert!(!p.accepted);
        assert_eq!(p.motion_valid, color == [120; 3]);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn streamed_oak_coverage_is_not_an_object_label() -> Result<()> {
    use athena_prism::raytracing::path::{ResidentMesh, ResidentSample, SceneSample, Shutter};
    use wgpu::util::DeviceExt;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let id = panel(&mut scene, 0., -1.5, 1.5);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let settings = Settings::default();
    let extent = [32, 32];
    let shutter = Shutter::from_angle(0., 48., 0., 1)?;
    for oak in [false, true] {
        let mut corners = Vec::new();
        let xy = [(-1.5_f32, -1.5_f32), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)];
        for (k, index) in [0, 1, 2, 0, 2, 3].into_iter().enumerate() {
            let (x, z) = xy[index];
            let label = if oak {
                (k as u32 + 1) * 10000
            } else {
                42
            };
            corners.extend([x.to_bits(), 0, z.to_bits(), u32::MAX, 0, (-1f32).to_bits(), 0, label]);
        }
        let vertices = gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Substrate weights or labels"),
            contents: bytemuck::cast_slice(&corners),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::BLAS_INPUT
                | wgpu::BufferUsages::COPY_SRC,
        });
        tracer.render_resident_exposure(extent, settings, 1, shutter, |_| {
            let mut lighting = Lighting::default();
            if oak {
                lighting.materials.insert(
                    id,
                    Bsdf::Oak {
                        transported: true,
                    },
                );
            }
            Ok(ResidentSample {
                sample: SceneSample {
                    scene: scene.clone(),
                    view: view(),
                    lighting,
                    lens: None,
                    volume: None,
                },
                meshes: vec![ResidentMesh {
                    node: id,
                    vertices: vertices.clone(),
                    epoch: 1 + u64::from(oak),
                    instanced: false,
                }],
                volume: None,
            })
        })?;
        let expected = if oak {
            id.0 + 1
        } else {
            42
        };
        let film = tracer.read_film()?;
        assert_eq!(film.pixels()[16 * 32 + 12].object, expected);
        assert_eq!(film.pixels()[16 * 32 + 20].object, expected);
        assert_eq!(film.pixels()[16 * 32 + 12].stream_coverage, 1.);
        // The centre is covered in the first stratum, then vacated in
        // the second. Refreshing midpoint guides must preserve both sums.
        let moving = Shutter::from_angle(0., 1., 360., 2)?;
        tracer.render_resident_exposure(extent, settings, 8, moving, |t| {
            let mut sample = scene.clone();
            if t >= 0.5 {
                sample.node_mut(id).local = DMat4::from_translation(DVec3::X * 8.);
            }
            Ok(ResidentSample {
                sample: SceneSample {
                    scene: sample,
                    view: view(),
                    lighting: Lighting::default(),
                    lens: None,
                    volume: None,
                },
                meshes: vec![ResidentMesh {
                    node: id,
                    vertices: vertices.clone(),
                    epoch: 1 + u64::from(oak),
                    instanced: false,
                }],
                volume: None,
            })
        })?;
        let film = tracer.read_film()?;
        let center = &film.pixels()[16 * 32 + 12];
        assert_eq!(center.object, 0);
        assert_eq!(center.stream_coverage, 0.5);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn filtered_camera_repeats_across_batches_and_resets_on_change() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let emitter = panel(&mut scene, 0., -1.5, 0.);
    let mut lighting = Lighting::default();
    lighting.materials.insert(
        emitter,
        Bsdf::Emitter {
            radiance: [1.; 3],
        },
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let camera = view();
    let size = [32, 32];
    let settings = Settings::default();
    tracer.set_filtered_camera(true);
    tracer.render(&scene, &camera, size, settings, 32)?;
    let once = tracer.read_linear()?;
    assert!(once.iter().any(|c| { c[0] > 0. && c[0] < 1. }));
    tracer.reset();
    for count in [7, 9, 16] {
        tracer.accumulate(&scene, &camera, size, settings, count)?;
    }
    assert_eq!(once, tracer.read_linear()?);
    tracer.set_filtered_camera(true);
    assert_eq!(tracer.samples(), 32);
    tracer.set_filtered_camera(false);
    assert_eq!(tracer.samples(), 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn filtered_primary_lighting_stratifies_across_batches_and_queues() -> Result<()> {
    use athena_prism::raytracing::path::{Backend, Rectangle};

    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    let wall = panel(&mut scene, 0., -2., 2.);
    let mut lighting = Lighting::default();
    lighting.materials.insert(wall, Bsdf::Lambert);
    for (z, channel) in [(-0.8, Vec3::X), (0., Vec3::Y), (0.8, Vec3::Z)] {
        lighting.lights.push(Rectangle {
            center: DVec3::new(1.6, -1., z),
            u: -Vec3::X * 0.4,
            v: Vec3::Z * 0.4,
            radiance: channel * 8.,
        });
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let settings = Settings {
        bounces: 1,
        ..Default::default()
    };
    let size = [16, 16];
    let camera = view();
    tracer.set_filtered_camera(true);
    tracer.render(&scene, &camera, size, settings, 3)?;
    let reference = tracer.read_linear()?;
    // Three single-colour panels. A missing panel leaves a black channel.
    for y in 4..12 {
        for x in 4..12 {
            assert!(Vec3::from(reference[y * 16 + x]).min_element() > 0.);
        }
    }
    for backend in [Backend::Megakernel, Backend::Wavefront, Backend::Specialized] {
        tracer.set_backend(backend)?;
        tracer.reset();
        tracer.accumulate(&scene, &camera, size, settings, 1)?;
        tracer.accumulate(&scene, &camera, size, settings, 2)?;
        for (a, b) in reference.iter().zip(tracer.read_linear()?) {
            assert!(Vec3::from(*a).distance(Vec3::from(b)) < 1e-5);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn direct_reuse_reprojects_only_visible_surfaces() -> Result<()> {
    use athena_prism::raytracing::path::{Rectangle, Resampling, SceneSample, Shutter};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut scene = Scene::default();
    panel(&mut scene, 0., -1.5, 1.5);
    let moving = panel(&mut scene, -0.5, -0.5, 0.5);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_resampling(Resampling::Direct)?;
    let expose = |tracer: &mut PathTracer, scene: &Scene, seed, start, pan| -> Result<f32> {
        let settings = Settings {
            seed,
            ..Default::default()
        };
        let shutter = Shutter::from_angle(start, 24., 180., 4)?;
        tracer.render_exposure([64, 64], settings, 32, shutter, |time| {
            let lighting = Lighting {
                environment: Environment::new([1, 1], vec![[0.2; 3]])?,
                lights: vec![Rectangle {
                    center: DVec3::new(-1.45, -1.1, 4. * time - 0.3),
                    u: Vec3::X * 0.3,
                    v: -Vec3::Z * 0.3,
                    radiance: Vec3::splat(12.),
                }],
                ..Default::default()
            };
            let mut camera = view();
            camera.camera.target.x = pan;
            Ok(SceneSample {
                scene: scene.clone(),
                view: camera,
                lighting,
                volume: None,
                lens: None,
            })
        })?;
        Ok(tracer.read_film()?.beauty().iter().sum::<Vec3>().element_sum())
    };
    expose(&mut tracer, &scene, 17, 0., 0.)?;
    assert_eq!(tracer.read_direct_reuse()?.reprojected, 0);
    scene.node_mut(moving).local = DMat4::from_translation(0.25 * DVec3::X);
    let value = expose(&mut tracer, &scene, 2000, 0.1, 0.)?;
    let stats = tracer.read_direct_reuse()?;
    eprintln!("{stats:?}");
    assert!(stats.reprojected > 2048 && stats.temporal_winners > 0);
    let motion = tracer.read_direct_motion()?;
    assert_eq!(motion[32 * 64 + 20][2], 0.);
    let moved = motion[32 * 64 + 40];
    assert!(moved[2] > 0. && (moved[0] + 8.).abs() < 0.01);
    expose(&mut tracer, &scene, 2000, 0.1, 0.)?;
    assert_eq!(tracer.read_direct_reuse()?.reprojected, 0);
    expose(&mut tracer, &scene, 3000, 0.1, 0.125)?;
    let shifted = tracer.read_direct_motion()?[32 * 64 + 32];
    assert!(shifted[2] > 0. && (shifted[0] - 4.).abs() < 0.01);
    tracer.reset();
    expose(&mut tracer, &scene, 5000, 0.1, 0.)?;
    assert_eq!(tracer.read_direct_reuse()?.reprojected, 0);
    tracer.set_resampling(Resampling::Off)?;
    let reference = expose(&mut tracer, &scene, 9000, 0.1, 0.)?;
    assert!((value / reference - 1.).abs() < 0.03);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn glass_patch_preserves_caustic_without_speckle() -> Result<()> {
    use athena_prism::{raytracing::path::SampleSequence, samples::path};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lighting) = path::glass()?;
    let size = [480, 320];
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let settings = Settings {
        bounces: 12,
        seed: 17,
        mis: true,
    };
    tracer.render(&model.scene, &model.view, size, settings, 256)?;
    let film = tracer.read_film()?;
    let file = std::env::temp_dir().join(format!("prism-glass-{}.png", std::process::id()));
    film.write_png(&file, &film.spatial_patch(), model.view.exposure)?;
    let image = image::open(&file)?.to_rgb8();
    std::fs::remove_file(file)?;
    let luma = |x, y| {
        let [r, g, b] = image.get_pixel(x, y).0;
        0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b)
    };
    let mut outliers = 0;
    for y in 280..311 {
        for x in 184..236 {
            let mut taps = [0.; 9];
            for i in 0..9 {
                taps[i as usize] = luma(x + i % 3 - 1, y + i / 3 - 1);
            }
            taps.sort_unstable_by(f32::total_cmp);
            if (luma(x, y) - taps[4]).abs() > 12. {
                outliers += 1;
            }
        }
    }
    assert!(outliers <= 5, "{outliers} isolated speckles");
    Ok(())
}
