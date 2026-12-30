#![cfg(feature = "rt")]
use anyhow::Result;
use athena_prism::{
    capture::Headless,
    raytracing::path::{Backend, PathTracer, Settings},
    samples::path,
};

#[test]
#[ignore = "requires Vulkan ray queries"]
fn halton_keeps_global_ordinals_across_batches_shutter_and_queues() -> Result<()> {
    use athena_prism::raytracing::path::{Lens, Resampling, SampleSequence, Sampling, Shutter};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lighting) = path::cornell();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let size = [85, 73];
    let settings = Settings {
        bounces: 5,
        ..Default::default()
    };
    let adaptive = Some(Sampling::Adaptive {
        minimum: 8,
        relative: 0.05,
        absolute: 0.001,
    });
    tracer.set_sampling(adaptive)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sequence(SampleSequence::Independent)?;
    tracer.set_sampling(None)?;
    tracer.set_resampling(Resampling::Direct)?;
    assert!(tracer.set_sequence(SampleSequence::Halton).is_err());
    tracer.set_resampling(Resampling::Off)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(adaptive)?;
    tracer.set_sampling(None)?;
    assert!(tracer.set_resampling(Resampling::Direct).is_err());
    tracer.set_lens(Some(Lens {
        focal_mm: 40.,
        sensor_height_mm: 24.,
        f_number: 2.,
        focus_m: (3.6 * model.view.camera.radius) as f32,
    }))?;
    tracer.render(&model.scene, &model.view, size, settings, 12)?;
    let reference = tracer.read_linear()?;
    assert!(reference.iter().any(|v| { v[0] > 0.1 }));
    tracer.set_sequence(SampleSequence::Halton)?;
    assert_eq!(tracer.samples(), 12);
    tracer.reset();
    for n in [1, 5, 6] {
        tracer.accumulate(&model.scene, &model.view, size, settings, n)?;
    }
    assert_eq!(tracer.read_linear()?, reference);
    let shutter = Shutter::from_angle(0., 24., 180., 4)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.render_shutter(size, settings, 12, shutter, |_| {
        let (still, _) = path::cornell();
        Ok((still.scene, still.view))
    })?;
    assert_eq!(tracer.read_linear()?, reference);
    tracer.set_sampling(None)?;
    tracer.set_backend(Backend::Wavefront)?;
    tracer.render(&model.scene, &model.view, size, settings, 12)?;
    let mut error = 0.;
    for (a, b) in reference.iter().flatten().zip(tracer.read_linear()?.iter().flatten()) {
        error += f64::from((a - b).abs());
    }
    assert!(error / ((reference.len() * 3) as f64) < 0.0001);
    tracer.set_filtered_camera(false);
    assert_eq!(tracer.samples(), 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn wavefront_preserves_seed_and_nested_media() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lights) = path::glass()?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    let size = [513, 259];
    let settings = Settings {
        bounces: 12,
        ..Default::default()
    };
    tracer.render(&model.scene, &model.view, size, settings, 3)?;
    let expected = tracer.read_linear()?;
    tracer.set_backend(Backend::Wavefront)?;
    assert_eq!(tracer.samples(), 0);
    tracer.accumulate(&model.scene, &model.view, size, settings, 1)?;
    tracer.accumulate(&model.scene, &model.view, size, settings, 2)?;
    assert_eq!(tracer.samples(), 3);
    assert!(tracer.queue_bytes() < 53 * 1024 * 1024);
    let mut error = 0.0;
    for (a, b) in expected.iter().zip(tracer.read_linear()?) {
        for i in 0..3 {
            error += f64::from((a[i] - b[i]).abs());
        }
    }
    error /= (expected.len() * 3) as f64;
    println!("linear MAE {error}");
    assert!(error < 0.0001);
    tracer.set_backend(Backend::Megakernel)?;
    assert_eq!(tracer.queue_bytes(), 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn reservoir_replay_conserves_cornell_energy() -> Result<()> {
    use athena_prism::raytracing::path::Resampling;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lights) = path::cornell();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    let mut reference = 0.;
    for mode in [
        Resampling::Off,
        Resampling::Direct,
        Resampling::Indirect,
        Resampling::Path,
        Resampling::Reconnect,
        Resampling::Hybrid,
    ] {
        tracer.set_resampling(mode)?;
        let size = [65, 64];
        tracer.render(&model.scene, &model.view, size, Settings::default(), 48)?;
        let values = tracer.read_linear()?;
        assert_eq!(values.len(), 65 * 64);
        let mut mean = 0.;
        for value in values.iter().flatten() {
            mean += f64::from(*value) / (values.len() * 3) as f64;
        }
        println!("{mode:?} energy {mean}");
        if matches!(mode, Resampling::Reconnect | Resampling::Hybrid) {
            let stats = tracer.read_shift_stats()?;
            println!("{stats:?}");
            assert!(stats.reconnected > 0);
        } else {
            assert!(tracer.read_shift_stats().is_err());
        }
        if mode == Resampling::Off {
            reference = mean;
        }
        assert!(mean > 0. && (mean / reference - 1.).abs() < 0.04);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn caustic_guiding_retains_energy() -> Result<()> {
    use athena_prism::raytracing::path::Sampling;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lighting, sphere) = path::caustic();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut baseline = (0., 0.);
    for (guide, automatic) in [(None, false), (Some(sphere), false), (None, true)] {
        tracer.set_caustic_guide(guide)?;
        if automatic {
            tracer.set_automatic_caustics(true);
        }
        assert_eq!(tracer.samples(), 0);
        tracer.render(&model.scene, &model.view, [128, 96], Settings::default(), 256)?;
        let film = tracer.read_film()?;
        let mut energy = 0.;
        let mut variance = 0.;
        let mut n = 0.;
        let floor = model.scene.draws()[0].id.0 + 1;
        for pixel in film.pixels() {
            if pixel.object == floor {
                energy += f64::from(pixel.beauty.y);
                variance += f64::from(pixel.variance);
                n += 1.;
            }
        }
        println!(
            "guide {guide:?} automatic {automatic} floor mean {} variance {}",
            energy / n,
            variance / n
        );
        assert_eq!(tracer.caustic_target_count(), usize::from(guide.is_some() || automatic));
        if guide.is_some() || automatic {
            assert!((energy / baseline.0 - 1.).abs() < 0.04);
            assert!(variance < baseline.1);
        } else {
            baseline = (energy, variance);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn light_tree_matches_bsdf_for_colored_emitters() -> Result<()> {
    use glam::{DMat4, DVec3};
    use athena_prism::{Material, geometry::solids, raytracing::path::Bsdf};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, mut lights, _) = path::caustic();
    lights.lights.clear();
    model.scene.node_mut(model.scene.draws()[1].id).visible = false;
    let mesh = model.scene.add_mesh(solids::sphere(0.19));
    for (channel, x) in [0.55, -0.55, 0.].into_iter().enumerate() {
        let pose = DMat4::from_translation(DVec3::new(x, -0.65, 1.23));
        let id = model.scene.add("Emitter", Some(mesh), None, pose, Material::paint([255; 3]));
        let mut radiance = [0.; 3];
        radiance[channel] = 4. + 4. * channel as f32;
        lights.materials.insert(
            id,
            Bsdf::Emitter {
                radiance,
            },
        );
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    tracer.set_sampling(Some(athena_prism::raytracing::path::Sampling::Fixed))?;
    let mut reference = [0.; 3];
    let floor = model.scene.draws()[0].id.0 + 1;
    for mis in [false, true] {
        let settings = Settings {
            mis,
            bounces: 1,
            ..Default::default()
        };
        tracer.render(&model.scene, &model.view, [96, 64], settings, 512)?;
        let film = tracer.read_film()?;
        let mut rgb = [0.0_f64; 3];
        for p in film.pixels() {
            if p.object == floor {
                for (sum, value) in rgb.iter_mut().zip(p.direct.to_array()) {
                    *sum += f64::from(value);
                }
            }
        }
        println!("mesh tree MIS {mis} {rgb:?}");
        if mis {
            for i in 0..3 {
                assert!(rgb[i] > 0. && (rgb[i] / reference[i] - 1.).abs() < 0.04);
            }
        } else {
            reference = rgb;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn direct_reuse_conserves_mixed_and_mesh_only_light() -> Result<()> {
    use glam::{DMat4, DVec3};
    use athena_prism::{
        Material,
        geometry::solids,
        raytracing::path::{Bsdf, Environment, Resampling, Sampling},
    };
    let gpu = pollster::block_on(Headless::open_rt())?;
    for mixed in [false, true] {
        let (mut model, mut lighting, _) = path::caustic();
        let floor = model.scene.draws()[0].id.0 + 1;
        model.scene.node_mut(model.scene.draws()[1].id).visible = false;
        if mixed {
            lighting.environment = Environment::new([1, 1], vec![[0.11, 0.06, 0.15]])?;
        } else {
            lighting.lights.clear();
        }
        let mesh = model.scene.add_mesh(solids::sphere(0.16));
        for (x, radiance) in [(-0.6, [9., 1., 4.]), (0.6, [1., 6., 3.])] {
            let id = model.scene.add(
                "Emitter",
                Some(mesh),
                None,
                DMat4::from_translation(DVec3::new(x, -0.45, 1.1)),
                Material::paint([255; 3]),
            );
            lighting.materials.insert(
                id,
                Bsdf::Emitter {
                    radiance,
                },
            );
        }
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let settings = Settings {
            bounces: 1,
            ..Default::default()
        };
        let mut baseline = [0.; 3];
        for mode in [Resampling::Off, Resampling::Direct] {
            tracer.set_resampling(mode)?;
            tracer.render(&model.scene, &model.view, [96, 64], settings, 128)?;
            let film = tracer.read_film()?;
            let mut totals = [0_f64; 3];
            for (pixel, linear) in film.pixels().iter().zip(tracer.read_linear()?) {
                assert_eq!(pixel.samples, 128);
                assert_eq!(pixel.beauty.to_array(), linear);
                if pixel.object == floor {
                    for (sum, value) in totals.iter_mut().zip(pixel.direct.to_array()) {
                        *sum += f64::from(value);
                    }
                }
            }
            println!("mixed {mixed}, {mode:?}, RGB {totals:?}");
            if mode == Resampling::Off {
                baseline = totals;
                continue;
            }
            let stats = tracer.read_direct_reuse()?;
            println!("reuse {stats:?}");
            assert!(stats.mesh_winners > 0 && stats.reused_winners > 0);
            assert_eq!(stats.mesh_winners == stats.receivers, !mixed);
            for (measured, reference) in totals.into_iter().zip(baseline) {
                assert!(reference > 0. && (measured / reference - 1.).abs() < 0.04);
            }
            assert!(tracer.set_resampling(Resampling::Path).is_err());
            assert_eq!(tracer.read_direct_reuse()?, stats);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn incompatible_experiments_fail_without_mutating_history() -> Result<()> {
    use athena_prism::raytracing::path::{Resampling, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lights) = path::cornell();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    tracer.set_resampling(Resampling::Direct)?;
    let size = [13, 9];
    tracer.render(&model.scene, &model.view, size, Settings::default(), 3)?;
    let before = tracer.read_linear()?;
    let adaptive = Sampling::Adaptive {
        minimum: 32,
        relative: 0.01,
        absolute: 0.001,
    };
    assert!(tracer.set_sampling(Some(adaptive)).is_err());
    assert!(tracer.set_backend(Backend::Wavefront).is_err());
    assert!(tracer.set_caustic_guide(Some((glam::DVec3::ZERO, 0.))).is_err());
    assert!(tracer.set_caustic_limit(-1.).is_err());
    assert!(tracer.set_caustic_limit(f32::NAN).is_err());
    let invalid = tracer.accumulate(&model.scene, &model.view, size, Settings::default(), 2);
    assert!(invalid.is_err());
    assert_eq!(tracer.samples(), 3);
    assert_eq!(before, tracer.read_linear()?);
    tracer.set_caustic_limit(3.)?;
    assert_eq!(tracer.samples(), 0);
    tracer.set_caustic_limit(0.)?;
    tracer.set_resampling(Resampling::Off)?;
    assert_eq!(tracer.samples(), 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn hybrid_shift_handles_glossy_and_delta_prefixes() -> Result<()> {
    use athena_prism::raytracing::path::Resampling;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lights) = path::laboratory()?;
    let size = [144, 96];
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    tracer.set_resampling(Resampling::Hybrid)?;
    let settings = Settings::default();
    tracer.render(&model.scene, &model.view, size, settings, 16)?;
    let stats = tracer.read_shift_stats()?;
    println!("{stats:?}");
    assert!(stats.half_vector > 0 && stats.after_delta > 0);
    let shifted = tracer.read_linear()?.iter().flatten().sum::<f32>();
    tracer.set_resampling(Resampling::Off)?;
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let reference = tracer.read_linear()?.iter().flatten().sum::<f32>();
    assert!((shifted / reference - 1.).abs() < 0.04);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn automatic_caustics_tracks_materials_motion_and_overlapping_cones() -> Result<()> {
    use glam::{DMat4, DVec3};
    use athena_prism::raytracing::path::{Bsdf, Lighting, Sampling, SceneSample, Shutter};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lighting) = path::glass()?;
    let materials = lighting.materials.clone();
    let size = [128, 96];
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let settings = Settings {
        bounces: 12,
        ..Default::default()
    };
    let mut baseline = 0.;
    let mut before = 0.;
    for automatic in [false, true] {
        tracer.set_automatic_caustics(automatic);
        tracer.render(&model.scene, &model.view, size, settings, 256)?;
        let film = tracer.read_film()?;
        let mut energy = 0.;
        let mut indirect = 0.;
        let floor = model.scene.draws()[0].id.0 + 1;
        for p in film.pixels() {
            if p.object == floor {
                energy += f64::from(p.beauty.element_sum());
                indirect += f64::from(p.indirect.element_sum());
            }
        }
        println!("automatic {automatic} floor {energy}, indirect {indirect}");
        if automatic {
            assert_eq!(tracer.caustic_target_count(), 2);
            assert!((energy / baseline - 1.).abs() < 0.03);
            assert!((indirect / before - 1.).abs() < 0.05);
        } else {
            baseline = energy;
            before = indirect;
        }
    }

    // From the final shutter time, move the water core out of its parent.
    // The midpoint guide pass must not replace the final set of targets.
    let water = model
        .scene
        .draws()
        .into_iter()
        .find(|draw| {
            matches!(materials.get(&draw.id), Some(Bsdf::Medium { ior, .. }) if *ior == 1.333)
        })
        .unwrap()
        .id;
    let shutter = Shutter::from_angle(0., 1., 360., 2)?;
    tracer.render_exposure(size, settings, 8, shutter, |time| {
        let mut scene = model.scene.clone();
        if time > 0.5 {
            let local = scene.node(water).local;
            scene.node_mut(water).local = DMat4::from_translation(3. * DVec3::X) * local;
        }
        Ok(SceneSample {
            scene,
            view: model.view,
            lighting: Lighting {
                materials: materials.clone(),
                ..Default::default()
            },
            volume: None,
            lens: None,
        })
    })?;
    assert_eq!(tracer.caustic_target_count(), 3);

    tracer.set_materials(Default::default())?;
    assert_eq!(tracer.samples(), 0);
    tracer.render(&model.scene, &model.view, size, settings, 8)?;
    assert_eq!(tracer.caustic_target_count(), 0);
    let unchanged = tracer.read_linear()?;
    tracer.set_automatic_caustics(false);
    tracer.render(&model.scene, &model.view, size, settings, 8)?;
    assert_eq!(tracer.read_linear()?, unchanged);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn photon_mapping_and_light_connections() -> Result<()> {
    use athena_prism::raytracing::path::{LightMethod, LightPaths, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lighting, _) = path::caustic();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let size = [96, 72];
    let floor = model.scene.draws()[0].id.0 + 1;
    let mut baseline = 0.;
    let mut noise = 0.;
    for method in [
        LightMethod::Off,
        LightMethod::Photon,
        LightMethod::Focused,
        LightMethod::Sppm,
        LightMethod::Combined,
    ] {
        tracer.set_light_paths(LightPaths {
            method,
            paths: 16384,
            radius: 0.04,
        })?;
        tracer.render(&model.scene, &model.view, size, Settings::default(), 64)?;
        let film = tracer.read_film()?;
        let mut sum = 0.;
        let mut variance = 0.;
        for p in film.pixels() {
            if p.object == floor {
                sum += f64::from(p.beauty.y);
                variance += f64::from(p.variance);
            }
        }
        println!("{method:?} floor {sum} variance {variance}");
        if method == LightMethod::Off {
            baseline = sum;
            noise = variance;
        } else {
            let stats = tracer.read_light_stats()?;
            println!("{stats:?}");
            let state = tracer.read_photon_state()?;
            let mut shrunk = 0;
            for [r2, effective, total, _] in state {
                assert!(r2 > 0. && r2 <= 0.04 * 0.04);
                if matches!(method, LightMethod::Photon | LightMethod::Focused) {
                    assert_eq!(r2, 0.04 * 0.04);
                } else if total > 0. {
                    assert!((effective - total * (2. / 3.)).abs() < 0.001 * total);
                    assert!(r2 < 0.04 * 0.04);
                    shrunk += 1;
                }
            }
            assert!(matches!(method, LightMethod::Photon | LightMethod::Focused) || shrunk > 0);
            assert_eq!(stats.emitted, 16384);
            assert!(stats.specular_paths > 100 && stats.merges > 0);
            assert!(stats.deepest_chain >= 2 && stats.reflections > 0 && stats.transmissions > 0);
            assert!((sum / baseline - 1.).abs() < 0.05);
            assert!(variance < noise);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn bidirectional_subpaths_partition_panel_light() -> Result<()> {
    use athena_prism::raytracing::path::{LightMethod, LightPaths, Resampling, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lighting) = path::cornell();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let size = [79, 65];
    let settings = Settings {
        bounces: 10,
        ..Default::default()
    };
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let reference = tracer.read_film()?;
    let energy = |film: &athena_prism::raytracing::path::Film| {
        let mut result = glam::DVec3::ZERO;
        for p in film.pixels() {
            result += p.indirect.as_dvec3();
        }
        result
    };
    let expected = energy(&reference);
    let options = LightPaths {
        method: LightMethod::Bidirectional,
        paths: 4097,
        ..Default::default()
    };
    tracer.set_light_paths(options)?;
    assert_eq!(tracer.samples(), 0);
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let stats = tracer.read_light_stats()?;
    println!("{stats:?}");
    assert!(stats.connections > 500 && stats.indirect_connections > 50);
    assert_eq!(stats.emitted, 4097);
    assert_eq!(stats.merges, 0);
    let measured = energy(&tracer.read_film()?);
    println!("Cornell indirect {measured} vs {expected}");
    assert!((measured / expected - 1.).abs().max_element() < 0.035);
    assert!(
        tracer
            .set_sampling(Some(Sampling::Adaptive {
                minimum: 8,
                relative: 0.1,
                absolute: 0.01,
            }))
            .is_err()
    );
    assert!(tracer.set_resampling(Resampling::Direct).is_err());
    assert!(tracer.set_backend(Backend::Wavefront).is_err());
    assert!(tracer.set_caustic_limit(1.).is_err());
    for invalid in [
        LightPaths {
            paths: 0,
            ..options
        },
        LightPaths {
            radius: f32::NAN,
            ..options
        },
    ] {
        assert!(tracer.set_light_paths(invalid).is_err());
    }
    assert_eq!(tracer.samples(), 128);
    tracer.set_light_paths(LightPaths {
        method: LightMethod::Photon,
        ..options
    })?;
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let untouched = energy(&tracer.read_film()?);
    assert!((untouched / expected - 1.).abs().max_element() < 0.0001);
    assert_eq!(tracer.read_light_stats()?.deposited, 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn photon_sky_and_nested_transmission_remain_finite() -> Result<()> {
    use athena_prism::raytracing::path::{LightMethod, LightPaths, Sampling, Shutter};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, mut lighting) = path::glass()?;
    lighting.lights.clear();
    let size = [96, 64];
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let settings = Settings {
        bounces: 12,
        ..Default::default()
    };
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let floor = model.scene.draws()[0].id.0 + 1;
    let green = |film: &athena_prism::raytracing::path::Film| {
        let mut energy = 0.;
        for p in film.pixels() {
            if p.object == floor {
                energy += f64::from(p.beauty.y);
            }
        }
        energy
    };
    let reference = green(&tracer.read_film()?);
    tracer.set_light_paths(LightPaths {
        method: LightMethod::Sppm,
        paths: 8192,
        radius: 0.04,
    })?;
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let film = tracer.read_film()?;
    let stats = tracer.read_light_stats()?;
    println!("Sky {stats:?} floor {} vs {reference}", green(&film));
    assert!(stats.sky_deposits > 100 && stats.deepest_chain >= 4 && stats.merges > 0);
    assert!((green(&film) / reference - 1.).abs() < 0.04);
    for [r2, _, _, _] in tracer.read_photon_state()? {
        assert!(r2 > 0. && r2.is_finite());
    }
    tracer.set_light_paths(LightPaths {
        method: LightMethod::Focused,
        paths: 8192,
        radius: 0.04,
    })?;
    tracer.render(&model.scene, &model.view, size, settings, 128)?;
    let sky = tracer.read_light_stats()?;
    let focused = green(&tracer.read_film()?);
    println!("Focused sky {sky:?} floor {focused} vs {reference}");
    assert!(sky.sky_deposits > 100 && sky.merges > 0);
    assert!((focused / reference - 1.).abs() < 0.04);
    tracer.set_light_paths(LightPaths {
        method: LightMethod::Sppm,
        paths: 8192,
        radius: 0.04,
    })?;
    // A fresh stratum must not use the previous radius or photon count.
    let shutter = Shutter::from_angle(0., 24., 180., 4)?;
    tracer.render_shutter(size, settings, 4, shutter, |time| {
        let mut view = model.view;
        view.camera.target.x += time;
        Ok((model.scene.clone(), view))
    })?;
    for [r2, _, total, _] in tracer.read_photon_state()? {
        let expected = if total > 0. {
            0.04 * 0.04 * (2. / 3.)
        } else {
            0.04 * 0.04
        };
        assert!((r2 - expected).abs() < 1e-8);
    }
    assert!(tracer.read_film()?.pixels().iter().all(|p| {
        p.samples == 4
    }));
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn specialized_tiles_preserve_glossy_paths_and_sample_ordinals() -> Result<()> {
    use athena_prism::raytracing::path::{Bsdf, SampleSequence, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, mut lights) = path::cornell();
    let block = model.scene.draws().into_iter().last().unwrap().id;
    lights.materials.insert(block, Bsdf::Layered {
        ior: 1.45,
        anisotropy: 0.3,
        rotation: 0.42,
        clearcoat: 0.5,
        coat_roughness: 0.14,
    });
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights)?;
    // Cross the tile limit with a partial final workgroup.
    for (size, mis) in [([641, 361], true), ([19, 31], false)] {
        let settings = Settings {
            bounces: 5,
            mis,
            ..Default::default()
        };
        tracer.set_backend(Backend::Megakernel)?;
        tracer.set_sequence(SampleSequence::Halton)?;
        tracer.render(&model.scene, &model.view, size, settings, 3)?;
        let reference = tracer.read_linear()?;
        tracer.set_backend(Backend::Specialized)?;
        assert!(tracer.set_sampling(Some(Sampling::Fixed)).is_err());
        for count in [1, 2] {
            tracer.accumulate(&model.scene, &model.view, size, settings, count)?;
        }
        assert_eq!(tracer.samples(), 3);
        assert_eq!(tracer.active_backend(), Backend::Specialized);
        assert!(tracer.queue_bytes() < 29 * 1024 * 1024);
        let mut error = 0.;
        for (a, b) in reference.iter().zip(tracer.read_linear()?) {
            for channel in 0..3 {
                error += f64::from((a[channel] - b[channel]).abs());
            }
        }
        error /= (reference.len() * 3) as f64;
        println!("specialized {size:?} MIS {mis} linear MAE {error}");
        assert!(error < 1e-5);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn specialized_optical_suffix_and_mesh_emitter_fallback() -> Result<()> {
    use glam::DVec3;
    use athena_prism::raytracing::path::{Bsdf, Volume};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lights) = path::glass()?;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lights.clone())?;
    let settings = Settings {
        bounces: 10,
        ..Default::default()
    };
    let size = [97, 61];
    for volume in [false, true] {
        if volume {
            tracer.set_volume(Some(Volume {
                min: DVec3::new(-0.82, -0.7, 0.12),
                max: DVec3::new(0.19, 0.9, 1.3),
                size: [1, 1, 1],
                cells: vec![[0.05, 0.1, 0.02, 0.8]],
                albedo: [0.6; 3],
            }))?;
        }
        tracer.set_backend(Backend::Megakernel)?;
        tracer.render(&model.scene, &model.view, size, settings, 8)?;
        let reference = tracer.read_linear()?;
        tracer.set_backend(Backend::Specialized)?;
        tracer.render(&model.scene, &model.view, size, settings, 8)?;
        assert_eq!(tracer.active_backend(), Backend::Specialized);
        let mut error = 0.;
        for (a, b) in reference.iter().zip(tracer.read_linear()?) {
            for channel in 0..3 {
                error += f64::from((a[channel] - b[channel]).abs());
            }
        }
        error /= (reference.len() * 3) as f64;
        println!("specialized volume {volume} linear MAE {error}");
        assert!(error < 0.0001);
    }
    tracer.set_volume(None)?;
    let id = *lights.materials.keys().next().unwrap();
    tracer.set_materials([(id, Bsdf::Emitter {
        radiance: [1.; 3],
    })].into())?;
    tracer.render(&model.scene, &model.view, size, settings, 2)?;
    assert_eq!(tracer.active_backend(), Backend::Wavefront);
    tracer.set_materials(lights.materials)?;
    tracer.render(&model.scene, &model.view, size, settings, 2)?;
    assert_eq!(tracer.active_backend(), Backend::Specialized);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn material_edits_reuse_tlas_and_update_shading() -> Result<()> {
    use athena_prism::raytracing::path::Shutter;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lighting) = path::cornell();
    let wall = model.scene.draws()[2].id;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    let settings = Settings::default();
    let size = [64, 64];
    tracer.render(&model.scene, &model.view, size, settings, 4)?;
    let before = tracer.read_linear()?;
    model.scene.node_mut(wall).material.color = [4, 20, 120];
    let changed = tracer.render(&model.scene, &model.view, size, settings, 4)?;
    assert_eq!(changed.stats.tlas_builds, 0);
    assert_eq!(changed.stats.blas_builds, 0);
    assert_ne!(tracer.read_linear()?, before);
    let shutter = Shutter::from_angle(0., 24., 180., 4)?;
    let exposure = tracer.render_shutter(size, settings, 4, shutter, |time| {
        model.scene.node_mut(wall).material.roughness = 0.1 + time as f32;
        Ok((model.scene.clone(), model.view))
    })?;
    assert_eq!(exposure.stats.tlas_builds, 0);
    assert_eq!(exposure.stats.blas_builds, 0);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn specialized_reuses_immutable_particle_snapshots() -> Result<()> {
    use glam::DMat4;
    use athena_prism::{
        Material,
        geometry::solids,
        raytracing::path::{ResidentMesh, ResidentSample, SceneSample, Shutter},
    };
    use wgpu::util::DeviceExt;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let (mut model, lighting) = path::cornell();
    let mesh = model.scene.add_mesh(solids::sphere_mesh(1., 8));
    let node = model.scene.add(
        "Spray",
        Some(mesh),
        None,
        DMat4::IDENTITY,
        Material::paint([230, 85, 30]),
    );
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting.clone())?;
    let snapshot = |radius: f32| {
        let mut rows = Vec::with_capacity(65536);
        for i in 0..65536u32 {
            let x = (i % 256) as f32 / 128. - 1.;
            let z = (i / 256) as f32 / 128.;
            rows.push([x, -0.8, z, radius, 0., 0., 0., f32::from_bits(i + 1)]);
        }
        gpu.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Immutable spray"),
            contents: bytemuck::cast_slice(&rows),
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
        })
    };
    let visible = snapshot(0.003);
    let masked = snapshot(0.);
    let shutter = Shutter::from_angle(0., 24., 180., 2)?;
    let mut reference = Vec::new();
    for (backend, vertices, builds) in [
        (Backend::Megakernel, &visible, 1),
        (Backend::Specialized, &visible, 0),
        (Backend::Specialized, &masked, 1),
    ] {
        tracer.set_backend(backend)?;
        let output = tracer.render_resident_exposure([128, 96], Settings::default(), 4, shutter, |_| {
            Ok(ResidentSample {
                sample: SceneSample {
                    scene: model.scene.clone(),
                    view: model.view,
                    lighting: lighting.clone(),
                    lens: None,
                    volume: None,
                },
                volume: None,
                meshes: vec![ResidentMesh {
                    node,
                    epoch: 1,
                    vertices: vertices.clone(),
                    instanced: true,
                }],
            })
        })?;
        println!("{backend:?} spray {:?}", output.stats);
        assert_eq!(tracer.active_backend(), backend);
        assert_eq!(output.stats.instances, model.scene.draws().len() + 65535);
        assert_eq!(output.stats.tlas_builds, builds);
        let pixels = tracer.read_linear()?;
        if reference.is_empty() {
            reference = pixels;
        } else {
            assert_eq!(output.stats.blas_builds, 0);
            assert_eq!(output.stats.uploaded_vertices, 0);
            let mut difference = 0.;
            for (a, b) in reference.iter().zip(&pixels) {
                for channel in 0..3 {
                    difference += f64::from((a[channel] - b[channel]).abs());
                }
            }
            difference /= (pixels.len() * 3) as f64;
            println!("spray linear MAE {difference}");
            if vertices == &visible {
                assert!(difference < 1e-5);
            } else {
                assert!(difference > 0.01);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn panel_power_sampling_preserves_energy_and_tracks_changes() -> Result<()> {
    use glam::{DVec3, Vec3};
    use athena_prism::raytracing::path::{Rectangle, Resampling, SampleSequence, Sampling};
    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, mut lighting) = path::cornell();
    for i in 0..7 {
        lighting.lights.push(Rectangle {
            center: DVec3::new(f64::from(i - 3) * 0.25, 0.7, 1.99),
            u: Vec3::X * 0.2,
            v: -Vec3::Y * 0.18,
            radiance: Vec3::new(0.04, 0.2, 0.5),
        });
    }
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut energy = 0.;
    let mut noise = 0.;
    for enabled in [false, true] {
        tracer.set_panel_power_sampling(enabled)?;
        assert_eq!(tracer.samples(), 0);
        tracer.render(&model.scene, &model.view, [96, 72], Settings::default(), 96)?;
        let film = tracer.read_film()?;
        let mut sum = 0.;
        let mut variance = 0.;
        let floor = model.scene.draws()[0].id.0 + 1;
        for pixel in film.pixels() {
            if pixel.object == floor {
                sum += f64::from(pixel.beauty.y);
                variance += f64::from(pixel.variance);
            }
        }
        println!("panel power {enabled} floor {sum} variance {variance}");
        if enabled {
            assert!((sum / energy - 1.).abs() < 0.03);
            assert!(variance < noise);
        } else {
            energy = sum;
            noise = variance;
        }
    }
    tracer.set_sequence(SampleSequence::Independent)?;
    assert!(tracer.set_resampling(Resampling::Direct).is_err());
    tracer.set_panel_power_sampling(false)?;
    tracer.set_resampling(Resampling::Direct)?;
    assert!(tracer.set_panel_power_sampling(true).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn focused_photons_rebuild_launch_and_light_distribution_per_shutter_time() -> Result<()> {
    use glam::{DMat4, DVec3, Vec3};
    use athena_prism::raytracing::path::{
        LightMethod, LightPaths, SampleSequence, Sampling, SceneSample, Shutter,
    };

    let gpu = pollster::block_on(Headless::open_rt())?;
    let (model, lighting, _) = path::caustic();
    let sphere = model.scene.draws()[1].id;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting.clone())?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    tracer.set_sequence(SampleSequence::Halton)?;
    tracer.set_light_paths(LightPaths {
        method: LightMethod::Focused,
        paths: 8192,
        radius: 0.03,
    })?;
    let size = [96, 64];
    let shutter = Shutter::from_angle(0., 1., 360., 2)?;
    let settings = Settings::default();
    let mut images = Vec::new();
    for reverse in [false, true] {
        tracer.render_exposure(size, settings, 16, shutter, |time| {
            let mut scene = model.scene.clone();
            let mut lights = lighting.clone();
            let right = (time > 0.5) ^ reverse;
            let x = if right {
                0.67
            } else {
                -0.67
            };
            scene.node_mut(sphere).local = DMat4::from_translation(DVec3::new(x, 0., 0.95));
            let mut light = lights.lights[0];
            light.center.x = 1.;
            lights.lights.push(light);
            lights.lights[usize::from(!right)].radiance = Vec3::ZERO;
            Ok(SceneSample {
                scene,
                view: model.view,
                lighting: lights,
                lens: None,
                volume: None,
            })
        })?;
        let stats = tracer.read_light_stats()?;
        println!("reverse {reverse} shutter {stats:?}");
        // Stale launch cones miss the sphere. Stale panel CDFs aim at the
        // extinguished panel. Either mistake loses most of these deposits.
        assert!(stats.specular_paths > 5000 && stats.merges > 0);
        images.push(tracer.read_linear()?);
    }
    let mut error = 0.;
    let mut reference = 0.;
    for (a, b) in images[0].iter().zip(&images[1]) {
        for c in 0..3 {
            error += f64::from((a[c] - b[c]).abs());
            reference += f64::from(a[c]);
        }
    }
    println!("reversed exposure relative L1 {}", error / reference);
    assert!(error / reference < 0.15);
    Ok(())
}
