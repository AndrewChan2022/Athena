use super::{Stage, cache, delivery::Delivery};
use crate::shots::CONTACT;
use anyhow::Result;

#[test]
fn halton_delivery_respects_shutter_and_adaptive_counts() -> Result<()> {
    use athena_prism::raytracing::path::Sampling;
    for strata in [1, 8] {
        for mode in ["halton-raw", "halton", "halton-patch", "interference", "interior", "halton-temporal"] {
            let delivery = Delivery::new(mode, false, strata)?;
            assert!(delivery.uses_halton());
            assert_eq!(delivery.sampling(strata), Some(Sampling::Fixed));
        }
        assert!(!Delivery::new("spatial", true, strata)?.uses_halton());
    }
    let adaptive = Delivery::new("halton-adaptive", false, 1)?;
    assert!(adaptive.uses_halton());
    assert!(matches!(adaptive.sampling(1), Some(Sampling::Adaptive { .. })));
    assert!(Delivery::new("halton-adaptive", false, 8).is_err());
    Ok(())
}

#[test]
fn direct_reuse_keeps_fixed_counts_across_shutter_times() -> Result<()> {
    use athena_prism::raytracing::path::Sampling;
    let delivery = Delivery::new("restir-di", false, 1)?;
    assert!(delivery.uses_direct_reuse());
    assert!(!delivery.uses_halton());
    assert_eq!(delivery.sampling(1), Some(Sampling::Fixed));
    assert_eq!(Delivery::new("restir-di", false, 2)?.sampling(2), Some(Sampling::Fixed));
    Ok(())
}

#[test]
fn cached_shots_seek_interpolate_and_reject_corruption() -> Result<()> {
    for id in [2, 3] {
        let file = std::env::temp_dir().join(format!("cinema-{}-{id}.bin", std::process::id()));
        super::motion::bake(id, &file)?;
        let clip = super::motion::load(&file)?;
        std::fs::write(&file, b"PRSMOT01")?;
        assert!(super::motion::load(&file).is_err());
        std::fs::remove_file(file)?;
        assert_eq!(clip.shot, id);
        assert!(clip.sample(-0.1).is_err());
        assert!(clip.sample(4.1).is_err());
        let mut stage = Stage::studio(id, false);
        let before = clip.sample(f64::from(CONTACT) - 0.0001)?;
        let at = clip.sample(f64::from(CONTACT))?;
        let earlier = stage.publish(&before)?.0.draws();
        let later = stage.publish(&at)?.0.draws();
        if id == 2 {
            assert!(before.geometry.iter().all(|p| { p[2].w != 3. }));
            assert!(at.geometry.iter().any(|p| { p[2].w == 3. }));
            assert!(at.geometry.len() > before.geometry.len());
            assert!(later.len() < earlier.len());
        } else {
            let tick = 1. / f64::from(athena_impulse::HZ);
            let a = clip.sample(1.)?;
            let b = clip.sample(1. + tick)?;
            let mid = clip.sample(1. + tick * 0.5)?;
            assert_ne!(a.geometry, b.geometry);
            for (i, p) in mid.geometry.iter().enumerate() {
                let average = (a.geometry[i][0] + b.geometry[i][0]) * 0.5;
                assert!(p[0].abs_diff_eq(average, 1e-5));
            }
        }
        let last = clip.sample(4.)?;
        stage.publish(&last)?;
        let rewind = clip.sample(f64::from(CONTACT) - 0.0001)?;
        assert_eq!(rewind.geometry, before.geometry);
        let repeated = stage.publish(&rewind)?.0.draws();
        assert_eq!(earlier.len(), repeated.len());
        for (first, second) in earlier.iter().zip(&repeated) {
            assert_eq!(first.id, second.id);
            assert_eq!(first.transform, second.transform);
        }
    }
    Ok(())
}

#[test]
fn animated_wick_keeps_its_node_and_material_identity() -> Result<()> {
    let mut shot = crate::shots::Shot::new(6);
    let mut stage = Stage::studio(6, false);
    let mut observations = Vec::new();
    for time in [1., 2.7] {
        let sample = cache::Sample::capture(&mut shot, time, &[])?;
        let scene = stage.publish(&sample)?.0;
        for draw in scene.draws() {
            if let Some(label) = scene.node(draw.id).material_id {
                observations.push((draw.id, label, draw.material.color));
            }
        }
    }
    assert_eq!(observations.len(), 2);
    assert_eq!(observations[0].0, observations[1].0);
    assert_eq!(observations[0].1, observations[1].1);
    assert_ne!(observations[0].2, observations[1].2);
    Ok(())
}

#[test]
fn splash_tracks_gpu_slots_through_inactive_particles() -> Result<()> {
    use glam::Vec4;
    let a = Vec4::new(0.4, 0., 1., 0.02);
    let b = Vec4::new(-0.4, 0., 1., 0.02);
    let mut shot = crate::shots::Shot::new(4);
    let mut stage = Stage::studio(4, false);
    let mut nodes = Vec::new();
    for drops in [[a, b], [Vec4::ZERO, b]] {
        let sample = cache::Sample::capture(&mut shot, 2., &drops)?;
        let scene = stage.publish(&sample)?.0;
        for draw in scene.draws() {
            let center = draw.transform.transform_point3(glam::DVec3::ZERO);
            if center == b.truncate().as_dvec3() {
                nodes.push(draw.id);
            }
        }
    }
    assert_eq!(nodes.len(), 2);
    assert_eq!(nodes[0], nodes[1]);
    Ok(())
}


#[test]
fn fine_splash_keeps_the_ball_during_entry() -> Result<()> {
    use crate::shots::Shot;
    use impulse_fields::SPLASH_TIME;

    let args = ["study", "splash", "43"].map(|value| {
        value.to_owned()
    });
    assert!(super::fine_splash(&args));
    let default = super::capture(&args, "target")?;
    assert_eq!((default.width, default.samples), (1920, 512));

    let mut shot = Shot::fine_splash();
    let mut previous = f32::INFINITY;
    for frame in 20..=24 {
        let seconds = frame as f32 / crate::FPS as f32;
        let sample = cache::Sample::capture(&mut shot, seconds, &[])?;
        let [center, radii, _, paint] = sample.geometry[0];
        assert_eq!(paint.w, crate::scene::METAL);
        assert!(center.z < previous);
        if seconds == SPLASH_TIME {
            assert_eq!(center.z, radii.x);
        }
        previous = center.z;
    }
    assert!(previous < -0.102);
    Ok(())
}

#[test]
fn caustics_use_fixed_halton_across_shutter_times() -> Result<()> {
    use athena_prism::raytracing::path::Sampling;
    for name in ["photon", "focused", "sppm", "bdpt", "combined"] {
        let delivery = Delivery::new(name, true, 4)?;
        assert!(delivery.uses_halton());
        assert!(!delivery.uses_direct_reuse());
        assert_eq!(delivery.sampling(4), Some(Sampling::Fixed));
        if name == "focused" {
            assert_eq!(delivery.seed(0), delivery.seed(19));
        } else {
            assert_ne!(delivery.seed(0), delivery.seed(19));
        }
    }
    Ok(())
}
