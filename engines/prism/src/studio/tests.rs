use super::{cad, catalog::CATALOG, demo};
use anyhow::Result;
use athena_prism::{Renderer, Viewport, capture::Headless};
use std::collections::HashSet;
use std::path::Path;

#[test]
fn examples_have_unique_names_and_valid_bounds() -> Result<()> {
    let mut ids = HashSet::new();
    for case in CATALOG {
        assert!(ids.insert(case.id));
        assert!(case.id.chars().all(|ch| {
            ch.is_ascii_lowercase()
        }));
        if case.file.is_none() {
            let model = demo::build(case.id)?;
            assert!(!model.scene.draws().is_empty());
            assert!(model.view.camera.radius.is_finite());
        }
    }
    Ok(())
}

#[test]
fn section_slider_across_holes() -> Result<()> {
    for i in -69..=69 {
        let model = cad::section(i as f32 * 0.02)?;
        assert_eq!(model.scene.draws().len(), 2);
    }
    Ok(())
}

#[test]
fn sweep_rewinds_and_converges() -> Result<()> {
    let mut model = demo::build("sequence")?;
    for time in [0.42, 1., 0., 0.42] {
        model.seek(time);
        for i in 0..4 {
            let draws = model.lane(i).draws();
            if time == 0. {
                assert!(draws.is_empty());
            } else if time == 1. {
                assert_eq!(draws.len(), 12);
                for (a, b) in draws.iter().zip(model.scene.draws()) {
                    assert_eq!(a.transform, b.transform);
                }
            } else {
                assert_eq!(draws.len(), [6, 7, 8, 6][i]);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a wgpu adapter and checked-in reference images"]
fn gallery_matches_references() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    for example in CATALOG {
        if !example.available() {
            continue;
        }
        let mut case = demo::build(example.id)?;
        // Preserve the original gallery as a fixed-sampling regression suite.
        case.view.aa = if example.id == "contours" {
            athena_prism::AntiAliasing::Ssaa4
        } else {
            athena_prism::AntiAliasing::Fxaa
        };
        let file = Path::new("showcase/images").join(format!("{}.png", example.id));
        let reference = image::open(file)?.into_rgba8();
        renderer.render(&case.scene, &case.view, [800, 600], &mut port)?;
        let actual = gpu.read(&port)?;
        assert_eq!(actual.dimensions(), reference.dimensions());
        let mut sum = 0u64;
        let mut outliers = 0usize;
        for (x, y) in actual.as_raw().iter().zip(reference.as_raw()) {
            let error = x.abs_diff(*y);
            sum += error as u64;
            outliers += usize::from(error > 24);
        }
        let n = actual.as_raw().len() as f64;
        let mean = sum as f64 / n;
        let ratio = outliers as f64 / n;
        println!("{}   MAE {mean:.4}   outliers {ratio:.4}", example.id);
        assert!(mean < 2.0 && ratio < 0.02, "image changed for {}", example.id);
    }
    Ok(())
}
