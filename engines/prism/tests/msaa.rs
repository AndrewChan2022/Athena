use anyhow::Result;
use athena_prism::{
    AntiAliasing::{self, Deferred4, Fxaa, Msaa4, Off, Selective4},
    Mode, QualityPreset,
    gpu::schedule::Variant,
    samples::demo,
};

#[test]
fn adaptive_quality_uses_visible_instances_and_respects_overrides() -> Result<()> {
    let mut model = demo::build("materials")?;
    let size = [960, 720];
    model.prepare_frame(size, false);
    assert_eq!(model.view.aa, Msaa4);
    let draw = model.scene.draws()[0];
    let parent = model.scene.add("parent", None, None, glam::DMat4::IDENTITY, draw.material);
    for _ in 0..40 {
        model.scene.add("copy", Some(draw.mesh), Some(parent), draw.transform, draw.material);
    }
    model.prepare_frame(size, false);
    assert_eq!(model.view.aa, Selective4);
    model.prepare_frame(size, true);
    assert_eq!(model.view.aa, Fxaa);
    model.prepare_frame([1920, 1080], false);
    assert_eq!(model.view.aa, Msaa4);
    model.view.edges = 0.4;
    model.prepare_frame(size, false);
    assert_eq!(model.view.aa, Msaa4);
    model.view.edges = 0.;
    model.scene.node_mut(parent).visible = false;
    model.prepare_frame(size, false);
    assert_eq!(model.view.aa, Msaa4);
    model.quality = QualityPreset::Fixed(Deferred4);
    model.prepare_frame(size, true);
    assert_eq!(model.view.aa, Deferred4);
    Ok(())
}

#[test]
fn graph_separates_pixel_and_sample_attachments() -> Result<()> {
    let mut v = demo::build("coupling")?.view;
    let size = [321, 239];
    for aa in [Msaa4, Deferred4, Selective4] {
        v.aa = aa;
        let plan = Variant::new(size, &v, true).compile()?;
        for (name, resource) in &plan.resources {
            let desc = plan.slots[resource.slot];
            if name.starts_with("ms_") {
                assert_eq!(desc.samples, 4);
                assert_eq!(desc.capture_size(), [642, 478]);
            } else {
                assert_eq!(desc.samples, 1);
            }
        }
        assert_eq!(plan.slot("ms_color").is_some(), aa == Msaa4);
        assert_eq!(plan.slot("ms_paint").is_some(), aa != Msaa4);
        assert_eq!(plan.slot("depth").is_some(), aa == Msaa4);
        assert!(plan.slot("ms_weight").is_some());
        assert!(plan.slot("ms_reveal").is_some());
        assert!(plan.slot("ao").is_some());
    }
    v.ao = false;
    v.aa = Msaa4;
    let plan = Variant::new(size, &v, false).compile()?;
    assert!(plan.slot("depth").is_none());
    assert!(plan.slot("ao").is_none());
    Ok(())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "needs a wgpu adapter"]
fn sample_capture_ids_lines_and_transparency() -> Result<()> {
    use athena_prism::{Renderer, Viewport, capture::Headless};
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    let size = [321, 239];
    for id in ["coupling", "contours", "ghost", "materials", "beam"] {
        let m = demo::build(id)?;
        let mut v = m.view;
        v.aa = Off;
        let baseline = gpu.inspect(&renderer, &m.scene, &v, size)?;
        let mut reference = Vec::new();
        for aa in [Deferred4, Selective4, Msaa4] {
            v.aa = aa;
            renderer.render(&m.scene, &v, size, &mut port)?;
            let actual = gpu.read(&port)?;
            let data = gpu.inspect(&renderer, &m.scene, &v, size)?;
            assert!(actual.as_raw() == &data.buffers["output"]);
            for key in ["object", "depth", "flags"] {
                assert!(baseline.buffers[key] == data.buffers[key], "{id} {aa:?} {key}");
            }
            if v.mode == Mode::Scalar {
                assert!(data.buffers == baseline.buffers);
                continue;
            }
            for (key, life) in &data.plan.resources {
                let desc = data.plan.slots[life.slot];
                assert_eq!(data.buffers[key].len() as u64, desc.bytes(), "{key}");
            }
            if v.edges > 0. {
                assert!(data.buffers["lines"] == baseline.buffers["lines"]);
            }
            if id == "ghost" {
                assert!(data.buffers["ms_weight"].iter().any(|&byte| {
                    byte != 0
                }));
            }
            if aa == Deferred4 {
                reference = actual.into_raw();
            } else {
                let error: f64 = actual
                    .as_raw()
                    .iter()
                    .zip(&reference)
                    .map(|(a, b)| {
                        f64::from(a.abs_diff(*b))
                    })
                    .sum::<f64>()
                    / reference.len() as f64;
                println!("{id} {aa:?} vs per-sample mean byte error {error:.4}");
                let limit = if aa == Selective4 {
                    0.35
                } else {
                    3.0
                };
                assert!(error < limit);
            }
        }
        if v.mode == Mode::Studio {
            v.ao = false;
            v.selection = Some(m.scene.draws()[0].id);
            v.aa = AntiAliasing::Msaa4;
            renderer.render(&m.scene, &v, size, &mut port)?;
            let selected = gpu.read(&port)?;
            v.selection = None;
            renderer.render(&m.scene, &v, size, &mut port)?;
            if id == "coupling" {
                assert_ne!(gpu.read(&port)?, selected);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "needs a wgpu adapter"]
fn mixed_pixel_picking_matches_center_rays() -> Result<()> {
    use glam::DVec2;
    use athena_prism::{Renderer, capture::Headless};
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let m = demo::build("coupling")?;
    let mut v = m.view;
    v.aa = Msaa4;
    let w = 480;
    let h = 360;
    let frame = gpu.inspect(&renderer, &m.scene, &v, [w, h])?;
    let coverage = frame.buffers["ms_depth"].as_chunks::<4>().0;
    let ids = frame.buffers["object"].as_chunks::<4>().0;
    let mut probes = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        let x = index % w as usize;
        let y = index / w as usize;
        let pitch = 2 * w as usize;
        let origin = 2 * (y * pitch + x);
        let covered = [0, 1, pitch, pitch + 1].map(|offset| {
            f32::from_le_bytes(coverage[origin + offset]) < 1.
        });
        if covered.contains(&true) && covered.contains(&false) {
            let pixel = DVec2::new(x as f64 + 0.5, y as f64 + 0.5);
            let row = u32::from_le_bytes(*id) as usize;
            let expected = row.checked_sub(1).map(|i| {
                frame.objects[i]
            });
            probes.push((pixel, expected));
        }
    }
    assert!(probes.len() > 200);
    let mut errors = 0;
    let size = DVec2::new(f64::from(w), f64::from(h));
    let start = std::time::Instant::now();
    for &(pixel, expected) in &probes {
        let actual = m.scene.pick(&v, pixel, size, false).map(|hit| {
            hit.object
        });
        if actual != expected {
            errors += 1;
        }
    }
    let micros = start.elapsed().as_secs_f64() * 1e6 / probes.len() as f64;
    println!("{} partially covered pixels, {errors} differences, {micros:.2} us/pick", probes.len());
    // A raster edge snaps to a finite subpixel grid. CPU rays use float64.
    assert!(errors * 100 < probes.len());
    Ok(())
}
