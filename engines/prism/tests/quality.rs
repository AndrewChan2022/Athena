use anyhow::Result;
use athena_prism::{
    AntiAliasing::{Fxaa, Msaa4, Off, Ssaa4},
    LineMode, Mode, QualityPreset,
    gpu::schedule::Variant,
    samples::demo,
};

fn vertex_count(model: &demo::Model) -> usize {
    model.scene.meshes().iter().map(|mesh| {
        mesh.vertices().len()
    }).sum()
}

#[test]
fn ultra_capture_supersamples_lines_before_resolve() -> Result<()> {
    let mut view = demo::build("coupling")?.view;
    view.shadows = true;
    view.edges = 1.;
    view.aa = Ssaa4;
    let plan = Variant::new([3840, 2160], &view, false).compile()?;
    for name in ["lines", "depth", "supersampled"] {
        assert_eq!(plan.slots[plan.resources[name].slot].size, [7680, 4320]);
    }
    assert_eq!(plan.slots[plan.resources["output"].slot].size, [3840, 2160]);
    assert_eq!(plan.slots[plan.resources["sun"].slot].size, [3072, 3072]);
    for (aa, width) in [(Ssaa4, 960), (Msaa4, 3840)] {
        view.aa = aa;
        let plan = Variant::new([width, 1080], &view, false).compile()?;
        assert_eq!(plan.slots[plan.resources["sun"].slot].size, [1536, 1536]);
    }
    Ok(())
}

#[test]
fn sampling_policy_and_scalar_bypass() -> Result<()> {
    use QualityPreset::*;
    let mut model = demo::build("coupling")?;
    assert_eq!(model.quality, Quality);
    assert_eq!(model.view.aa, Msaa4);
    assert_eq!(model.view.edges, 0.);
    assert_eq!(model.view.lines.mode, LineMode::Features);
    let size = [411, 317];
    for (preset, moving, still) in [
        (Performance, Off, Fxaa),
        (Balanced, Fxaa, Fxaa),
        (Quality, Fxaa, Msaa4),
        (Ultra, Ssaa4, Ssaa4),
        (Fixed(Off), Off, Off),
        (Fixed(Ssaa4), Ssaa4, Ssaa4),
    ] {
        model.quality = preset;
        for (motion, aa) in [(false, still), (true, moving), (false, still)] {
            model.view.mode = Mode::Studio;
            model.prepare_frame(size, motion);
            assert_eq!(model.view.aa, aa);
            assert_eq!(Variant::new(size, &model.view, false).aa, aa);
            model.view.mode = Mode::Scalar;
            assert_eq!(Variant::new(size, &model.view, false).aa, Off);
        }
    }
    let mesh = demo::build("beam")?;
    assert_eq!(mesh.view.lines.mode, LineMode::Mesh);
    assert!(mesh.view.edges > 0.);
    Ok(())
}

#[test]
fn zoom_refines_curves_once_and_preserves_manual_edits() -> Result<()> {
    let mut model = demo::build("coupling")?;
    let size = [760, 620];
    let base = vertex_count(&model);
    let draws = model.scene.draws();
    let flange = draws[0].mesh;
    let original = model.scene.meshes()[flange.index()].vertices().len();
    model.view.camera.zoom *= 5.;
    model.prepare_frame(size, true);
    assert_eq!(vertex_count(&model), base);
    model.prepare_frame(size, false);
    assert!(vertex_count(&model) > base);
    let refined = &model.scene.meshes()[flange.index()];
    assert!(refined.vertices().len() > original);
    let vertices = refined.vertices().as_ptr();
    model.view.camera.azimuth += 0.2;
    model.prepare_frame(size, false);
    assert_eq!(vertices, model.scene.meshes()[flange.index()].vertices().as_ptr());
    assert_eq!(draws.len(), model.scene.draws().len());
    model.quality = QualityPreset::Fixed(Fxaa);
    model.prepare_frame(size, false);
    assert_eq!(vertex_count(&model), base);
    let mut vertex = model.scene.meshes()[flange.index()].vertices()[0];
    vertex.value = 12.5;
    model.scene.mesh_mut(flange).patch(0, &[vertex])?;
    model.quality = QualityPreset::Ultra;
    model.prepare_frame(size, false);
    let edited = model.scene.meshes()[flange.index()].vertices();
    assert_eq!(edited.len(), original);
    assert_eq!(edited[0].value, 12.5);
    Ok(())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "needs a wgpu adapter"]
fn settled_quality_reuses_geometry_and_line_buffers() -> Result<()> {
    use athena_prism::{Renderer, Viewport, capture::Headless};
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut model = demo::build("contours")?;
    let size = [321, 239];
    let mut port = Viewport::default();
    for moving in [true, false, false, true, false] {
        model.prepare_frame(size, moving);
        renderer.render(&model.scene, &model.view, size, &mut port)?;
        let plan = port.plan().unwrap();
        assert!(plan.resources.contains_key("lines"));
        assert_eq!(plan.resources.contains_key("ms_color"), !moving);
        assert_eq!(plan.resources.contains_key("display"), moving);
    }
    let image = gpu.read(&port)?;
    model.prepare_frame(size, false);
    renderer.render(&model.scene, &model.view, size, &mut port)?;
    assert_eq!(port.upload.geometry_bytes, 0);
    assert_eq!(port.upload.line_bytes, 0);
    assert_eq!(image, gpu.read(&port)?);
    Ok(())
}
