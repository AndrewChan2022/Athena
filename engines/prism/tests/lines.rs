#![cfg(all(feature = "native", not(target_arch = "wasm32")))]
use anyhow::Result;
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    AntiAliasing, Camera, LineMode, Material, Mode, Renderer, Scene, Vertex, View, Viewport,
    capture::Headless, geometry::Surface, gpu::schedule::Variant, samples::demo,
};

fn frontal() -> View {
    let mut v = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: 0.,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    });
    v.mode = Mode::Scalar;
    v.edges = 0.3;
    v
}

fn triangle(mark: bool) -> Surface {
    let mut s = Surface::default();
    let vertices = [
        Vec3::new(0., -0.75, 0.),
        Vec3::new(0., 0.75, 0.),
        Vec3::new(0., 0., 0.8),
    ].map(|point| {
        Vertex::new(point, Vec3::X)
    });
    s.triangle(vertices, [false, false, mark]);
    s
}

#[test]
fn overlay_order_and_optional_resources() -> Result<()> {
    let mut v = frontal();
    for mode in [Mode::Scalar, Mode::Studio] {
        v.mode = mode;
        for aa in [AntiAliasing::Off, AntiAliasing::Fxaa, AntiAliasing::Ssaa4] {
            v.aa = aa;
            let plan = Variant::new([141, 105], &v, true).compile()?;
            let life = &plan.resources;
            assert!(life["lines"].first < life["output"].first);
            assert!(life["depth"].last >= life["lines"].first);
            assert_eq!(life["lines"].last, life["surface"].last);
            assert_ne!(life["lines"].slot, life["surface"].slot);
            assert_eq!(life.contains_key("display"), mode == Mode::Studio && aa == AntiAliasing::Fxaa);
            assert_eq!(life.contains_key("supersampled"), mode == Mode::Studio && aa == AntiAliasing::Ssaa4);
        }
    }
    v.lines.mode = LineMode::Legacy;
    assert!(Variant::new([141,105], &v, false).compile()?.slot("lines").is_none());
    Ok(())
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn coverage_is_stable_across_pixel_phase_rotation_and_depth() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mesh = scene.add_mesh(triangle(true).finish());
    let paint = Material::paint([140, 172, 194]);
    let id = scene.add("edge", Some(mesh), None, DMat4::IDENTITY, paint);
    let mut v = frontal();
    // 256/2 * 1.5 = 192 px. The round ends add a small amount of area.
    let mut worst = 0.0_f32;
    for width in [0.36, 0.9, 2.0] {
        v.edges = width * 0.5;
        for angle in [0., 0.18, 0.55, std::f64::consts::FRAC_PI_4, 1.4] {
            for offset in [0., 0.25, 0.5] {
                scene.node_mut(id).local = DMat4::from_rotation_x(angle)
                    * DMat4::from_translation(DVec3::Z * (offset / 128.));
                let frame = gpu.inspect(&renderer, &scene, &v, [256, 256])?;
                let area: f32 = frame.buffers["lines"].as_chunks::<4>().0.iter().map(|p| {
                    f32::from(p[0]) / 255.
                }).sum();
                let error = (area / 192. - width).abs();
                worst = worst.max(error);
                assert!(error < 0.065, "width {width}, angle {angle}, phase {offset}, error {error}");
            }
        }
    }
    println!("worst mean stroke width error including caps: {worst:.4} px");
    scene.node_mut(id).local = DMat4::IDENTITY;
    let cover = scene.add_mesh(triangle(false).finish());
    let hide = DMat4::from_translation(DVec3::new(0.4, 0., -0.2));
    scene.add("foreground", Some(cover), None, hide, paint);
    let visible = gpu.inspect(&renderer, &scene, &v, [256, 256])?;
    v.lines.hidden = true;
    let dashed = gpu.inspect(&renderer, &scene, &v, [256, 256])?;
    let mut dashes = 0;
    for x in 80..176 {
        let pixel = 4 * (128 * 256 + x);
        assert_eq!(visible.buffers["lines"][pixel], 0);
        assert_eq!(visible.buffers["lines"][pixel + 1], 0);
        assert_eq!(dashed.buffers["lines"][pixel], 0);
        if dashed.buffers["lines"][pixel + 1] > 0 {
            dashes += 1;
        }
    }
    assert!((20..80).contains(&dashes));
    Ok(())
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn projected_spacing_fades_only_interior_mesh_lines() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mut surface = Surface::default();
    // Two columns, each four pixels wide, share a long edge. Measuring edge
    // length instead of perpendicular spacing would leave that line unchanged.
    for i in [-1, 0] {
        let y = i as f32 / 32.;
        let next = y + 1. / 32.;
        surface.flat([
            Vec3::new(0., y, -0.6),
            Vec3::new(0., next, -0.6),
            Vec3::new(0., next, 0.6),
            Vec3::new(0., y, 0.6),
        ]);
    }
    let mesh = scene.add_mesh(surface.finish());
    scene.add("columns", Some(mesh), None, DMat4::IDENTITY, Material::paint([120, 201, 224]));
    let mut v = frontal();
    v.mode = Mode::Studio;
    v.aa = AntiAliasing::Ssaa4;
    let size = [256, 256];
    let original = gpu.inspect(&renderer, &scene, &v, size)?;
    v.lines.fade_below_px = 8.;
    let faded = gpu.inspect(&renderer, &scene, &v, size)?;
    let coverage = |mask: &[u8], x: usize| {
        mask[4 * (256 * 512 + x)]
    };
    let full = &original.buffers["lines"];
    let soft = &faded.buffers["lines"];
    assert!(coverage(soft, 256) > 0 && coverage(soft, 256) < coverage(full, 256));
    assert!(coverage(full, 248) > 0);
    assert_eq!(coverage(full, 248), coverage(soft, 248));
    assert_eq!(original.buffers["depth"], faded.buffers["depth"]);
    v.lines.fade_below_px = 3.;
    let resolved = gpu.inspect(&renderer, &scene, &v, size)?;
    assert_eq!(full, &resolved.buffers["lines"]);
    Ok(())
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn field_identity_cache_and_feature_filter() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut m = demo::build("beam")?;
    let size = [319, 241];
    let mut port = Viewport::default();
    renderer.render(&m.scene, &m.view, size, &mut port)?;
    assert!(port.upload.line_bytes > 0);
    m.view.camera.azimuth += 0.15;
    renderer.render(&m.scene, &m.view, size, &mut port)?;
    assert_eq!(port.upload.line_bytes, 0);
    let full = gpu.inspect(&renderer, &m.scene, &m.view, size)?;
    m.view.lines.mode = LineMode::Features;
    let feature = gpu.inspect(&renderer, &m.scene, &m.view, size)?;
    let energy = |bytes: &[u8]| -> u64 {
        bytes.iter().step_by(4).copied().map(u64::from).sum()
    };
    let contour = energy(&feature.buffers["lines"]);
    assert!(contour > 0 && contour * 2 < energy(&full.buffers["lines"]));
    m.view.edges = 0.;
    let off = gpu.inspect(&renderer, &m.scene, &m.view, size)?;
    for name in ["base", "depth", "object", "flags"] {
        assert_eq!(full.buffers[name], off.buffers[name]);
    }
    assert_eq!(full.buffers["surface"], off.buffers["output"]);
    assert_ne!(full.buffers["output"], off.buffers["output"]);
    m.view.edges = 0.5;
    m.view.field.threshold = -1.;
    let cut = gpu.inspect(&renderer, &m.scene, &m.view, size)?;
    assert_eq!(energy(&cut.buffers["lines"]), 0);
    Ok(())
}
