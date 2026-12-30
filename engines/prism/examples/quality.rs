//! Reproduce the close-up in docs/anti-aliasing.md with the same camera for each preset.
use anyhow::Result;
use athena_prism::{AntiAliasing, QualityPreset, Renderer, Viewport, capture::Headless, samples::demo};

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut model = demo::build("coupling")?;
    let mut port = Viewport::default();
    let camera = &mut model.view.camera;
    let size = [674, 540];
    camera.target.z = 0.8975;
    // The retaining ring has radius 0.745. Show it at 530 pixels across.
    camera.zoom = camera.radius * 530. / (0.745 * f64::from(size[1]));
    std::fs::create_dir_all("target/quality")?;
    for preset in
        [QualityPreset::Fixed(AntiAliasing::Fxaa), QualityPreset::Quality, QualityPreset::Ultra]
    {
        model.quality = preset;
        model.prepare_frame(size, false);
        renderer.render(&model.scene, &model.view, size, &mut port)?;
        let file = format!("target/quality/rim-{}.png", preset.name());
        gpu.read(&port)?.save(&file)?;
        if preset == QualityPreset::Quality {
            // Hold the refined triangles fixed to isolate the sampling change.
            let mut previous = model.view;
            previous.aa = AntiAliasing::Ssaa4;
            renderer.render(&model.scene, &previous, size, &mut port)?;
            gpu.read(&port)?.save("target/quality/rim-ssaa4.png")?;
        }
        println!("{file} · {} triangles", port.upload.triangles);
    }
    Ok(())
}
