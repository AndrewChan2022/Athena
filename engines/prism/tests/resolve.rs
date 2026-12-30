#![cfg(feature = "native")]
use anyhow::Result;
use athena_prism::{AntiAliasing, Mode, Renderer, capture::Headless, samples::demo};

fn decode(code: u8) -> f32 {
    let v = f32::from(code) / 255.;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[test]
#[ignore = "needs a wgpu adapter"]
fn resolve_averages_linear_light_and_scalar_stays_exact() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut model = demo::build("ghost")?;
    let size = [159, 121];
    let inspect = |view: &athena_prism::View| {
        gpu.inspect(&renderer, &model.scene, view, size)
    };
    model.view.aa = AntiAliasing::Ssaa4;
    let data = inspect(&model.view)?;
    assert_eq!(data.buffers["object"].len(), 318 * 242 * 4);
    let high = &data.buffers["supersampled"];
    let low = &data.buffers["output"];
    assert_eq!(high.len(), 4 * low.len());
    assert_eq!(low.len(), 159 * 121 * 4);
    let mut mixed = 0;
    for (i, pixel) in low.as_chunks::<4>().0.iter().enumerate() {
        let origin = (i / 159 * 636 + (i % 159) * 2) * 4;
        for channel in 0..3 {
            let samples = [0, 1, 318, 319].map(|offset| {
                decode(high[origin + offset * 4 + channel])
            });
            let average = samples.iter().sum::<f32>() * 0.25;
            if (samples[0] - average).abs() > 0.05 {
                mixed += 1;
            }
            assert!((decode(pixel[channel]) - average).abs() < 0.005);
        }
    }
    assert!(mixed > 100);
    model.view.mode = Mode::Scalar;
    let exact = inspect(&model.view)?;
    assert!(!exact.buffers.contains_key("supersampled"));
    model.view.aa = AntiAliasing::Off;
    assert_eq!(exact.buffers, inspect(&model.view)?.buffers);
    Ok(())
}
