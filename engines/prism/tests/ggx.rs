#![cfg(feature = "desktop")]
use anyhow::Result;
use glam::{DMat4, Vec3};
use half::f16;
use athena_prism::{
    AntiAliasing, Camera, Material, Renderer, Scene, View, capture::Headless, geometry::Surface,
};

#[test]
#[ignore = "requires a wgpu adapter"]
fn aligned_highlights_follow_the_ggx_peak_before_tone_mapping() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut scene = Scene::default();
    let mut plate = Surface::default();
    plate.flat([
        Vec3::new(-1., -1., 0.),
        Vec3::new(1., -1., 0.),
        Vec3::new(1., 1., 0.),
        Vec3::new(-1., 1., 0.),
    ]);
    let mesh = scene.add_mesh(plate.finish());
    let id = scene.add("Plate", Some(mesh), None, DMat4::IDENTITY, Material::paint([0; 3]));
    let mut view = View::new(Camera::fit(scene.bounds()));
    view.camera.azimuth = 0.;
    view.camera.elevation = 0.8_f64.asin();
    view.ao = false;
    view.shadows = false;
    view.edges = 0.;
    for aa in [AntiAliasing::Msaa4, AntiAliasing::Off] {
        view.aa = aa;
        let forward = aa == AntiAliasing::Msaa4;
        let mut previous = f64::INFINITY;
        for roughness in [0.05_f32, 0.07, 0.10, 0.12, 0.24, 0.4] {
            let material = &mut scene.node_mut(id).material;
            material.roughness = roughness;
            material.metallic = 0.;
            let read = |light: [f32; 3]| -> Result<f64> {
                let mut sample = view;
                sample.key = light;
                let frame = gpu.inspect(&renderer, &scene, &sample, [32, 32])?;
                let (name, stride) = if forward {
                    ("ms_color", 64)
                } else {
                    ("base", 32)
                };
                let offset = (stride / 2 * stride + stride / 2) * 8;
                let bytes = &frame.buffers[name];
                Ok(f16::from_le_bytes([bytes[offset], bytes[offset + 1]]).to_f64())
            };
            // Black dielectric eliminates diffuse. Subtract the same IBL with the
            // key behind the plate, then factor out the remaining BRDF terms.
            let ambient = read([0., 0., -1.])?;
            let direct = read([-0.6, 0., 0.8])? - ambient;
            let r = if forward {
                f64::from(roughness)
            } else {
                f16::from_f32(roughness).to_f64()
            };
            let g = 0.8 / (0.8 + 0.2 * (r + 1.).powi(2) / 8.);
            let f = 0.04 + 0.96 * 0.2_f64.powi(5);
            let peak = direct * (4. * 0.8) / (2.15 * f * g * g);
            let expected = 1. / (std::f64::consts::PI * r.powi(4));
            println!("{aa:?} r={roughness} measured={peak:.3} reference={expected:.3}");
            assert!((peak / expected - 1.).abs() < 0.01);
            assert!(peak < previous);
            previous = peak;
        }
    }
    Ok(())
}
