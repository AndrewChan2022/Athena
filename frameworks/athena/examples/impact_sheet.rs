//! The mechanical fixture lives in Impulse. This example only stages and records it.
#[path = "../../../engines/impulse/benchmarks/impact_sheet.rs"]
mod impact_sheet;
use anyhow::{Result, anyhow};
use glam::{DMat4, DVec3, Vec2};
use athena_prism::{Camera, Material, Renderer, View, Viewport, capture::Headless, geometry::solids};
use athena::{Bridge, bead};

fn studio() -> Bridge {
    let mut bridge = Bridge::default();
    let half = Vec2::splat(0.357);
    for (width, z, h, color) in
        [(0.022, -0.014, 0.026, [48, 69, 79]), (0.023, 0.001, 0.003, [223, 164, 77])]
    {
        let outer = solids::rounded_rect(half + width, 0.009);
        let inner = solids::rounded_rect(half, 0.004);
        bridge.add_static(
            "Rim",
            solids::extrude(&outer, &[inner], h, false),
            DMat4::from_translation(DVec3::Z * z),
            Material::metal(color),
        );
    }
    for x in [-0.368, 0.368] {
        for y in [-0.368, 0.368] {
            bridge.add_static(
                "Post",
                solids::extrude(&solids::circle(0.009, 32), &[], 0.20, true),
                DMat4::from_translation(DVec3::new(x, y, -0.12)),
                Material::metal([213, 153, 76]),
            );
        }
    }
    bridge.add_static(
        "Base",
        solids::extrude(&solids::circle(0.59, 128), &[], 0.026, true),
        DMat4::from_translation(-0.233 * DVec3::Z),
        Material::paint([19, 34, 45]),
    );
    bridge.add_surface(
        "Membrane",
        Material {
            roughness: 0.8,
            ..Material::paint([18, 107, 110])
        },
    );
    bridge.add_group("Impactor", solids::sphere(0.078), Material::metal([225, 94, 54]));
    bridge.add_group(
        "Sand",
        bead(),
        Material {
            roughness: 0.8,
            ..Material::paint([247, 198, 120])
        },
    );
    bridge
}

fn main() -> Result<()> {
    let mut experiment = impact_sheet::Experiment::new();
    let gpu = pollster::block_on(Headless::open())?;
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    let mut bridge = studio();
    let mut view = View::new(Camera {
        target: DVec3::new(0.0, 0.0, 0.015),
        radius: 0.433,
        azimuth: -1.16,
        elevation: 0.58,
        zoom: 1.0,
        perspective: true,
    });
    view.shadows = true;
    view.background = [218, 227, 229];
    view.key = [-0.6, -0.55, 0.9];
    std::fs::create_dir_all("target/impact_sheet")?;
    for frame in 0..120 {
        for _ in 0..6 {
            experiment.advance(1).map_err(|e| anyhow!("contact failed {e:?}"))?;
        }
        bridge.publish(&experiment.sample())?;
        renderer.render(bridge.scene(), &view, [1280, 720], &mut port)?;
        gpu.read(&port)?.save(format!("target/impact_sheet/frame-{frame:03}.png"))?;
    }
    Ok(())
}
