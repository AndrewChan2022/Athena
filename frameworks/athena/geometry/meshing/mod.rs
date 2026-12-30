//! Transfer a sampled shallow-water field into an indexed, closed Impulse skin.
//! For fully 3D markers, use Skin::from(athena_impulse::fluid::Surface::reconstruct(...)).
use anyhow::{Result, ensure};
use glam::DVec3;
use athena_impulse::core::snapshot::Skin;

/// Heights are absolute Z values, X varies fastest. The grid is centred on the
/// origin in XY, with a flat bed below the lowest vertex. Winding is outward.
pub fn height_surface(size: [usize; 2], heights: &[f32], step: f64, bed: f64) -> Result<Skin> {
    let [w, h] = size;
    ensure!(w >= 2 && h >= 2 && w.checked_mul(h) == Some(heights.len()), "invalid water grid");
    ensure!(step.is_finite() && step > 0. && bed.is_finite(), "invalid water dimensions");
    let mut skin = Skin::default();
    let n = heights.len();
    for layer in 0..2 {
        for (i, &height) in heights.iter().enumerate() {
            let x = (i % w) as f64 - (w - 1) as f64 * 0.5;
            let y = (i / w) as f64 - (h - 1) as f64 * 0.5;
            let mut z = f64::from(height);
            ensure!(z.is_finite() && z > bed, "water must lie above its bed");
            if layer == 1 {
                z = bed;
            }
            skin.points.push(DVec3::new(x * step, y * step, z));
        }
    }
    for y in 0..h - 1 {
        for x in 0..w - 1 {
            let i = x + w * y;
            let [a, b, c, d] = [i, i + 1, i + w + 1, i + w];
            skin.faces.extend([[a, b, c], [a, c, d]]);
            skin.faces.extend([[a + n, c + n, b + n], [a + n, d + n, c + n]]);
            for (from, to, edge) in
                [(a, b, y == 0), (b, c, x == w - 2), (c, d, y == h - 2), (d, a, x == 0)]
            {
                if edge {
                    skin.faces.extend([[to, from, from + n], [to, from + n, to + n]]);
                }
            }
        }
    }
    Ok(skin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn closed_oriented_water_mesh() -> Result<()> {
        let skin = height_surface([3, 2], &[0., 1., 2., 0., 1., 2.], 0.5, -1.)?;
        let mut edges = BTreeMap::new();
        let mut volume = 0.;
        for [a, b, c] in skin.faces {
            volume += skin.points[a].dot(skin.points[b].cross(skin.points[c])) / 6.;
            for (i, j) in [(a, b), (b, c), (c, a)] {
                assert!(edges.insert((i, j), ()).is_none());
            }
        }
        for &(i, j) in edges.keys() {
            assert!(edges.contains_key(&(j, i)));
        }
        assert!((volume - 1.).abs() < 1e-10);
        assert!(height_surface([3, 2], &[0.; 6], 1., 0.).is_err());
        assert!(height_surface([2, 2], &[0.; 6], 1., -1.).is_err());
        Ok(())
    }
}

#[cfg(all(test, feature = "rt"))]
#[test]
#[ignore = "requires Vulkan ray queries"]
fn marker_surface_reaches_path_tracer() -> Result<()> {
    use crate::Bridge;
    use athena_impulse::{
        core::snapshot::Snapshot,
        fluid::{Surface, Tank},
    };
    use athena_prism::{
        Camera, Material, View,
        capture::Headless,
        raytracing::path::{Bsdf, Environment, Lighting, PathTracer, Settings},
    };
    let gpu = pollster::block_on(Headless::open_rt())?;
    let tank = Tank::new(DVec3::splat(-0.5), DVec3::splat(0.5));
    let particles = tank.block(0.125);
    let mesh = Surface::reconstruct(&particles, tank, 0.125, 0.0625);
    let mut bridge = Bridge::default();
    let id = bridge.add_surface("liquid", Material::paint([255; 3]));
    bridge.publish(&Snapshot {
        surfaces: vec![Skin::from(mesh)],
        ..Default::default()
    })?;
    let mut lighting = Lighting {
        environment: Environment::new([1, 1], vec![[1.; 3]])?,
        ..Default::default()
    };
    lighting.materials.insert(
        id,
        Bsdf::Medium {
            ior: 1.333,
            absorption: [2., 0.4, 0.05],
        },
    );
    let view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.,
        azimuth: -std::f64::consts::FRAC_PI_2,
        elevation: 0.,
        zoom: 1.,
        perspective: false,
    });
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.render(bridge.scene(), &view, [64, 64], Settings::default(), 128)?;
    let image = tracer.read_linear()?;
    let [red, green, blue] = image[32 * 64 + 32];
    assert!(red < green && green < blue && blue > 0.8 && red < 0.4);
    assert_eq!(image[0], [1.; 3]);
    Ok(())
}
