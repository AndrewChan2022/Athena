//! Same-camera comparison of constant and image-mapped finishes on Prism CAD.
use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};
use athena_prism::{
    Mesh, Scene,
    capture::Headless,
    raytracing::path::{
        Bsdf, MaterialMaps, PathTracer, Sampling, Settings, TextureEncoding, TextureSet,
    },
    samples::path,
};
use image::{Rgba, RgbaImage};
use std::{f32::consts::TAU, path::Path};

const VIEW: f32 = -1.15;

// Centre lines of a small marking die. Each pair of decimal digits
// describes a point on the die's 5 by 7 grid.
const STAMP: [&[u8]; 10] = [
    &[6, 0, 30, 41, 42, 33, 3],
    &[6, 0, 30, 41, 42, 33, 3, 23, 46],
    &[20, 26],
    &[40, 10, 1, 2, 13, 33, 44, 45, 36, 6],
    &[6, 0, 23, 40, 46],
    &[],
    &[40, 10, 1, 5, 16, 36, 45, 44, 33, 3],
    &[1, 10, 30, 41, 42, 6, 46],
    &[1, 10, 30, 41, 45, 36, 16, 5, 1],
    &[13, 2, 1, 10, 30, 41, 42, 33, 13, 4, 5, 16, 36, 45, 44, 33],
];

fn die_point(code: u8) -> Vec2 {
    Vec2::new(f32::from(code / 10), f32::from(code % 10))
}

fn engraved(x: u32, y: u32) -> bool {
    if (1828..2268).contains(&x) && (40..88).contains(&y) {
        let local = (x - 1828) % 44;
        let p = Vec2::new((local as f32 - 10.) / 6., (y as f32 - 44.) / 6.5);
        for line in STAMP[((x - 1828) / 44) as usize].array_windows::<2>() {
            let a = die_point(line[0]);
            let edge = die_point(line[1]) - a;
            let t = (p - a).dot(edge) / edge.length_squared();
            if p.distance_squared(a + edge * t.clamp(0., 1.)) < 0.15 {
                return true;
            }
        }
        return false;
    }
    if !(1776..2320).contains(&x) && (50..78).contains(&y) {
        return x % 512 < 6;
    }
    false
}

fn noise(x: u32, y: u32) -> f32 {
    let mut seed = x.wrapping_mul(747796405) ^ y.wrapping_mul(2891336453);
    seed = (seed ^ (seed >> 16)).wrapping_mul(2246822519);
    ((seed ^ (seed >> 13)) & 65535) as f32 / 65535.0 - 0.5
}

fn gray(v: f32) -> Rgba<u8> {
    let x = v.round() as u8;
    Rgba([x, x, x, 255])
}

fn finishes(set: &mut TextureSet, dir: &Path) -> Result<MaterialMaps> {
    let mut color = RgbaImage::new(4096, 512);
    let mut rough = color.clone();
    let mut metal = color.clone();
    let mut height = color.clone();
    for (x, y, value) in color.enumerate_pixels_mut() {
        let cut = engraved(x, y);
        let grain = noise(x / 128, y) * 0.42 + noise(0, y) * 0.58;
        let groove = y == 12 || y == 115;
        let shade = if cut {
            52.
        } else if groove {
            145.
        } else {
            237. + 26. * grain
        };
        *value = gray(shade);
        let finish = if cut {
            156.
        } else {
            77. + 66. * grain + 22. * noise(x, y)
        };
        let relief = if cut || groove {
            12.
        } else {
            180. + 43. * grain
        };
        rough.put_pixel(x, y, gray(finish));
        height.put_pixel(x, y, gray(relief));
        let metallic = if cut {
            60.
        } else {
            246.
        };
        metal.put_pixel(x, y, gray(metallic));
    }
    let file = dir.join("finish.png");
    color.save(&file)?;
    Ok(MaterialMaps {
        color: Some(set.load(&file, TextureEncoding::Srgb)?),
        roughness: Some(set.insert(rough, TextureEncoding::Linear)?),
        metallic: Some(set.insert(metal, TextureEncoding::Linear)?),
        bump: Some((set.insert(height, TextureEncoding::Linear)?, 0.0016)),
        ..Default::default()
    })
}

fn race_uv(mesh: &Mesh, outer: bool) -> Vec<[f32; 2]> {
    let mut uv = Vec::with_capacity(mesh.vertices().len());
    for triangle in mesh.vertices().as_chunks::<3>().0 {
        let first = triangle[0].position;
        let reference = first[1].atan2(first[0]);
        let mut top = outer;
        for vertex in triangle {
            top &= vertex.position[2] > 0.449;
        }
        for vertex in triangle {
            let [x, y, z] = vertex.position;
            let angle = y.atan2(x);
            let continuous = angle + TAU * ((reference - angle) / TAU).round();
            let u = (continuous - VIEW) / TAU + 0.5;
            let v = if top {
                (x.hypot(y) - 1.30) / (0.26 * 4.)
            } else if vertex.normal[2].abs() > 0.95 {
                0.35 + (x.hypot(y) - 0.52) * 0.43
            } else {
                0.65 - 0.66 * z
            };
            uv.push([u, v]);
        }
    }
    uv
}

fn materials(scene: &Scene, dir: &Path) -> Result<TextureSet> {
    let mut set = TextureSet::default();
    let maps = finishes(&mut set, dir)?;
    for draw in scene.draws() {
        let name = scene.node(draw.id).name.as_str();
        if matches!(name, "Outer race" | "Inner race") {
            let mesh = &scene.meshes()[draw.mesh.index()];
            set.bind(draw.id, race_uv(mesh, name == "Outer race"), maps)?;
        }
    }
    Ok(set)
}

fn frosted_glass(gpu: &Headless, dir: &Path, samples: u32) -> Result<()> {
    let (mut model, lighting) = path::glass()?;
    let size = [1280, 800];
    model.view.camera.elevation = 0.48;
    model.view.exposure = 0.8;
    model.prepare_frame(size, false);
    let mut overrides = lighting.materials.clone();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let mut set = TextureSet::default();
    let mut mask = RgbaImage::new(1, 512);
    for (_, y, value) in mask.enumerate_pixels_mut() {
        let distance = y.abs_diff(256);
        let roughness = if distance < 56 || (67..74).contains(&distance) {
            119.
        } else {
            11.
        };
        *value = gray(roughness);
    }
    let frost = set.insert(mask, TextureEncoding::Linear)?;
    for draw in model.scene.draws() {
        let name = model.scene.node(draw.id).name.as_str();
        if !matches!(name, "Borosilicate" | "Amber") {
            continue;
        }
        let Bsdf::Medium {
            ior,
            absorption,
        } = overrides[&draw.id]
        else {
            anyhow::bail!("expected nested dielectric");
        };
        overrides.insert(
            draw.id,
            Bsdf::RoughGlass {
                ior,
                absorption,
            },
        );
        if name == "Amber" {
            model.scene.node_mut(draw.id).material.roughness = 0.36;
        } else {
            let mut uv = Vec::new();
            for vertex in model.scene.meshes()[draw.mesh.index()].vertices() {
                uv.push([0.5, 0.5 + 0.5 * vertex.position[2]]);
            }
            set.bind(
                draw.id,
                uv,
                MaterialMaps {
                    roughness: Some(frost),
                    ..Default::default()
                },
            )?;
        }
    }
    for name in ["clear", "frosted"] {
        if name == "frosted" {
            tracer.set_materials(std::mem::take(&mut overrides))?;
            tracer.set_textures(&set)?;
        }
        let settings = Settings {
            bounces: 12,
            ..Default::default()
        };
        tracer.render(&model.scene, &model.view, size, settings, samples)?;
        let film = tracer.read_film()?;
        film.write_png(&dir.join(format!("{name}.png")), &film.spatial(), model.view.exposure)?;
        println!("{name} {samples} spp");
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let folder = match args.next() {
        Some(dir) => dir,
        None => "target/material-studio".into(),
    };
    let samples = match args.next() {
        Some(n) => n.to_string_lossy().parse::<u32>()?,
        None => 256,
    };
    ensure!((8..=4096).contains(&samples), "expected 8 to 4096 spp");
    let dir = Path::new(&folder);
    std::fs::create_dir_all(dir)?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    frosted_glass(&gpu, dir, samples)?;
    let (mut model, lighting) = path::product()?;
    let size = [1440, 960];
    model.view.camera.elevation = 0.73;
    model.view.exposure = 0.62;
    model.view.camera.azimuth = f64::from(VIEW);
    model.prepare_frame(size, false);
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
    tracer.set_sampling(Some(Sampling::Fixed))?;
    let set = materials(&model.scene, dir)?;
    for name in ["constant", "mapped"] {
        if name == "mapped" {
            tracer.set_textures(&set)?;
        }
        let output = tracer.render(&model.scene, &model.view, size, Settings::default(), samples)?;
        let film = tracer.read_film()?;
        let pixels = film.spatial();
        for v in &pixels {
            ensure!(v.is_finite() && v.cmpge(Vec3::ZERO).all(), "invalid radiance");
        }
        film.write_png(&dir.join(format!("{name}.png")), &pixels, model.view.exposure)?;
        println!("{name} {samples} spp, {} BLAS builds", output.stats.blas_builds);
    }
    Ok(())
}
