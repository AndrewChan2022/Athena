//! A pair of fluted vessels. Compare identical lighting with and without
//! actual displaced geometry, internal scattering and brushed clearcoat.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, NodeId, Scene, View,
    capture::Headless,
    geometry::{Surface, solids},
    raytracing::path::{
        Bsdf, Environment, Lighting, MaterialMaps, PathTracer, Rectangle, Sampling, Settings,
        TextureSet, UvMesh,
    },
};
use image::{GrayImage, Luma};
use std::{f32::consts::TAU, path::Path};

fn flutes() -> GrayImage {
    let mut image = GrayImage::new(1024, 256);
    for (x, y, pixel) in image.enumerate_pixels_mut() {
        let u = (x as f32 + 0.5) / 1024.;
        let v = (y as f32 + 0.5) / 256.;
        let end = ((v.min(1. - v) - 0.05) * 12.).clamp(0., 1.);
        let weight = end * end * (3. - 2. * end);
        let rib = 0.5 + 0.5 * (TAU * 36. * u).cos();
        *pixel = Luma([(255. * weight * rib.sqrt()).round() as u8]);
    }
    image
}

fn body(height: f32, sculpt: bool) -> Result<UvMesh> {
    let mesh = solids::lathe(
        &[
            (0.002, 0.),
            (0.62, 0.),
            (0.668, 0.012),
            (0.691, 0.037),
            (0.7, 0.065),
            (0.7, height - 0.065),
            (0.691, height - 0.037),
            (0.66, height - 0.01),
            (0.62, height),
            (0.002, height),
        ],
        128,
    );
    let mut uv = Vec::new();
    for triangle in mesh.vertices().as_chunks::<3>().0 {
        let first = triangle[0].position;
        let mut outer_wall = true;
        for point in triangle {
            let [x, y, _] = point.position;
            outer_wall &= x.hypot(y) > 0.699;
        }
        let angle = first[1].atan2(first[0]);
        for vertex in triangle {
            let [x, y, z] = vertex.position;
            let theta = y.atan2(x);
            let u = ((theta / TAU + ((angle - theta) / TAU).round()) * 128.).round() / 128.;
            // Keep the inner return and horizontal faces out of the fluted region.
            let v = if outer_wall && z > height * 0.5 {
                1.
            } else {
                0.
            };
            uv.push([u, v]);
        }
    }
    let source = UvMesh {
        mesh,
        uv,
    };
    if sculpt {
        return source.displace(&flutes(), 4, 0.034, 0.);
    }
    Ok(source)
}

fn lid(scene: &mut Scene, transform: DMat4, z: f64) -> NodeId {
    let mesh = scene.add_mesh(solids::lathe(
        &[
            (0.001, 0.),
            (0.62, 0.),
            (0.647, 0.009),
            (0.655, 0.024),
            (0.655, 0.157),
            (0.648, 0.17),
            (0.632, 0.18),
            (0.59, 0.18),
            (0.585, 0.176),
            (0.58, 0.18),
            (0.001, 0.18),
        ],
        192,
    ));
    let material = Material {
        metallic: 1.,
        roughness: 0.31,
        ..Material::metal([237, 183, 106])
    };
    scene.add("Brass lid", Some(mesh), None, transform * DMat4::from_translation(DVec3::Z * z), material)
}

fn setup(sculpt: bool) -> Result<(Scene, Lighting, TextureSet)> {
    let mut scene = Scene::default();
    let mut textures = TextureSet::default();
    let mut lighting = Lighting {
        environment: Environment::new([1, 1], vec![[0.085, 0.09, 0.1]])?,
        lights: vec![
            Rectangle {
                center: DVec3::new(-2.8, -1.3, 3.2),
                u: Vec3::Y * 1.7,
                v: Vec3::new(1.8, 0., 2.8),
                radiance: Vec3::new(10., 9.1, 7.9),
            },
            Rectangle {
                center: DVec3::new(0.7, 2.2, 2.9),
                u: Vec3::X * 3.2,
                v: Vec3::new(0., -0.65, 0.9),
                radiance: Vec3::new(14., 12.5, 9.5),
            },
            Rectangle {
                center: DVec3::new(3., -1.6, 1.8),
                u: -Vec3::Y * 0.55,
                v: Vec3::Z * 2.6,
                radiance: Vec3::new(5., 5.5, 6.3),
            },
        ],
        ..Default::default()
    };
    let mut floor = Surface::default();
    floor.flat([
        Vec3::new(-40., -40., 0.),
        Vec3::new(40., -40., 0.),
        Vec3::new(40., 40., 0.),
        Vec3::new(-40., 40., 0.),
    ]);
    let base = scene.add_mesh(floor.finish());
    scene.add(
        "Slate",
        Some(base),
        None,
        DMat4::IDENTITY,
        Material {
            metallic: 0.,
            roughness: 0.45,
            ..Material::paint([58, 58, 61])
        },
    );
    for (origin, scale, h, pigment, absorption) in [
        (DVec3::new(-0.65, 0.17, 0.001), 1., 1.54_f32, [71, 146, 133], [5.8, 1.25, 1.95]),
        (DVec3::new(0.86, -0.28, 0.001), 0.86, 0.96, [218, 163, 103], [0.85, 2.85, 6.2]),
    ] {
        let transform = DMat4::from_translation(origin) * DMat4::from_scale(DVec3::splat(scale));
        let geometry = body(h, sculpt)?;
        let mesh = scene.add_mesh(geometry.mesh);
        let id = scene.add(
            "Mineral",
            Some(mesh),
            None,
            transform,
            Material {
                metallic: 0.,
                roughness: 0.32,
                ..Material::paint(pigment)
            },
        );
        let cap = lid(&mut scene, transform, f64::from(h) + 0.014);
        let collar = scene.add_mesh(solids::ring(0.51, 0.62, 0.014));
        scene.add(
            "Gasket",
            Some(collar),
            None,
            transform * DMat4::from_translation(DVec3::Z * (f64::from(h) + 0.007)),
            Material::paint([36, 24, 17]),
        );
        if sculpt {
            lighting.materials.insert(
                id,
                Bsdf::Subsurface {
                    ior: 1.42,
                    scattering: 5.5,
                    absorption,
                },
            );
            lighting.materials.insert(
                cap,
                Bsdf::Layered {
                    ior: 1.5,
                    clearcoat: 0.32,
                    coat_roughness: 0.19,
                    anisotropy: 0.86,
                    rotation: 0.,
                },
            );
            // U follows the lathe circumferentially, including the 2π seam.
            let draw = scene.draws().into_iter().find(|d| d.id == cap).unwrap();
            let mut uv = Vec::new();
            for tri in scene.meshes()[draw.mesh.index()].vertices().as_chunks::<3>().0 {
                let reference = tri[0].position;
                let start = reference[1].atan2(reference[0]);
                for vertex in tri {
                    let [x, y, z] = vertex.position;
                    let t = y.atan2(x);
                    let u = t / TAU + ((start - t) / TAU).round();
                    uv.push([u, x.hypot(y) - z]);
                }
            }
            textures.bind(cap, uv, MaterialMaps::default())?;
        }
    }
    Ok((scene, lighting, textures))
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let folder = args.next().expect("output directory");
    let dir = Path::new(&folder);
    std::fs::create_dir_all(dir)?;
    let spp = args.next().expect("samples per pixel").to_string_lossy().parse::<u32>()?;
    let width = args.next().expect("width").to_string_lossy().parse::<u32>()?;
    ensure!((8..=4096).contains(&spp) && (320..=3840).contains(&width), "invalid render settings");
    let size = [width, width * 2 / 3];
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut view = View::new(Camera {
        target: DVec3::new(0., 0., 0.75),
        radius: 1.74,
        azimuth: -1.33,
        elevation: 0.43,
        zoom: 1.18,
        perspective: true,
    });
    view.exposure = 0.74;
    for (name, sculpt) in [("plain", false), ("fluted", true)] {
        let (scene, lighting, maps) = setup(sculpt)?;
        let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
        tracer.set_textures(&maps)?;
        tracer.set_sampling(Some(Sampling::Fixed))?;
        let settings = Settings {
            bounces: 20,
            ..Default::default()
        };
        let output = tracer.render(&scene, &view, size, settings, spp)?;
        let film = tracer.read_film()?;
        film.write_png(&dir.join(format!("{name}.png")), &film.spatial(), view.exposure)?;
        println!("{name} {spp} spp, {} triangles", output.stats.triangles);
    }
    Ok(())
}
