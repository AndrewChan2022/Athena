//! Offline Prism frame server for tools/orbit. Reads a verified shot list and writes raw RGBA.
#[path = "orbit/partition.rs"]
mod partition;
use anyhow::{Context, Result, ensure};
use glam::{DMat4, DVec3};
use athena_prism::{
    AntiAliasing, Camera, Material, NodeId, Renderer, Scene, View, Viewport,
    capture::Headless,
    geometry::{
        hex::{Attribute, Volume},
        solids,
    },
};
use std::{
    collections::BTreeSet,
    env, fs,
    io::{self, Write},
    path::Path,
    str::SplitWhitespace,
};

struct Fields<'a>(SplitWhitespace<'a>);

impl<'a> Fields<'a> {
    fn word(&mut self) -> Result<&'a str> {
        self.0.next().context("missing shot field")
    }

    fn number(&mut self) -> Result<f64> {
        Ok(self.word()?.parse()?)
    }

    fn vector(&mut self) -> Result<DVec3> {
        Ok(DVec3::new(self.number()?, self.number()?, self.number()?))
    }
}

struct Part {
    cad: NodeId,
    skin: NodeId,
    center: DVec3,
    origin: DVec3,
    offset: DVec3,
    finish: Material,
}

struct Sector {
    part: Option<usize>,
    node: NodeId,
    origin: DVec3,
    outward: DVec3,
}

fn sectors(scene: &mut Scene, volume: &Volume, center: DVec3) -> Result<Vec<Sector>> {
    let mut result = Vec::new();
    let groups: BTreeSet<_> = volume.cells.iter().map(|c| {
        c.group
    }).collect();
    for group in groups {
        let (origin, mesh) = volume.skin(Attribute::Region, |c| {
            c.group == group
        })?;
        let radial = mesh.bounds().center() + origin - center;
        let outward = DVec3::new(radial.x, radial.y, 0.).normalize();
        let id = scene.add_mesh(mesh);
        let color = if group % 2 == 0 {
            [49, 195, 218]
        } else {
            [166, 228, 235]
        };
        let node = scene.add("Sector", Some(id), None, DMat4::IDENTITY, Material::paint(color));
        result.push(Sector {
            part: None,
            node,
            origin: origin - center,
            outward,
        });
    }
    Ok(result)
}

fn load(
    scene: &mut Scene,
    root: &Path,
    scratch: &Path,
    input: &mut Fields,
) -> Result<(Vec<Part>, Vec<Sector>)> {
    let count: usize = input.word()?.parse()?;
    let focus = input.word()?;
    let industrial = focus.starts_with("drive:");
    let mut parts = Vec::new();
    let mut blocks = Vec::new();
    for _ in 0..count {
        let key = input.word()?;
        ensure!(key.as_bytes().iter().all(u8::is_ascii_alphanumeric), "invalid key");
        let center = input.vector()?;
        let offset = input.vector()?;
        let inner = input.number()? as f32;
        let outer = input.number()? as f32;
        let height = input.number()? as f32;
        let finish = match input.word()? {
            "copper" => Material::metal([238, 127, 65]),
            "gold" => Material::metal([255, 181, 69]),
            "ink" => Material::metal([63, 88, 119]),
            "steel" => Material::metal([185, 204, 225]),
            _ => anyhow::bail!("bad finish"),
        };
        let cad_mesh = if industrial {
            partition::cad(&fs::read(scratch.join(format!("{key}.tri")))?)?
        } else if inner > 0. {
            let z = height * 0.5;
            solids::lathe(&[(inner, -z), (outer, -z), (outer, z), (inner, z)], 160)
        } else {
            solids::extrude(&solids::circle(outer, 96), &[], height, true)
        };
        let id = scene.add_mesh(cad_mesh);
        let cad = scene.add(key, Some(id), None, DMat4::IDENTITY, finish);
        let volume = Volume::read(&fs::read(root.join(key).join("execution/structured.msh"))?)?;
        let expected: usize = input.word()?.parse()?;
        ensure!(volume.cells.len() == expected, "Hex8 mismatch {key}");
        let (origin, mesh) = volume.skin(Attribute::Region, |_| {
            true
        })?;
        ensure!(
            origin.distance(center)
                < if industrial {
                    0.2
                } else {
                    1e-4
                },
            "STEP and mesh placement mismatch {key}"
        );
        let id = scene.add_mesh(mesh);
        let skin = scene.add(key, Some(id), None, DMat4::IDENTITY, finish);
        if industrial && focus[6..].split(',').any(|id| {
            id == key
        }) {
            let samples = fs::read(root.join(key).join("execution/blocks.bin"))?;
            blocks.extend(partition::blocks(scene, &samples, center, parts.len())?);
        } else if key == focus {
            blocks = sectors(scene, &volume, center)?;
        }
        parts.push(Part {
            cad,
            skin,
            center,
            origin,
            offset,
            finish,
        });
    }
    ensure!(!blocks.is_empty(), "focus part missing");
    Ok((parts, blocks))
}

fn pose(scene: &mut Scene, parts: &[Part], blocks: &[Sector], input: &mut Fields) -> Result<View> {
    let azimuth = input.number()?;
    let elevation = input.number()?;
    let radius = input.number()?;
    let shift = input.number()?;
    let explosion = input.number()?;
    let detail = input.number()?;
    let edges = input.number()? as f32;
    let state_word = input.word()?;
    let (states, focus) = if state_word == "target" {
        let center = input.vector()?;
        (input.word()?.as_bytes(), center)
    } else {
        (state_word.as_bytes(), DVec3::ZERO)
    };
    ensure!(parts.len() == states.len(), "bad frame");
    for (p, state) in parts.iter().zip(states) {
        let offset = p.offset * explosion;
        let cad = scene.node_mut(p.cad);
        cad.local = DMat4::from_translation(p.center + offset);
        cad.visible = detail < 0. && matches!(*state, b'C' | b'W' | b'A');
        if *state == b'S' {
            cad.visible = true;
            cad.local = DMat4::IDENTITY;
        }
        cad.material = match *state {
            b'W' => Material::metal([88, 108, 134]),
            b'A' => Material::paint([255, 161, 47]),
            _ => p.finish,
        };
        let mesh = scene.node_mut(p.skin);
        mesh.local = DMat4::from_translation(p.origin + offset);
        mesh.visible = detail < 0. && matches!(*state, b'M' | b'V');
        if *state == b'H' {
            mesh.visible = true;
            mesh.local = DMat4::from_translation(p.origin - p.center);
        }
        mesh.material = match *state {
            b'M' => Material::paint([255, 177, 60]),
            _ => {
                let color = match p.finish.color {
                    [63, 88, 119] => [70, 137, 175],
                    [238, 127, 65] => [43, 213, 206],
                    [255, 181, 69] => [118, 237, 205],
                    _ => [160, 218, 236],
                };
                Material::paint(color)
            }
        };
    }
    for b in blocks {
        let node = scene.node_mut(b.node);
        node.visible = detail >= 0. && b.part.is_none_or(|i| {
            states[i] == b'B'
        });
        node.local = DMat4::from_translation(b.origin + b.outward * detail);
    }
    let right = DVec3::new(-azimuth.sin(), azimuth.cos(), 0.);
    let camera = Camera {
        target: focus - right * shift * radius,
        radius,
        azimuth,
        elevation,
        zoom: 1.,
        perspective: false,
    };
    let mut view = View::new(camera);
    view.shadows = true;
    view.key = (camera.axis() + DVec3::Z * 1.4 - right * 0.85).normalize().as_vec3().to_array();
    view.background = [8, 15, 25];
    view.edges = edges;
    view.lines.opacity = 0.72;
    view.lines.color = [2, 28, 50];
    Ok(view)
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let root = args.next().context("provide recording folder")?;
    let shot_file = args.next().context("provide shot list")?;
    let (ultra, cinematic) = match args.next() {
        Some(flag) if flag == "--cinematic" => (true, true),
        Some(flag) if flag == "--ultra" => (true, false),
        Some(_) => anyhow::bail!("expected --ultra or --cinematic"),
        None => (false, false),
    };
    ensure!(args.next().is_none(), "unexpected arguments");
    let shots = fs::read_to_string(&shot_file)?;
    let scratch = Path::new(&shot_file).parent().context("missing shot directory")?;
    let mut input = Fields(shots.split_whitespace());
    let size = [input.word()?.parse()?, input.word()?.parse()?];
    let frames: usize = input.word()?.parse()?;
    let mut scene = Scene::default();
    let (parts, blocks) = load(&mut scene, Path::new(&root), scratch, &mut input)?;
    let gpu = pollster::block_on(Headless::open())?;
    eprintln!("Prism / {} / {frames} frames", gpu.info.name);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    let mut stdout = io::stdout().lock();
    for _ in 0..frames {
        let mut view = pose(&mut scene, &parts, &blocks, &mut input)?;
        if ultra {
            view.aa = AntiAliasing::Ssaa4;
            if size[0] == 3840 || size == [1920, 1920] {
                view.edges *= 2.;
            }
            view.lines.opacity = 0.82;
            if cinematic {
                view.lines.fade_below_px = 3.;
            }
            view.exposure = 0.79;
            let az = view.camera.azimuth;
            let right = DVec3::new(-az.sin(), az.cos(), 0.);
            view.key =
                (view.camera.axis() * 0.55 + DVec3::Z - right * 1.15).normalize().as_vec3().to_array();
        }
        renderer.render(&scene, &view, size, &mut port)?;
        stdout.write_all(&gpu.read(&port)?)?;
    }
    Ok(())
}
