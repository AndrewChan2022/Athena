use super::super::Corner;
use super::*;
use anyhow::Result;
use glam::Vec3;
use athena_prism::capture::Headless;
use impulse_fields::compute::{download, upload};
use std::collections::{HashMap, HashSet};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Track {
    position: [f32; 3],
    uv: u32,
    normal: u32,
    mask: u32,
    identity: [u32; 2],
}

const SIDE: u32 = 32;
const COUNT: u32 = SIDE.pow(3);

struct Shot {
    cells: Kernel,
    emit: Kernel,
    layout: Buffer,
    raw: Buffer,
    tracked: Buffer,
    graph: Topology,
}

struct Frame {
    x: f32,
    back: f32,
    length: f32,
    detached: bool,
    confidence: f32,
}

struct Mesh {
    vertices: Vec<Corner>,
    tracks: Vec<Track>,
    components: usize,
    faces: usize,
    reused: usize,
}

// Check the actual triangle soup, including the chosen diagonal and winding.
// Every directed edge needs exactly one opposite edge in these closed shapes.
fn components(triangles: &[Corner]) -> usize {
    let mut directed = HashSet::new();
    let mut graph = HashMap::new();
    let (faces, remainder) = triangles.as_chunks::<3>();
    assert!(remainder.is_empty());
    for tri in faces {
        for i in 0..3 {
            let a = tri[i].position.map(f32::to_bits);
            let b = tri[(i + 1) % 3].position.map(f32::to_bits);
            assert_ne!(a, b);
            assert!(directed.insert((a, b)));
            graph.entry(a).or_insert_with(Vec::new).push(b);
        }
    }
    for &(a, b) in &directed {
        assert!(directed.contains(&(b, a)));
    }
    let mut count = 0;
    while let Some(&start) = graph.keys().next() {
        count += 1;
        let mut stack = vec![start];
        while let Some(p) = stack.pop() {
            if let Some(neighbours) = graph.remove(&p) {
                stack.extend(neighbours);
            }
        }
    }
    count
}

impl Shot {
    fn new(d: &Device) -> Self {
        let shader = athena::geometry::reconstruction::RECONSTRUCT;
        let parameters = [SIDE, SIDE, SIDE, 1f32.to_bits(), 0, 0, 0, 16f32.to_bits()];
        let layout = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Filament topology fixture"),
            contents: bytemuck::cast_slice(&parameters),
            usage: BufferUsages::UNIFORM,
        });
        Self {
            cells: Kernel::new(d, shader, "cells"),
            emit: Kernel::new(d, shader, "emit"),
            layout,
            raw: buffer(d, u64::from(COUNT) * 32),
            tracked: buffer(d, u64::from(COUNT) * 32),
            graph: Topology::new(d, COUNT),
        }
    }

    fn sample(&self, gpu: &Headless, phase: f32, frame: Frame) -> Mesh {
        let d = &gpu.device;
        let mut samples = Vec::new();
        for i in 0..COUNT {
            let p = Vec3::new((i % SIDE) as f32, (i / SIDE % SIDE) as f32, (i / SIDE.pow(2)) as f32);
            let start = Vec3::new(frame.x, 15.21, 5.14);
            let end = start + frame.length * Vec3::Z;
            let tip = end + 1.45 * Vec3::Z;
            let top = if frame.detached {
                end.z - 5.
            } else {
                end.z
            };
            let on_axis = start.with_z(p.z.clamp(start.z, top));
            let distance = (p.distance(on_axis) - 1.44).min(p.distance(tip) - 2.27);
            let density = (0.5 - 0.3 * distance).clamp(0., 1.);
            samples.push([10. - frame.x, 0., 0., density]);
        }
        let field = upload(d, &samples);
        let motion = upload(d, &vec![[frame.back, 0., 0., frame.confidence]; COUNT as usize]);
        let quads = upload(d, &[0u32]);
        let triangles = buffer(d, 4096 * 192);
        let mut e = d.create_command_encoder(&Default::default());
        let grid = (0, &self.layout);
        self.cells.dispatch(d, &mut e, COUNT, &[grid, (1, &field), (2, &self.raw)]);
        self.graph.encode(
            d,
            &mut e,
            Sample {
                layout: &self.layout,
                field: &field,
                motion: &motion,
                raw: &self.raw,
                tracked: &self.tracked,
                phase,
            },
        );
        self.emit.dispatch(
            d,
            &mut e,
            COUNT,
            &[grid, (1, &field), (3, &self.tracked), (4, &triangles), (5, &quads)],
        );
        gpu.queue.submit([e.finish()]);
        let faces = download::<u32>(d, &gpu.queue, &quads, 1)[0] as usize;
        let vertices = download::<Corner>(d, &gpu.queue, &triangles, 6 * faces);
        let tracks: Vec<_> = download::<Track>(d, &gpu.queue, self.graph.candidate(), COUNT as usize)
            .into_iter()
            .filter(|v| {
                v.mask != 0
            })
            .collect();
        let mut identities = HashSet::new();
        let mut reused = 0;
        for track in &tracks {
            assert!(identities.insert(track.identity), "one parent claimed twice");
            assert!(Vec3::from(track.position).is_finite());
            reused += ((track.mask >> 12) & 7).count_ones() as usize;
        }
        Mesh {
            components: components(&vertices),
            vertices,
            tracks,
            faces,
            reused,
        }
    }
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn moving_stretching_and_pinching_preserve_only_surviving_faces() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut shot = Shot::new(&gpu.device);
    let initial = Frame {
        x: 10.12,
        back: 0.,
        length: 13.,
        detached: false,
        confidence: 0.,
    };
    let first = shot.sample(&gpu, 0., initial);
    assert_eq!(first.components, 1);
    assert_eq!(first.reused, 0);
    shot.graph.commit();

    let shifted = shot.sample(
        &gpu,
        1.,
        Frame {
            x: 13.12,
            back: -3.,
            length: 13.,
            detached: false,
            confidence: 1.,
        },
    );
    assert_eq!(shifted.faces, first.faces);
    assert_eq!(shifted.tracks.len(), first.tracks.len());
    assert_eq!(shifted.reused, first.faces);
    for (a, b) in first.tracks.iter().zip(&shifted.tracks) {
        assert_eq!(a.identity, b.identity);
        assert_eq!(a.mask & 4095, b.mask & 4095);
    }
    shot.graph.commit();

    let stretched = shot.sample(
        &gpu,
        2.,
        Frame {
            x: 13.45,
            back: -0.33,
            length: 16.,
            detached: false,
            confidence: 1.,
        },
    );
    assert_eq!(stretched.components, 1);
    // Cross-section sampling can lose an entire ring as the axis moves.
    // Check physical tip motion independently of the tessellation count.
    let top = |mesh: &Mesh| {
        mesh.tracks.iter().map(|v| {
            v.position[2]
        }).fold(f32::NEG_INFINITY, f32::max)
    };
    assert!((top(&stretched) - top(&shifted) - 3.).abs() < 0.25);
    assert!(stretched.reused < stretched.faces);
    eprintln!("stretch {} of {} faces", stretched.reused, stretched.faces);
    assert!(stretched.reused > shifted.faces / 3);
    shot.graph.commit();

    let split = shot.sample(
        &gpu,
        3.,
        Frame {
            x: 13.45,
            back: 0.,
            length: 16.,
            detached: true,
            confidence: 1.,
        },
    );
    assert_eq!(split.components, 2);
    assert!(split.reused > split.faces / 2 && split.reused < split.faces);
    for z in [8., 23.] {
        assert!(
            split
                .tracks
                .iter()
                .any(|v| {
                    (v.position[2] - z).abs() < 1. && v.identity[0] != 3f32.to_bits()
                })
        );
    }
    eprintln!(
        "inherited faces translated {}/{}, stretched {}/{}, split {}/{}",
        shifted.reused, shifted.faces, stretched.reused, stretched.faces, split.reused, split.faces
    );
    shot.graph.commit();

    // A preview with a reattached bridge cannot mutate committed history.
    let preview = shot.sample(
        &gpu,
        3.5,
        Frame {
            x: 13.45,
            back: 0.,
            length: 16.,
            detached: false,
            confidence: 1.,
        },
    );
    assert_eq!(preview.components, 1);
    assert!(preview.reused > 0 && preview.reused < preview.faces);
    let repeat = shot.sample(
        &gpu,
        4.,
        Frame {
            x: 13.45,
            back: 0.,
            length: 16.,
            detached: true,
            confidence: 1.,
        },
    );
    assert_eq!(repeat.components, 2);
    assert_eq!(repeat.reused, split.faces);
    for (a, b) in split.tracks.iter().zip(&repeat.tracks) {
        assert_eq!(a.identity, b.identity);
    }

    let reset = shot.sample(
        &gpu,
        5.,
        Frame {
            x: 13.45,
            back: 0.,
            length: 16.,
            detached: true,
            confidence: 0.,
        },
    );
    assert_eq!(reset.reused, 0);
    assert!(reset.tracks.iter().all(|v| {
        v.identity[0] == 5f32.to_bits()
    }));
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn real_crown_carries_unique_identities_across_output_frames() -> Result<()> {
    use super::super::{COUNT as N, Liquid, Surface};
    use athena_prism::NodeId;
    use impulse_fields::grid::Method;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut liquid = Liquid::new(&gpu, Method::Flip(0.94));
    let mut surface = Surface::new(&gpu.device, &liquid);
    let mut previous = HashSet::new();
    let mut prior_faces = HashSet::new();
    // In the initial slow-motion interval the 48 fps output advances
    // three solver ticks per frame. Compare their upper endpoint graphs.
    for phase in [96.25, 99.25, 102.25] {
        surface.advance(&gpu, &mut liquid, phase)?;
        surface.publish(&gpu, &liquid, NodeId(0), phase)?;
        let graph = download::<Track>(&gpu.device, &gpu.queue, surface.tracks(), N as usize);
        let mut current = HashSet::new();
        let mut faces = 0;
        let mut reused = 0;
        let mut triangles = HashSet::new();
        let [x, y, _] = super::super::SIZE.map(|n| {
            n as usize
        });
        let strides = [1, x, x * y];
        for (i, track) in graph.iter().enumerate() {
            if track.mask == 0 || track.position[2] < 0.08 {
                continue;
            }
            assert!(current.insert(track.identity));
            let active = (track.mask >> 6) & 7;
            let inherited = (track.mask >> 12) & 7;
            assert_eq!(inherited & !active, 0);
            faces += active.count_ones();
            reused += inherited.count_ones();
            for axis in 0..3 {
                if active & (1 << axis) == 0 {
                    continue;
                }
                let b = strides[(axis + 1) % 3];
                let c = strides[(axis + 2) % 3];
                let quad = [i, i - b, i - b - c, i - c];
                if quad.iter().any(|&j| {
                    graph[j].mask == 0
                }) {
                    continue;
                }
                let mut ids = quad.map(|j| {
                    graph[j].identity
                });
                if track.mask & (512 << axis) != 0 {
                    ids.rotate_left(1);
                }
                for mut tri in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                    tri.sort_unstable();
                    assert!(triangles.insert(tri));
                }
            }
        }
        assert!(faces > 100 && reused > faces * 3 / 4);
        let common = current.intersection(&previous).count();
        eprintln!(
            "crown {phase} shared ids {common}/{}, inherited checkpoint faces {reused}/{faces}",
            current.len()
        );
        if !previous.is_empty() {
            assert!(common > current.len() / 2);
        }
        let shared_triangles = triangles.intersection(&prior_faces).count();
        eprintln!("output pair has {shared_triangles}/{} identical triangles", triangles.len());
        if !prior_faces.is_empty() {
            assert!(shared_triangles > triangles.len() / 4);
        }
        prior_faces = triangles;
        previous = current;
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn relaxation_cannot_resurrect_cells_from_an_older_projection() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let shader = athena::geometry::reconstruction::RECONSTRUCT;
    let relax = Kernel::new(d, shader, "relax");
    let shot = Shot::new(d);
    let stale = Corner {
        position: [2., 2., 8.],
        uv: 0,
        normal: [0., 0., 1.],
        label: 63,
    };
    let old = upload(d, &vec![stale; COUNT as usize]);
    let mut e = d.create_command_encoder(&Default::default());
    e.clear_buffer(&shot.raw, 0, None);
    let layout = (0, &shot.layout);
    relax.dispatch(d, &mut e, COUNT, &[layout, (2, &old), (3, &shot.raw)]);
    relax.dispatch(d, &mut e, COUNT, &[layout, (2, &shot.raw), (3, &old)]);
    gpu.queue.submit([e.finish()]);
    for v in download::<Corner>(d, &gpu.queue, &shot.raw, COUNT as usize) {
        assert_eq!(v.label, 0);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn emitted_indices_follow_the_previous_diagonal_on_a_surviving_quad() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut shot = Shot::new(&gpu.device);
    let stationary = || Frame {
        x: 11.12,
        back: 0.,
        length: 13.,
        detached: false,
        confidence: 1.,
    };
    let first = shot.sample(&gpu, 0., stationary());
    shot.graph.commit();
    let source = download::<Track>(&gpu.device, &gpu.queue, shot.graph.committed(), COUNT as usize);
    // Pick a rectangular quad halfway up the straight segment. Both
    // diagonals are valid. Force the less preferred one into history.
    let (i, track) = source
        .iter()
        .enumerate()
        .find(|(_, v)| v.mask & 64 != 0 && v.mask & 512 == 0 && (v.position[2] - 10.).abs() < 1.)
        .unwrap();
    let mut changed = *track;
    changed.mask |= 512;
    let offset = (i * size_of::<Track>()) as u64;
    gpu.queue.write_buffer(shot.graph.committed(), offset, bytemuck::bytes_of(&changed));
    let next = shot.sample(&gpu, 1., stationary());
    let b = source[i - SIDE as usize].position;
    let c = source[i - SIDE.pow(2) as usize].position;
    let sharing = |sample: &Mesh| {
        let mut total = 0;
        for triangle in sample.vertices.as_chunks::<3>().0 {
            let positions = triangle.map(|v| {
                v.position
            });
            if positions.contains(&b) && positions.contains(&c) {
                total += 1;
            }
        }
        total
    };
    assert_eq!(sharing(&first), 0);
    assert_eq!(sharing(&next), 2);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn swept_neck_opens_once_and_rejoins_without_cracks() -> Result<()> {
    use super::super::sweep::Sweep;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let shot = Shot::new(d);
    let sweep = Sweep::new(d, COUNT, 20_000);
    // Two bulbs, connected by a neck whose radius passes through zero.
    // Deliberately point some endpoint tangents the wrong way.
    let mut keys = [Vec::new(), Vec::new()];
    for (slot, radius) in [1.41_f32, -0.79].into_iter().enumerate() {
        let samples = &mut keys[slot];
        for i in 0..COUNT {
            let p = Vec3::new((i % SIDE) as f32, (i / SIDE % SIDE) as f32, (i / SIDE.pow(2)) as f32);
            let center = Vec3::new(15.15, 15.22, 15.39);
            let q = p - center;
            let bulb = Vec3::new(q.x, q.y, q.z.abs() - 5.).length() - 3.13;
            let neck = q.truncate().length() - radius - 0.055 * q.z * q.z;
            let level = -0.2 * bulb.min(neck.max(q.z.abs() - 5.));
            let rate = if i.is_multiple_of(2) {
                -9.0f32
            } else {
                9.0
            };
            samples.push([level.to_bits(), rate.to_bits(), 0x007f0000, 0]);
        }
        gpu.queue.write_buffer(&sweep.keys[slot], 0, bytemuck::cast_slice(samples));
    }
    let mut counts = Vec::new();
    let mut volumes = Vec::new();
    for k in 0..=64 {
        if k == 33 {
            // Reverse velocity as well as the key order for time reversal.
            for (buffer, samples) in sweep.keys.iter().zip(&mut keys) {
                for sample in samples.iter_mut() {
                    sample[1] = (-f32::from_bits(sample[1])).to_bits();
                }
                gpu.queue.write_buffer(buffer, 0, bytemuck::cast_slice(samples));
            }
        }
        let mut e = d.create_command_encoder(&Default::default());
        sweep.emit(d, &mut e, &shot.layout, k as f32 / 32.);
        gpu.queue.submit([e.finish()]);
        let n = download::<u32>(d, &gpu.queue, &sweep.count, 1)[0] as usize;
        assert!((100..20_000).contains(&n));
        let corners = download::<Corner>(d, &gpu.queue, &sweep.triangles, n * 3);
        counts.push(components(&corners));
        let mut volume = 0.;
        for tri in corners.as_chunks::<3>().0 {
            let [a, b, c] = tri.map(|v| {
                Vec3::from(v.position).as_dvec3()
            });
            volume += a.dot(b.cross(c)) / 6.;
        }
        assert!(volume.is_finite() && volume > 0.);
        volumes.push(volume);
    }
    assert_eq!(counts[0], 1);
    assert_eq!(counts[32], 2);
    assert_eq!(counts[64], 1);
    // Atomic triangle order changes the last bits of the volume sum.
    assert!((volumes[0] - volumes[64]).abs() < 1e-9);
    for k in 0..32 {
        assert!(counts[k] <= counts[k + 1]);
        assert_eq!(counts[k], counts[64 - k]);
        assert!(volumes[k] >= volumes[k + 1] - 1e-4);
        assert!((volumes[k] - volumes[64 - k]).abs() < 1e-3);
    }
    eprintln!("swept neck components {counts:?}");
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn swept_front_crosses_a_lattice_plane_continuously() -> Result<()> {
    use super::super::sweep::Sweep;

    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let shot = Shot::new(d);
    let sweep = Sweep::new(d, COUNT, 32_000);
    let flow = upload(d, &vec![[-0.5f32, 0., 0., 1.]; COUNT as usize]);
    // The first slope keeps the entire derivative stencil linear. The
    // second clips its outer samples and tests bounded error at saturation.
    assert!(front_error(&gpu, &shot, &sweep, &flow, 24. / 127.) < 1e-4);
    assert!(front_error(&gpu, &shot, &sweep, &flow, 32. / 127.) < 1e-3);
    Ok(())
}

fn front_error(
    gpu: &Headless,
    shot: &Shot,
    sweep: &super::super::sweep::Sweep,
    flow: &Buffer,
    slope: f32,
) -> f32 {
    use super::super::sweep::Key;

    let d = &gpu.device;
    let mut e = d.create_command_encoder(&Default::default());
    e.clear_buffer(&shot.tracked, 0, None);
    for tick in 0..2 {
        let front = 13.75 + 0.5 * tick as f32;
        let mut samples = Vec::new();
        for i in 0..COUNT {
            let x = (i % SIDE) as f32;
            let y = (i / SIDE % SIDE) as f32;
            let z = (i / SIDE.pow(2)) as f32;
            let side = (y - 15.3).abs().max((z - 15.3).abs()) - 8.;
            let distance = (x - front).max(4.25 - x).max(side);
            let level = (0.5 - slope * distance).clamp(0., 1.);
            samples.push([0., 0., 0., level]);
        }
        let field = upload(d, &samples);
        sweep.capture(d, &mut e, Key {
            layout: &shot.layout,
            field: &field,
            tracks: &shot.tracked,
            flow,
            elapsed_ticks: 1,
            tick,
        });
    }
    gpu.queue.submit([e.finish()]);
    let mut worst = 0.0f32;
    for i in 0..=32 {
        let time = i as f32 / 32.;
        let mut e = d.create_command_encoder(&Default::default());
        sweep.emit(d, &mut e, &shot.layout, time);
        gpu.queue.submit([e.finish()]);
        let n = download::<u32>(d, &gpu.queue, &sweep.count, 1)[0] as usize;
        assert!((100..32_000).contains(&n));
        let corners = download::<Corner>(d, &gpu.queue, &sweep.triangles, n * 3);
        assert_eq!(components(&corners), 1);
        let mut samples = 0;
        for v in corners {
            let [x, y, z] = v.position;
            if x > 10. && (11.0..20.).contains(&y) && (11.0..20.).contains(&z) {
                let residual = x - (13.75 + time * 0.5);
                worst = worst.max(residual.abs());
                assert!(v.normal[0] > 0.99);
                samples += 1;
            }
        }
        assert!(samples > 100);
    }
    eprintln!("moving plane maximum error {worst} cells");
    worst
}
