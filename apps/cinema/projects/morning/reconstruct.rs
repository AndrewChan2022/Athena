//! Vertex and face history survives local remeshing. Triangle stream order
//! remains transient, so never reuse primitive indices for RT motion.
#[cfg(test)]
#[path = "crown_probe.rs"]
mod crown_probe;
use athena::{
    animation::sweep,
    geometry::{reconstruction::{RECONSTRUCT, buffer}, topology},
};
#[cfg(test)]
#[path = "tracking_tests.rs"]
mod tracking_tests;
use super::liquid::{HALF, Liquid};
use anyhow::{Result, ensure};
use glam::Vec3;
use athena_prism::{NodeId, capture::Headless, raytracing::path::ResidentMesh};
use impulse_fields::{
    compute::{Kernel, download},
    density::{Density, TrackedDensity},
};
use wgpu::util::DeviceExt;
use wgpu::{Buffer, BufferUsages, Device};

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Corner {
    position: [f32; 3],
    uv: u32,
    normal: [f32; 3],
    label: u32,
}

fn label(p: Vec3) -> u32 {
    let encode = |v: f32| ((v * 0.5).clamp(-1., 1.) * 32767.).round() as i16 as u16 as u32;
    encode(p.x) | (encode(p.y + 0.24 * p.z) << 16)
}

const SIZE: [u32; 3] = [165, 165, 125];
const CELL: f32 = 0.014;
const COUNT: u32 = SIZE[0] * SIZE[1] * SIZE[2];
const ORIGIN: [f32; 3] = [-82. * CELL, -82. * CELL, -32. * CELL];

#[derive(Clone, Copy)]
struct Flight {
    id: super::spray::DropId,
    frame: glam::Quat,
    center: Vec3,
    velocity: Vec3,
    orientation: glam::Quat,
    radius: f32,
    large: bool,
    stretch: Option<f32>,
    rest: Vec3,
}

fn flights(liquid: &Liquid) -> Vec<Flight> {
    liquid
        .spray
        .drops
        .iter()
        .map(|drop| Flight {
            id: drop.id,
            frame: drop.frame,
            center: drop.center,
            velocity: drop.velocity,
            orientation: drop.orientation,
            radius: drop.radius,
            large: drop.radius > 0.05,
            stretch: if liquid.spray.capillary && drop.radius <= 0.05 {
                Some(drop.stretch(liquid.tick))
            } else {
                None
            },
            rest: drop.rest,
        })
        .collect()
}

pub struct Surface {
    sweep: sweep::Sweep,
    key_tick: Option<u32>,
    previous_ball: Vec3,
    previous_drops: Vec<Flight>,
    density: TrackedDensity,
    topology: topology::Topology,
    next_checkpoint: u32,
    filtered: Buffer,
    filter: Kernel,
    sheet: Option<Kernel>,
    thin: Option<Kernel>,
    layout: Buffer,
    cells: Kernel,
    relax: Kernel,
    project: Kernel,
    scratch: [Buffer; 2],
}

impl Surface {
    pub fn new(d: &Device, liquid: &Liquid) -> Self {
        let rest: Vec<_> = liquid.rest.iter().map(|v| {
            v.extend(0.).to_array()
        }).collect();
        let [x, y, z] = SIZE;
        let [a, b, c] = ORIGIN.map(f32::to_bits);
        let layout = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Surface lattice"),
            contents: bytemuck::cast_slice(&[x, y, z, CELL.to_bits(), a, b, c, HALF.to_bits()]),
            usage: BufferUsages::UNIFORM,
        });
        let src = RECONSTRUCT;
        let bytes = u64::from(COUNT) * 32;
        Self {
            sweep: sweep::Sweep::new(d, COUNT, 1_100_000),
            key_tick: None,
            previous_ball: liquid.position(),
            previous_drops: Vec::new(),
            density: TrackedDensity::new(d, Density::new(d, &rest, ORIGIN, SIZE, CELL, liquid.spacing))
                .with_motion(d),
            topology: topology::Topology::new(d, COUNT),
            next_checkpoint: 0,
            filtered: buffer(d, u64::from(COUNT) * 16),
            filter: Kernel::new(d, src, "filter_contour"),
            sheet: liquid.continuous.then(|| {
                Kernel::new(d, src, "recover_sheet")
            }),
            thin: liquid.bridges.as_ref().map(|_| {
                Kernel::new(d, src, "thin_contour")
            }),
            layout,
            cells: Kernel::new(d, src, "cells"),
            relax: Kernel::new(d, src, "relax"),
            project: Kernel::new(d, src, "project_contour"),
            scratch: [buffer(d, bytes), buffer(d, bytes)],
        }
    }

    // Capture each requested endpoint once. Skipped ticks still commit the
    // same 200 Hz history, independently of frame and shutter sampling rates.
    fn capture(&mut self, gpu: &Headless, liquid: &Liquid, commit: bool) {
        let tick = liquid.tick;
        let d = &gpu.device;
        let mut e = d.create_command_encoder(&Default::default());
        let pool = liquid.grid.pool();
        let time = tick as f32 * super::liquid::DT;
        let field = if commit {
            self.density.checkpoint(d, &mut e, pool, time);
            self.density.committed()
        } else {
            self.density.sample(d, &mut e, pool, pool.state(), time)
        };
        self.reconstruct(d, &mut e, field, liquid);
        self.sweep.capture(
            d,
            &mut e,
            sweep::Key {
                layout: &self.layout,
                field: &self.filtered,
                tracks: &self.scratch[0],
                flow: self.density.motion(),
                elapsed_ticks: tick - self.next_checkpoint.saturating_sub(3),
                tick,
            },
        );
        if commit {
            self.topology.commit();
            self.next_checkpoint += 3;
        }
        gpu.queue.submit([e.finish()]);
        self.key_tick = Some(tick);
    }

    pub fn advance(&mut self, gpu: &Headless, liquid: &mut Liquid, phase: f32) -> Result<()> {
        ensure!(phase.is_finite() && phase >= 0., "invalid liquid time");
        let end = phase.ceil() as u32;
        ensure!(end >= liquid.tick, "cannot rewind shutter samples");
        if self.key_tick == Some(end) {
            return Ok(());
        }
        while self.next_checkpoint < end {
            liquid.advance(gpu, self.next_checkpoint)?;
            self.capture(gpu, liquid, true);
        }
        if end > 0 {
            liquid.advance(gpu, end - 1)?;
            if self.key_tick != Some(end - 1) {
                self.capture(gpu, liquid, false);
            }
            self.previous_ball = liquid.position();
            self.previous_drops = flights(liquid);
            liquid.advance(gpu, end)?;
        }
        // Commit on arrival, including exact-integer shutter samples.
        // Rebuilding the same key on the following call changes summation
        // order and can flip a near-zero saddle between two exposures.
        self.capture(gpu, liquid, end == self.next_checkpoint);
        Ok(())
    }

    pub fn ball(&self, liquid: &Liquid, phase: f32) -> Vec3 {
        if phase.fract() == 0. {
            return liquid.position();
        }
        self.previous_ball.lerp(liquid.position(), phase.fract())
    }

    fn prepare_contour(&self, d: &Device, e: &mut wgpu::CommandEncoder, field: &Buffer, liquid: &Liquid) {
        let layout = (0, &self.layout);
        self.filter.dispatch(d, e, COUNT, &[layout, (1, field), (6, &self.filtered)]);
        // Only recover material supported by a local plane. The neck pass
        // below has final authority over a draining or ruptured bridge.
        if let Some(sheet) = &self.sheet {
            sheet.dispatch(d, e, COUNT, &[layout, (1, field), (6, &self.filtered)]);
        }
        if let (Some(kernel), Some(bridges)) = (&self.thin, &liquid.bridges)
            && bridges.active > 0
        {
            let (sections, counts) = bridges.sections();
            kernel.dispatch(
                d,
                e,
                COUNT,
                &[layout, (6, &self.filtered), (7, sections), (8, counts)],
            );
        }
    }

    fn reconstruct(&self, d: &Device, e: &mut wgpu::CommandEncoder, field: &Buffer, liquid: &Liquid) {
        self.prepare_contour(d, e, field, liquid);
        let layout = (0, &self.layout);
        let input = (1, &self.filtered);
        let [a, b] = &self.scratch;
        self.cells.dispatch(d, e, COUNT, &[layout, input, (2, a)]);
        for _ in 0..2 {
            self.relax.dispatch(d, e, COUNT, &[layout, (2, b), (3, a)]);
            self.relax.dispatch(d, e, COUNT, &[layout, (2, a), (3, b)]);
        }
        self.project.dispatch(d, e, COUNT, &[layout, input, (2, b), (3, a)]);
        self.topology.encode(
            d,
            e,
            topology::Sample {
                layout: &self.layout,
                field: &self.filtered,
                motion: self.density.motion(),
                raw: b,
                tracked: a,
                phase: liquid.tick as f32,
            },
        );
    }

    pub fn publish(
        &self,
        gpu: &Headless,
        liquid: &Liquid,
        node: NodeId,
        phase: f32,
    ) -> Result<ResidentMesh> {
        let d = &gpu.device;
        let mut e = d.create_command_encoder(&Default::default());
        let alpha = phase.fract();
        ensure!(self.key_tick == Some(phase.ceil() as u32), "missing surface keys");
        self.sweep.emit(d, &mut e, &self.layout, phase);
        gpu.queue.submit([e.finish()]);
        // Only the length crosses the bus. Publish an immutable, exact-sized
        // buffer so multiple shutter samples can coexist during BLAS builds.
        let count = download::<u32>(d, &gpu.queue, &self.sweep.count, 1)[0];
        let bytes = u64::from(count) * 96;
        ensure!(
            bytes > 0 && bytes <= self.sweep.triangles.size(),
            "unexpected liquid triangle count {count}"
        );
        let mut corners = Vec::new();
        let current = flights(liquid);
        if alpha == 0. {
            for drop in &current {
                droplet(&mut corners, drop);
            }
        } else {
            for drop in moving_drops(&self.previous_drops, &current, alpha) {
                droplet(&mut corners, &drop);
            }
        }
        let extra = bytemuck::cast_slice(&corners);
        let size = bytes + extra.len() as u64;
        ensure!(
            size <= u64::from(d.limits().max_storage_buffer_binding_size),
            "spray exceeds vertex budget"
        );
        let vertices = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Resident oak surface"),
            size,
            usage: BufferUsages::STORAGE
                | BufferUsages::BLAS_INPUT
                | BufferUsages::COPY_SRC
                | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !extra.is_empty() {
            gpu.queue.write_buffer(&vertices, bytes, extra);
        }
        let mut copy = d.create_command_encoder(&Default::default());
        copy.copy_buffer_to_buffer(&self.sweep.triangles, 0, &vertices, 0, bytes);
        gpu.queue.submit([copy.finish()]);
        Ok(ResidentMesh {
            node,
            epoch: 1 + u64::from(phase.to_bits()),
            vertices,
            instanced: false,
        })
    }
}

// A parcel changing ownership grows or recedes in volume over the same
// interval as the implicit crossing. These display radii never enter Impulse.
fn moving_drops(before: &[Flight], after: &[Flight], t: f32) -> Vec<Flight> {
    let dt = super::liquid::DT;
    let fraction = t * t * (3. - 2. * t);
    let mut drops = Vec::with_capacity(after.len());
    for mut drop in before.iter().copied() {
        if let Some(next) = after.iter().find(|other| {
            other.id == drop.id
        }) {
            let travel = next.center - drop.center;
            let correction =
                (1. - t) * (dt * drop.velocity - travel) - t * (dt * next.velocity - travel);
            drop.center += t * travel + t * (1. - t) * correction.clamp_length_max(travel.length());
            drop.velocity = drop.velocity.lerp(next.velocity, t);
            if let (Some(a), Some(b)) = (drop.stretch, next.stretch) {
                drop.stretch = Some(a + t * (b - a));
            }
            drop.orientation = drop.orientation.slerp(next.orientation, t);
            drop.frame = drop.frame.slerp(next.frame, t);
        } else {
            drop.center += drop.velocity * dt * t;
            drop.radius *= (1. - fraction).max(0.).cbrt();
        }
        if drop.radius > 0. {
            drops.push(drop);
        }
    }
    for mut drop in after.iter().copied() {
        if before.iter().any(|old| {
            old.id == drop.id
        }) {
            continue;
        }
        drop.center -= drop.velocity * dt * (1. - t);
        drop.radius *= fraction.cbrt();
        if drop.radius > 0. {
            drops.push(drop);
        }
    }
    drops
}

fn droplet(out: &mut Vec<Corner>, drop: &Flight) {
    // Ring indices follow the transported frame. Material spin is independent.
    let rot = drop.frame;
    let stretch = if let Some(value) = drop.stretch {
        value
    } else if drop.large {
        1. + drop.velocity.length() * 0.044
    } else {
        1. + (drop.velocity.length() * 0.095).min(0.7)
    };
    let scales = Vec3::new(1. / stretch.sqrt(), 1. / stretch.sqrt(), stretch);
    let point = |i: u32, j: u32| {
        let angle = std::f32::consts::TAU * (i % 20) as f32 / 20.;
        let t = std::f32::consts::PI * (j as f32 / 12. - 0.5);
        let v = match j {
            0 => -Vec3::Z,
            12 => Vec3::Z,
            _ => Vec3::new(angle.cos() * t.cos(), angle.sin() * t.cos(), t.sin()),
        };
        let material = drop.orientation.inverse() * (rot * v);
        Corner {
            position: (drop.center + rot * (scales * v * drop.radius)).to_array(),
            normal: (rot * (v / scales).normalize()).to_array(),
            uv: label(drop.rest + drop.radius * Vec3::new(material.x, material.z, material.y)),
            label: 0,
        }
    };
    for i in 0..20 {
        for j in 0..12 {
            let a = point(i, j);
            let b = point(i + 1, j);
            let c = point(i + 1, j + 1);
            let d = point(i, j + 1);
            if j > 0 {
                out.extend([a, b, c]);
            }
            if j < 11 {
                out.extend([a, c, d]);
            }
        }
    }
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn two_shutter_samples_between_ticks_use_the_same_accepted_states() -> Result<()> {
    use impulse_fields::grid::Method;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let mut liquid = Liquid::new(&gpu, Method::Flip(0.94));
    let mut surface = Surface::new(&gpu.device, &liquid);
    surface.advance(&gpu, &mut liquid, 35.)?;
    let first_key =
        download::<[u32; 4]>(&gpu.device, &gpu.queue, &surface.sweep.keys[1], COUNT as usize);
    let start = liquid.position();
    surface.advance(&gpu, &mut liquid, 35.25)?;
    let after = liquid.markers(&gpu);
    let end = liquid.position();
    let mut epochs = Vec::new();
    let mut snapshots = Vec::new();
    for phase in [35.25_f32, 35.75] {
        surface.advance(&gpu, &mut liquid, phase)?;
        assert_eq!(liquid.tick, 36);
        let sample = surface.publish(&gpu, &liquid, NodeId(0), phase)?;
        epochs.push(sample.epoch);
        let count = (sample.vertices.size() / size_of::<Corner>() as u64) as usize;
        let vertices = download::<Corner>(&gpu.device, &gpu.queue, &sample.vertices, count);
        let peak = vertices.iter().map(|v| {
            v.position[2]
        }).fold(f32::NEG_INFINITY, f32::max);
        assert!(peak.is_finite());
        snapshots.push(peak);
        let fraction = phase.fract();
        assert!(surface.ball(&liquid, phase).distance(start.lerp(end, fraction)) < 1e-6);
        let key = download::<[u32; 4]>(&gpu.device, &gpu.queue, &surface.sweep.keys[1], COUNT as usize);
        assert!(key == first_key);
    }
    assert_ne!(epochs[0], epochs[1]);
    assert!((snapshots[1] - snapshots[0]).abs() > 1e-5);
    for (p, b) in liquid.markers(&gpu).iter().zip(&after) {
        assert_eq!(p.position, b.position);
        assert_eq!(p.velocity, b.velocity);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn a_direct_seek_replays_the_same_contour_history_as_shutter_samples() -> Result<()> {
    use impulse_fields::grid::Method;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let run = |phases: &[f32]| -> Result<Vec<[f32; 4]>> {
        let mut liquid = Liquid::new(&gpu, Method::Apic);
        let mut surface = Surface::new(&gpu.device, &liquid);
        for &phase in phases {
            surface.advance(&gpu, &mut liquid, phase)?;
            surface.publish(&gpu, &liquid, NodeId(0), phase)?;
        }
        assert_eq!(surface.next_checkpoint, 51);
        Ok(download(&gpu.device, &gpu.queue, &surface.filtered, COUNT as usize))
    };
    let direct = run(&[48.25])?;
    let sequence = run(&[0., 2.75, 3., 3.25, 16., 27.5, 47.5, 48., 48.25])?;
    let mut count = 0;
    let mut mass = 0.;
    let mut material = 0.;
    let plane = (SIZE[0] * SIZE[1]) as usize;
    for (a, b) in direct.iter().zip(&sequence).skip(plane * 35) {
        if (a[3] - 0.5).abs().min((b[3] - 0.5).abs()) < 0.15 {
            count += 1;
            mass += (a[3] - b[3]).abs();
            material += Vec3::from_slice(a).distance(Vec3::from_slice(b));
        }
    }
    assert!(count > 100);
    let density_error = mass / count as f32;
    let material_error = material / count as f32;
    eprintln!(
        "{count} crown samples, mean density error {density_error:e}, material error {material_error:e}"
    );
    assert!(density_error < 0.002 && material_error < 0.0005);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn a_translating_filament_keeps_its_radius_across_grid_faces() -> Result<()> {
    use impulse_fields::compute::upload;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let shader = RECONSTRUCT;
    let cells = Kernel::new(d, shader, "cells");
    let relax = Kernel::new(d, shader, "relax");
    let project = Kernel::new(d, shader, "project_contour");
    let side = 24u32;
    let count = side.pow(3);
    let size = u64::from(count) * size_of::<Corner>() as u64;
    let a = buffer(d, size);
    let b = buffer(d, size);
    let parameters = [side, side, side, 1f32.to_bits(), 0, 0, 0, 12f32.to_bits()];
    let layout = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Translating cylinder"),
        contents: bytemuck::cast_slice(&parameters),
        usage: BufferUsages::UNIFORM,
    });
    let mut errors = [0.; 2];
    let mut min_radius = [f32::MAX; 2];
    let mut max_radius = [0f32; 2];
    let radius = 1.45;
    for frame in 0..=16 {
        let axis = glam::Vec2::new(10. + frame as f32 / 16., 11.16);
        let mut samples = Vec::new();
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let distance = glam::Vec2::new(x as f32, y as f32).distance(axis);
                    let density = if (2..side - 2).contains(&z) {
                        (0.5 + (radius - distance) * 0.27).clamp(0., 1.)
                    } else {
                        0.
                    };
                    samples.push([0., 0., 0., density]);
                }
            }
        }
        let field = upload(d, &samples);
        let mut e = d.create_command_encoder(&Default::default());
        cells.dispatch(d, &mut e, count, &[(0, &layout), (1, &field), (2, &a)]);
        for _ in 0..2 {
            relax.dispatch(d, &mut e, count, &[(0, &layout), (2, &b), (3, &a)]);
            relax.dispatch(d, &mut e, count, &[(0, &layout), (2, &a), (3, &b)]);
        }
        project.dispatch(d, &mut e, count, &[(0, &layout), (1, &field), (2, &b), (3, &a)]);
        gpu.queue.submit([e.finish()]);
        for (i, vertices) in [&a, &b].into_iter().enumerate() {
            let mut sum = 0.;
            let mut active = 0;
            for v in download::<Corner>(d, &gpu.queue, vertices, count as usize) {
                if v.label == 0 || !(8.0..16.).contains(&v.position[2]) {
                    continue;
                }
                let pos = glam::Vec2::new(v.position[0], v.position[1]);
                let normal = Vec3::from(v.normal);
                assert!(normal.is_finite() && normal.truncate().dot(pos - axis) > 0.);
                sum += pos.distance(axis);
                active += 1;
            }
            assert!(active > 24);
            let r = sum / active as f32;
            min_radius[i] = min_radius[i].min(r);
            max_radius[i] = max_radius[i].max(r);
            errors[i] += (r - radius).abs() / 17.;
        }
    }
    let initial = max_radius[0] - min_radius[0];
    let corrected = max_radius[1] - min_radius[1];
    eprintln!("filament radius errors {errors:?}, excursion {initial} -> {corrected}");
    assert!(errors[1] < errors[0]);
    assert!(corrected < initial);
    Ok(())
}

#[test]
fn spray_transitions_on_both_sides_of_a_recycled_slot() {
    let start = Flight {
        id: super::spray::DropId::fixture(30, 128),
        frame: glam::Quat::IDENTITY,
        center: Vec3::X,
        velocity: Vec3::Z,
        orientation: glam::Quat::IDENTITY,
        radius: 0.065,
        large: true,
        stretch: None,
        rest: Vec3::ZERO,
    };
    let next = Flight {
        id: super::spray::DropId::fixture(70, 128),
        center: -Vec3::X,
        ..start
    };
    let opening = moving_drops(&[start], &[next], 0.);
    let closing = moving_drops(&[start], &[next], 1.);
    assert_eq!(opening.len(), 1);
    assert_eq!(closing.len(), 1);
    assert_eq!(opening[0].center, start.center);
    assert_eq!(closing[0].center, next.center);
    let mut radius = start.radius;
    for i in 1..32 {
        let t = i as f32 / 32.;
        let pair = moving_drops(&[start], &[next], t);
        assert_eq!(pair.len(), 2);
        assert!(pair[0].radius < radius);
        assert!(pair[0].large && pair[1].large);
        assert_eq!(pair[0].center.x, 1.);
        assert_eq!(pair[1].center.x, -1.);
        let volume = pair[0].radius.powi(3) + pair[1].radius.powi(3);
        assert!((volume / start.radius.powi(3) - 1.).abs() < 1e-6);
        radius = pair[0].radius;
    }
    let end = Flight {
        center: start.center + start.velocity * super::liquid::DT,
        ..start
    };
    let active = moving_drops(&[start], &[end], 0.25);
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].radius, start.radius);
    assert!(active[0].center.distance(start.center.lerp(end.center, 0.25)) < 1e-7);
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn neck_profile_preserves_labels_and_tapers_at_both_ends() -> Result<()> {
    use impulse_fields::compute::upload;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let kernel = Kernel::new(d, RECONSTRUCT, "thin_contour");
    let parameters = [9u32, 9, 9, 1f32.to_bits(), 0, 0, 0, 4f32.to_bits()];
    let layout = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Liquid neck test"),
        contents: bytemuck::cast_slice(&parameters),
        usage: BufferUsages::UNIFORM,
    });
    let counts = upload(d, &[0u32, 1, 1]);
    let initial = [0.2_f32, 0.4, 0.8, 1.];
    let mut profile = Vec::new();
    for radius in [2., 1., 0.25] {
        let sections = upload(d, &[[4_f32, 4., 0., radius], [4., 4., 8., 2.]]);
        let field = upload(d, &[initial; 729]);
        let mut e = d.create_command_encoder(&Default::default());
        kernel.dispatch(d, &mut e, 729, &[(0, &layout), (6, &field), (7, &sections), (8, &counts)]);
        gpu.queue.submit([e.finish()]);
        let samples = download::<[f32; 4]>(d, &gpu.queue, &field, 729);
        for sample in &samples {
            assert_eq!(sample[..3], initial[..3]);
        }
        for i in [40, 688, 360] {
            assert_eq!(samples[i], initial);
        }
        profile.push(samples[365][3]);
    }
    assert_eq!(profile[0], 1.);
    assert!(profile[1] < profile[0] && profile[2] < 0.5);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn sheet_recovery_requires_planar_support_in_one_material_chart() -> Result<()> {
    use impulse_fields::compute::upload;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let kernel = Kernel::new(d, RECONSTRUCT, "recover_sheet");
    let parameters = [9u32, 9, 9, 1f32.to_bits(), 0, 0, 0, 4f32.to_bits()];
    let layout = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Sheet recovery test"),
        contents: bytemuck::cast_slice(&parameters),
        usage: BufferUsages::UNIFORM,
    });
    for case in ["sheet", "tilted", "edge", "strand", "gap", "fold", "cut"] {
        let mut field = vec![[0.25_f32, 0.4, 0.8, 0.]; 729];
        for (i, value) in field.iter_mut().enumerate() {
            let x = (i % 9) as i32 - 4;
            let y = (i / 9 % 9) as i32 - 4;
            let z = (i / 81) as i32 - 4;
            let support = match case {
                "tilted" => x == z,
                "edge" => z == 0 && x < 0,
                "strand" => z == 0 && y == 0,
                "gap" => z.abs() == 1,
                _ => z == 0,
            };
            if support {
                value[3] = 0.83;
                if case == "fold" {
                    value[0] += 9.;
                }
            }
        }
        let center = 364;
        field[center] = [0.25, 0.4, 0.8, 0.08];
        if case == "cut" {
            field[center][3] = 0.;
        }
        let input = upload(d, &field);
        let output = upload(d, &field);
        let mut e = d.create_command_encoder(&Default::default());
        kernel.dispatch(d, &mut e, 729, &[(0, &layout), (1, &input), (6, &output)]);
        gpu.queue.submit([e.finish()]);
        let samples = download::<[f32; 4]>(d, &gpu.queue, &output, 729);
        for (initial, after) in field.iter().zip(&samples) {
            assert_eq!(initial[..3], after[..3]);
            assert!(after[3].is_finite() && after[3] >= initial[3]);
        }
        let density = samples[center][3];
        assert_eq!(density >= 0.5, matches!(case, "sheet" | "tilted"), "{case}: {density}");
    }
    Ok(())
}
