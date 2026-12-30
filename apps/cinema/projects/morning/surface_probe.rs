//! Measure persistent surface-net identities on the upper accepted tick.
//! The sub-tick tetrahedral mesh does not inherit these vertex indices.
//! No diagnostic readback in production builds.
use super::super::{COUNT, Liquid, Surface};
use super::*;
use anyhow::Result;
use glam::{Vec2, Vec3};
use athena_prism::{NodeId, capture::Headless};
use impulse_fields::{compute::download, grid::Method};
use std::collections::HashMap;

#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Point {
    id: [u32; 2],
    material: [f32; 2],
    normal: [f32; 3],
    density: f32,
    position: [f32; 3],
    reserved: f32,
}

type Frame = HashMap<[u32; 2], Point>;

const PROBE: &str = r#"
struct Point {
    id: vec2u,
    material: vec2f,
    normal: vec3f,
    density: f32,
    position: vec3f,
    reserved: f32,
}
@group(0) @binding(13) var<storage, read_write> points: array<Point>;

@compute @workgroup_size(256)
fn probe(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) || source[i].mask == 0u || source[i].position.z < 0.12 {
        return;
    }
    let v = corner(i);
    let q = (v.position - grid.origin) / grid.cell;
    if any(q < vec3f(1)) || any(q >= vec3f(grid.size - vec3u(2))) {
        return;
    }
    let index = atomicAdd(&count, 1u);
    points[index] = Point(history[i].identity, 2. * unpack2x16snorm(v.uv), v.normal,
        contour(q).w, v.position, 0.);
}
"#;

fn read(gpu: &Headless, surface: &Surface, kernel: &Kernel) -> Frame {
    let d = &gpu.device;
    let count = buffer(d, 4);
    let points = buffer(d, 100_000 * size_of::<Point>() as u64);
    let mut e = d.create_command_encoder(&Default::default());
    kernel.dispatch(
        d,
        &mut e,
        COUNT,
        &[
            (0, &surface.layout),
            (1, &surface.filtered),
            (3, &surface.scratch[0]),
            (5, &count),
            (8, surface.tracks()),
            (13, &points),
        ],
    );
    gpu.queue.submit([e.finish()]);
    let n = download::<u32>(d, &gpu.queue, &count, 1)[0] as usize;
    assert!((100..=100_000).contains(&n));
    let mut frame = Frame::new();
    for point in download::<Point>(d, &gpu.queue, &points, n) {
        assert!(frame.insert(point.id, point).is_none());
    }
    frame
}

fn report(frames: &[Frame]) -> [f64; 4] {
    let mut sums = [0.; 4];
    let mut count = 0;
    for window in frames.windows(3) {
        for (id, b) in &window[1] {
            let (Some(a), Some(c)) = (window[0].get(id), window[2].get(id)) else {
                continue;
            };
            let normal = Vec3::from(b.normal) - 0.5 * (Vec3::from(a.normal) + Vec3::from(c.normal));
            let material =
                Vec2::from(b.material) - 0.5 * (Vec2::from(a.material) + Vec2::from(c.material));
            let point = Vec3::from(b.position) - 0.5 * (Vec3::from(a.position) + Vec3::from(c.position));
            let errors = [
                b.density - 0.5 * (a.density + c.density),
                normal.length(),
                29. * material.dot(Vec2::new(0.035, 1.)),
                point.length() * 1000.,
            ];
            for (sum, error) in sums.iter_mut().zip(errors) {
                *sum += f64::from(error).powi(2);
            }
            count += 1;
        }
    }
    assert!(count > 10000);
    let rms = sums.map(|sum| {
        (sum / f64::from(count)).sqrt()
    });
    eprintln!("{count} matched observations, density / normal / ring cycles / mm {rms:?}");
    rms
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn persistent_crown_signal_residuals() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let shader = athena::geometry::reconstruction::TRACKING;
    let kernel = Kernel::new(&gpu.device, &format!("{shader}\n{PROBE}"), "probe");
    let mut liquid = Liquid::new(&gpu, Method::Flip(0.94));
    let mut surface = Surface::new(&gpu.device, &liquid);
    for first in [80, 116] {
        let mut frames = Vec::new();
        for frame in first..first + 12 {
            let time = (frame as f32 + 0.375) / 48.;
            let phase = super::super::super::liquid::shot_time(time) / super::super::super::liquid::DT;
            surface.advance(&gpu, &mut liquid, phase)?;
            surface.publish(&gpu, &liquid, NodeId(0), phase)?;
            frames.push(read(&gpu, &surface, &kernel));
        }
        let rms = report(&frames);
        // Leave room for GPU reduction order and genuine acceleration at
        // breakup. Each of the first three bounds rejects the old result.
        let limits = if first == 80 {
            [0.0019, 0.015, 0.009, 1.1]
        } else {
            [0.0045, 0.070, 0.030, 3.6]
        };
        for (error, limit) in rms.into_iter().zip(limits) {
            assert!(error < limit, "crown window {first}, errors {rms:?}");
        }
    }
    Ok(())
}

/// Integrate a 0.625-pixel filament sweeping across one pixel. The shutter
/// covers its entire transit for every ray through a defocused aperture, so
/// the exact exposure fraction is width / travel regardless of lens sample.
#[test]
#[ignore = "requires Vulkan ray queries"]
fn fractional_filament_exposure() -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    let shader = concat!(
        include_str!("../../../../engines/prism/src/raytracing/path/frame.wgsl"),
        "\n",
        include_str!("../../../../engines/prism/src/raytracing/path/camera_samples.wgsl"),
        r#"
@group(0) @binding(0) var<storage, read_write> observed: array<vec4f>;

fn ray_x(q: vec4f) -> f32 {
    return q.x - 0.5 + 0.55 * sqrt(q.z) * cos(TAU * q.w);
}

@compute @workgroup_size(256)
fn coverage(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let travel = select(6., 15., (i & 1u) != 0u);
    let offset = 1.6 * f32(i / 2u) / 4095. - 0.8;
    var hits = vec4f(0.);
    for (var j = 0u; j < 203u; j++) {
        var rng = hash(i ^ hash(17u + j));
        let pixel = pair(&rng);
        let raw = ray_x(vec4f(pixel, pair(&rng)));
        let spread = ray_x(camera_pattern(i, j, 17u));
        let early = (f32(j / 29u) + 0.5) / 7. - 0.5;
        let fine = (f32(j / 7u) + 0.5) / 29. - 0.5;
        let center = vec4f(early, early, fine, fine) * travel + offset;
        hits += select(vec4f(0.), vec4f(1.), abs(center - vec4f(raw, spread, raw, spread)) < vec4f(0.3125));
    }
    observed[i] = hits / 203. - 0.625 / travel;
}
"#
    );
    let test = Kernel::new(d, shader, "coverage");
    let output = buffer(d, 8192 * 16);
    let mut e = d.create_command_encoder(&Default::default());
    test.dispatch(d, &mut e, 8192, &[(0, &output)]);
    gpu.queue.submit([e.finish()]);
    let mut squares = [[0f64; 4]; 2];
    let mut bias = [[0f64; 4]; 2];
    for (i, errors) in download::<[f32; 4]>(d, &gpu.queue, &output, 8192).iter().enumerate() {
        for (j, &error) in errors.iter().enumerate() {
            squares[i % 2][j] += f64::from(error).powi(2);
            bias[i % 2][j] += f64::from(error);
        }
    }
    for i in 0..2 {
        let rms = squares[i].map(|sum| {
            (sum / 4096.).sqrt()
        });
        let mean = bias[i][3] / 4096.;
        eprintln!("coverage errors [7 random, 7 shifted, 29 random, 29 shifted] {rms:?}, bias {mean}");
        assert!(rms[3] < rms[0]);
        assert!(mean.abs() < 0.002);
    }
    Ok(())
}
