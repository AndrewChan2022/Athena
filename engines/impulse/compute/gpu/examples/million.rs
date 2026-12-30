//! Host wall-clock throughput including encoding, submission and one wait per batch.
use impulse_fields::compute::{download, headless};
use impulse_fields::particles::{Particle, ParticlePool, Step};
use std::time::Instant;
use wgpu::Maintain;

fn main() {
    let (device, queue, info) = pollster::block_on(headless()).unwrap();
    println!("{} {:?}", info.name, info.backend);
    let n = 1_000_000;
    let pool = ParticlePool::new(&device, n);
    let mut initial = Vec::with_capacity(n as usize);
    for i in 0..n {
        let mut lifetime = 2.0;
        if i.is_multiple_of(4) {
            lifetime = 0.8;
        }
        initial.push(Particle {
            position: [(i % 1000) as f32, (i / 1000) as f32, 0.02 + (i % 80) as f32 * 0.01],
            velocity: [0.0, 0.0, -0.2],
            radius: 0.01,
            lifetime,
        });
    }
    let step = Step::default();
    let mut encoder = device.create_command_encoder(&Default::default());
    pool.emit(&device, &mut encoder, &initial);
    for _ in 0..3 {
        pool.step(&device, &mut encoder, step);
    }
    queue.submit([encoder.finish()]);
    device.poll(Maintain::Wait);
    let mut times = Vec::new();
    for _ in 0..10 {
        let start = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        for _ in 0..6 {
            pool.step(&device, &mut encoder, step);
        }
        queue.submit([encoder.finish()]);
        device.poll(Maintain::Wait);
        times.push(start.elapsed().as_secs_f64() * 1000.0 / 6.0);
    }
    times.sort_by(f64::total_cmp);
    let live = download::<u32>(&device, &queue, pool.indirect(), 4)[1];
    assert_eq!(live, n);
    println!(
        "live={live}, median_ms={:.4}, slowest_batch_ms_per_step={:.4}",
        (times[4] + times[5]) * 0.5,
        times[9]
    );

    // Validate every lane, reusing 80 unique vertical trajectories.
    let mut reference = initial[..80].to_vec();
    for p in &mut reference {
        for _ in 0..63 {
            p.velocity[2] += step.acceleration[2] * step.dt;
            p.position[2] += p.velocity[2] * step.dt;
            if p.position[2] < p.radius {
                p.position[2] = p.radius;
                p.velocity[2] *= -step.restitution;
            }
        }
    }
    let mut peak = 0.0f32;
    let result = download::<Particle>(&device, &queue, pool.state(), n as usize);
    for (i, p) in result.iter().enumerate() {
        let r = reference[i % 80];
        assert!(p.position[2].is_finite() && p.velocity[2].is_finite());
        peak =
            peak.max((p.position[2] - r.position[2]).abs()).max((p.velocity[2] - r.velocity[2]).abs());
    }
    assert!(peak < 2e-5, "maximum error {peak}");
    let mut encoder = device.create_command_encoder(&Default::default());
    pool.step(
        &device,
        &mut encoder,
        Step {
            dt: 1.0,
            ..step
        },
    );
    queue.submit([encoder.finish()]);
    let remaining = download::<u32>(&device, &queue, pool.indirect(), 4)[1];
    assert_eq!(remaining, 750_000);
    let compacted = download::<Particle>(&device, &queue, pool.state(), remaining as usize);
    for (actual, expected) in compacted.iter().zip(initial.iter().filter(|p| p.lifetime > 1.0)) {
        assert_eq!(actual.position[..2], expected.position[..2]);
    }
    println!("checked={n}, peak_z_or_vz_error={peak:.3e}, compacted={remaining}");
}
