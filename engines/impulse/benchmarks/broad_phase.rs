//! Reproducible moving AABB benchmark. Verify all pairs once, then time refits separately.
use athena_impulse::spatial::{AabbTree, Bounds};
use athena_impulse::{DVec3, RigidBody, Settings, World};
use std::time::Instant;

fn main() {
    let n = 10_000;
    let mut boxes = Vec::with_capacity(n);
    let mut velocities = Vec::with_capacity(n);
    for i in 0..n {
        let x = (i % 100) as f64;
        let y = (i / 100) as f64;
        let p = DVec3::new(x, y, (x * 0.3 + y * 0.2).sin());
        let h = 0.47 + 0.12 * (x * 1.7 + y * 0.7).cos();
        boxes.push(Bounds {
            min: p - h,
            max: p + h,
        });
        velocities.push(DVec3::new(y.sin(), x.cos(), 0.0) * 0.01);
    }
    let mut tree = AabbTree::default();
    let mut pairs = Vec::new();
    let start = Instant::now();
    tree.update(&boxes);
    tree.pairs(&mut pairs);
    let build = start.elapsed();
    let start = Instant::now();
    let mut reference = Vec::new();
    for (i, a) in boxes.iter().enumerate() {
        for (j, b) in boxes[..i].iter().enumerate() {
            if a.overlaps(*b) {
                reference.push((i, j));
            }
        }
    }
    let brute = start.elapsed();
    assert_eq!(reference, pairs);
    println!(
        "boxes={n} all_pairs={} overlaps={} build+query={build:?} brute={brute:?}",
        n * (n - 1) / 2,
        pairs.len()
    );

    let mut times = Vec::new();
    let mut count = 0;
    for _ in 0..60 {
        for (b, v) in boxes.iter_mut().zip(&velocities) {
            b.min += *v;
            b.max += *v;
        }
        let start = Instant::now();
        tree.update(&boxes);
        tree.pairs(&mut pairs);
        times.push(start.elapsed());
        count += pairs.len();
    }
    times.sort_unstable();
    println!(
        "60 moving frames, total pairs={count}, median refit+query={:?}, p95={:?}",
        times[30], times[56]
    );
    full_world(n);
}

fn full_world(n: usize) {
    let mut world = World::new(Settings {
        floor: None,
        ..Settings::default()
    });
    world.gravity = DVec3::ZERO;
    for i in 0..n {
        let x = (i % 100) as f64;
        let y = (i / 100) as f64;
        let mut ball = RigidBody::new(DVec3::new(x, y, 0.0), 0.45, 1.0);
        let direction = if i.is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        ball.velocity.x = direction * (0.5 + 0.01 * y);
        world.add(ball);
    }
    let mut samples = Vec::new();
    let mut impacts = 0;
    let mut candidates = 0;
    for _ in 0..60 {
        let start = Instant::now();
        impacts += world.step().len();
        samples.push(start.elapsed());
        candidates += world.statistics().candidates;
    }
    assert!(impacts >= n / 2);
    samples.sort_unstable();
    println!(
        "60 ticks, {n} spheres, candidates={candidates}, impacts={impacts}, median step={:?}, p95={:?}",
        samples[30], samples[56]
    );
}
