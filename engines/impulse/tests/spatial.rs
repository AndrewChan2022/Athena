use athena_impulse::DVec3;
use athena_impulse::spatial::{AabbTree, Bounds, SpatialHash};

fn random(seed: &mut u64) -> f64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as f64 / u32::MAX as f64
}

#[test]
fn refits_and_resizes_match_brute_force() {
    let mut tree = AabbTree::default();
    let mut seed = 31;
    let mut pairs = Vec::new();
    for n in [0, 1, 2, 128, 128, 128, 128, 65, 0, 1] {
        let mut boxes = Vec::new();
        let mut expected = Vec::new();
        for i in 0..n {
            let center = DVec3::new(random(&mut seed), random(&mut seed), random(&mut seed));
            let h = 0.22 * random(&mut seed);
            let b = Bounds {
                min: center - h,
                max: center + h,
            };
            for (j, &other) in boxes.iter().enumerate() {
                if b.overlaps(other) {
                    expected.push((i, j));
                }
            }
            boxes.push(b);
        }
        tree.update(&boxes);
        tree.pairs(&mut pairs);
        assert_eq!(pairs, expected);
    }
}

#[test]
fn touching_bounds_are_inclusive() {
    let a = Bounds {
        min: DVec3::ZERO,
        max: DVec3::ONE,
    };
    let b = Bounds {
        min: DVec3::ONE,
        max: DVec3::splat(2.0),
    };
    let mut tree = AabbTree::default();
    tree.update(&[a, b]);
    let mut hits = Vec::new();
    tree.query(a, |i| {
        hits.push(i);
    });
    hits.sort_unstable();
    assert_eq!(hits, [0, 1]);
}

#[test]
fn sparse_grid_matches_radius_search_across_negative_cells() {
    let mut grid = SpatialHash::new(0.25);
    let mut seed = 17;
    let mut points = vec![DVec3::ZERO, DVec3::ZERO, -DVec3::X * 0.25];
    for _ in 0..512 {
        points.push(DVec3::new(random(&mut seed), random(&mut seed), random(&mut seed)) * 2.0 - 1.0);
    }
    let mut hits = Vec::new();
    grid.rebuild(&points);
    for &p in &points[..40] {
        for r in [0.0, 0.25, 0.72] {
            grid.within(p, r, &mut hits);
            hits.sort_unstable();
            let expected: Vec<_> = points
                .iter()
                .enumerate()
                .filter(|(_, q)| q.distance_squared(p) <= r * r)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(hits, expected);
        }
    }
    grid.rebuild(&[]);
    grid.within(DVec3::ZERO, 1.0, &mut hits);
    assert!(hits.is_empty());
}

#[test]
fn accelerated_and_exhaustive_worlds_replay_the_same_impacts_and_poses() {
    use athena_impulse::spatial::BroadPhase;
    use athena_impulse::{RigidBody, Settings, Shape, World};

    struct AllPairs;

    impl BroadPhase for AllPairs {
        fn candidates(&mut self, boxes: &[Bounds], out: &mut Vec<(usize, usize)>) {
            out.clear();
            for i in 0..boxes.len() {
                for j in 0..i {
                    out.push((i, j));
                }
            }
        }
    }

    let mut accelerated = World::default();
    let mut exhaustive = World::with_broad_phase(Settings::default(), Box::new(AllPairs));
    for i in 0..12 {
        let shape = match i % 3 {
            0 => Shape::Box(DVec3::splat(0.18)),
            1 => Shape::Ball(0.23),
            _ => Shape::Capsule {
                half_height: 0.12,
                radius: 0.1,
            },
        };
        let p = DVec3::new((i % 4) as f64 * 0.5, 0.0, 1.0 + 0.7 * (i / 4) as f64);
        let mut body = RigidBody::dynamic(shape, p, 1.0);
        body.velocity.x = 0.5 * (0.75 - p.x);
        accelerated.add(body.clone());
        exhaustive.add(body);
    }
    let mut hits = 0;
    for _ in 0..240 {
        assert_eq!(accelerated.step(), exhaustive.step());
        assert_eq!(accelerated.bodies(), exhaustive.bodies());
        hits += accelerated.statistics().contacts;
    }
    assert!(hits > 0);
}
