#[path = "../benchmarks/impact_sheet.rs"]
mod impact_sheet;

use athena_impulse::{DVec3, core::snapshot::Snapshot};

// Independent vertical ray versus current triangle geometry, for this
// unfolded sheet only. Distinguish escaped particles from penetration.
fn check_positions(frame: &Snapshot) -> (usize, usize, f64) {
    let surface = &frame.surfaces[0];
    let mut below = 0;
    let mut outside = 0;
    let mut clearance = f64::INFINITY;
    for particle in &frame.instances[1] {
        let mut found = false;
        for face in &surface.faces {
            let [a, b, c] = face.map(|i| surface.points[i]);
            let p = particle.center;
            if p.x < a.x.min(b.x).min(c.x)
                || p.x > a.x.max(b.x).max(c.x)
                || p.y < a.y.min(b.y).min(c.y)
                || p.y > a.y.max(b.y).max(c.y)
            {
                continue;
            }
            let u = b - a;
            let v = c - a;
            let d = p - a;
            let z = u.cross(v).dot(DVec3::Z);
            if z.abs() < 1e-12 {
                continue;
            }
            let s = d.cross(v).z / z;
            let t = u.cross(d).z / z;
            if s >= -1e-9 && t >= -1e-9 && s + t <= 1.0 + 1e-9 {
                let gap = d.z - s * u.z - t * v.z;
                below += usize::from(gap < 0.0);
                clearance = clearance.min(gap);
                found = true;
                break;
            }
        }
        outside += usize::from(!found);
    }
    (below, outside, clearance)
}

fn main() {
    for subdivisions in [1, 2] {
        let mut experiment = impact_sheet::Experiment::new();
        let mut counts = [0_usize; 3];
        let mut drift = 0.0_f64;
        let mut sag = 0.0_f64;
        let mut lowest = 1.0_f64;
        let mut min_gap = f64::INFINITY;
        let mut max_below = 0;
        let mut max_outside = 0;
        let start = std::time::Instant::now();
        for tick in 1..=720 {
            let r = experiment.advance(subdivisions).unwrap();
            counts[0] += r.rigid_grid;
            counts[1] += r.rigid_fabric;
            counts[2] += r.material_fabric;
            drift = drift.max(
                (r.granular_impulse + r.rigid_impulse + r.fabric_impulse + r.support_impulse).length(),
            );
            if tick % 6 == 0 {
                let frame = experiment.sample();
                sag = sag.max(-frame.surfaces[0].points[144].z);
                lowest = lowest.min(frame.instances[0][0].center.z);
                let (below, outside, clearance) = check_positions(&frame);
                min_gap = min_gap.min(clearance);
                max_below = max_below.max(below);
                max_outside = max_outside.max(outside);
                if tick % 180 == 0 {
                    println!(
                        "time={:.3} ball={:.5} below={below} sag={sag:.6}",
                        frame.seconds, frame.instances[0][0].center
                    );
                }
            }
        }
        println!(
            "subdivisions {subdivisions} counts={counts:?} imbalance={drift:e} lowest={lowest:.6} min_gap={min_gap:.6} max_below={max_below} max_outside={max_outside} runtime={:?}",
            start.elapsed()
        );
        assert_eq!((max_below, max_outside), (0, 0));
        assert!(min_gap > 0.0);
        assert!(counts.iter().all(|&n| n > 0) && drift < 1e-10);
    }
}

#[test]
fn sphere_sand_and_sheet_remain_coupled_at_both_resolutions() {
    main();
}
