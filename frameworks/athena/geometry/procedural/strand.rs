//! Sweep a circular section along a cached, deforming centreline.
//! The number of rings and their corner indices stay fixed across frames.
use anyhow::{Result, ensure};
use glam::{DQuat, DVec3, Vec4};
use athena_impulse::core::snapshot::Skin;

pub struct Strand {
    pub paint: Vec4,
    pub radius: f64,
    pub knots: Vec<DVec3>,
}

const STEPS: usize = 4;
const SIDES: usize = 24;

fn sample(p: &[DVec3], i: usize, t: f64) -> (DVec3, DVec3) {
    let a = p[i];
    let b = p[i + 1];
    let m = if i == 0 {
        b - a
    } else {
        (b - p[i - 1]) * 0.5
    };
    let n = if i + 2 == p.len() {
        b - a
    } else {
        (p[i + 2] - a) * 0.5
    };
    let h = 3. * (b - a) - 2. * m - n;
    let k = 2. * (a - b) + m + n;
    (a + t * (m + t * (h + t * k)), m + t * (2. * h + 3. * t * k))
}

impl Strand {
    pub fn sweep(&self) -> Result<Skin> {
        let p = &self.knots;
        ensure!(p.len() >= 2 && self.radius.is_finite() && self.radius > 0., "invalid strand");
        let mut skin = Skin::default();
        let rings = (p.len() - 1) * STEPS + 1;
        let mut previous = DVec3::X;
        let mut axis = DVec3::Y;
        for ring in 0..rings {
            let segment = (ring / STEPS).min(p.len() - 2);
            let t = (ring - segment * STEPS) as f64 / STEPS as f64;
            let (center, velocity) = sample(p, segment, t);
            let tangent = velocity.normalize_or_zero();
            ensure!(tangent.is_normalized(), "collapsed strand tangent");
            if ring == 0 {
                // The shot bends in XZ. Project its lateral axis to select
                // the seam consistently when the ends point downwards.
                axis = DVec3::Y;
                if tangent.y.abs() > 0.99 {
                    axis = DVec3::X;
                }
            } else {
                axis = DQuat::from_rotation_arc(previous, tangent) * axis;
            }
            let normal = tangent.cross(axis).normalize();
            axis = normal.cross(tangent);
            previous = tangent;
            for j in 0..SIDES {
                let phi = std::f64::consts::TAU * j as f64 / SIDES as f64;
                let radial = axis * phi.cos() + normal * phi.sin();
                skin.points.push(center + radial * self.radius);
                if ring > 0 {
                    let a = (ring - 1) * SIDES + j;
                    let b = (ring - 1) * SIDES + (j + 1) % SIDES;
                    skin.faces.push([a, b, a + SIDES]);
                    skin.faces.push([b, b + SIDES, a + SIDES]);
                }
            }
        }
        // Both ends of the tube are seated in the tip and ferrule.
        Ok(skin)
    }
}

#[test]
fn bending_preserves_knots_radius_and_index_order() -> Result<()> {
    let mut rod = Strand {
        paint: Vec4::ONE,
        radius: 0.06,
        knots: vec![DVec3::ZERO, DVec3::X, DVec3::X * 2.],
    };
    let straight = rod.sweep()?;
    rod.knots[1].z += 0.5;
    let bent = rod.sweep()?;
    assert_eq!(straight.faces, bent.faces);
    for (i, &knot) in rod.knots.iter().enumerate() {
        let first = i * STEPS * SIDES;
        let ring = &bent.points[first..first + SIDES];
        let mean = ring.iter().copied().sum::<DVec3>() / SIDES as f64;
        assert!(mean.distance(knot) < 1e-10);
        for point in ring {
            assert!((point.distance(knot) - rod.radius).abs() < 1e-10);
        }
    }
    for [a, b, c] in straight.faces {
        let origin = straight.points[a];
        let n = (straight.points[b] - origin).cross(straight.points[c] - origin);
        assert!(n.dot(origin) > 0.);
    }
    rod.knots.fill(DVec3::ZERO);
    assert!(rod.sweep().is_err());
    Ok(())
}
