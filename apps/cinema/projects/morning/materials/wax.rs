//! A single closed interface for the candle body, lip, drips and melt pool.
//! Keep the wick, flame and plume in the animated shot.
use glam::Vec3;
use athena_prism::{Mesh, Vertex, geometry::Surface};
use std::f32::consts::TAU;

const SIDES: usize = 192;

fn ring(column: usize, radius: f32, height: f32, dynamic: bool) -> Vec3 {
    let a = TAU * column as f32 / SIDES as f32;
    let radial = if dynamic {
        // Confine the sculpted rim to the wall. A radial ridge through
        // the pool would drive reflections independently of the solver.
        let t = ((radius - 0.22) / 0.16).clamp(0., 1.);
        t * t * (3. - 2. * t)
    } else {
        (radius / 0.36).min(1.)
    };
    let blend = ((height - 1.08) / 0.26).clamp(0., 1.) * radial;
    let rim = 0.021 * (3. * a).sin() + 0.013 * (7. * a - 0.7).cos() + 0.006 * (12. * a).sin();
    let mut r = radius;
    if !dynamic && radius >= 0.411 && height > 0.68 {
        // Each run ends in a rounded bead. All runs are displacements
        // of the same wall, so no overlapping inner interfaces remain.
        for i in 0..19 {
            let phase = i as f32 * 7.4;
            let theta = TAU * i as f32 / 19. + 0.068 * phase.sin();
            let length = 0.08 + 0.41 * phase.sin().powi(8);
            let tip = 1.32 - length;
            let spread = 0.062 + 0.033 * (2.1 * phase).cos().abs();
            let lateral = 2. * ((a - theta) * 0.5).sin() / spread;
            let below = ((tip - height) / 0.042).max(0.);
            let bead = (-((height - tip) / 0.053).powi(2)).exp();
            r += (0.021 + 0.022 * bead) * (-lateral * lateral - below * below).exp();
        }
    }
    Vec3::new(r * a.cos(), r * a.sin(), height + blend * rim)
}

pub(in crate::offline) fn candle() -> Mesh {
    skin(false)
}

pub(in crate::offline) fn pool() -> Mesh {
    skin(true)
}

fn skin(dynamic: bool) -> Mesh {
    let mut profile = vec![(0.40, 0.138), (0.427, 0.143), (0.432, 0.166)];
    if dynamic {
        for i in 1..=124 {
            let t = i as f32 / 124.;
            profile.push((0.429 - 0.016 * t, 0.166 + 1.154 * t));
        }
    } else {
        for i in 0..=60 {
            let t = i as f32 / 60.;
            profile.push((0.425 - 0.012 * t, 0.7 + 0.62 * t));
        }
    }
    if dynamic {
        // Resolve both sides of the lip. A chord nearly tangent to the
        // wall should change continuously as the light moves over it.
        let lip = [
            (0.413, 1.32),
            (0.412, 1.368),
            (0.406, 1.379),
            (0.374, 1.379),
            (0.342, 1.379),
            (0.352, 1.3582),
            (0.324, 1.336 + 0.18 * 0.324 * 0.324),
        ];
        for arc in lip.windows(4).step_by(3) {
            for i in 1..=14 {
                let t = i as f32 / 14.;
                let u = 1. - t;
                let weights = [u * u * u, 3. * t * u * u, 3. * t * t * u, t * t * t];
                let mut point = (0., 0.);
                for ((radius, height), weight) in arc.iter().zip(weights) {
                    point.0 += radius * weight;
                    point.1 += height * weight;
                }
                profile.push(point);
            }
        }
        // Keep a fixed ring topology for motion correspondence. Sample
        // the melt surface more finely than the thermal grid.
        for i in (1..=35).rev() {
            let r = i as f32 * 0.009;
            profile.push((r, 1.336 + 0.18 * r * r));
        }
    } else {
        profile.extend([(0.411, 1.352), (0.396, 1.37), (0.368, 1.378), (0.336, 1.374)]);
        profile.extend([(0.261, 1.349), (0.186, 1.34), (0.075, 1.336)]);
    }
    let mut rows = Vec::new();
    for (radius, height) in profile {
        let mut row = Vec::with_capacity(SIDES);
        for column in 0..SIDES {
            row.push(ring(column, radius, height, dynamic));
        }
        rows.push(row);
    }
    let last = rows.len() - 1;
    let corner = |j: usize, i: usize| {
        let azimuth = rows[j][(i + 1) % SIDES] - rows[j][(i + SIDES - 1) % SIDES];
        let along = rows[(j + 1).min(last)][i] - rows[j.saturating_sub(1)][i];
        Vertex::new(rows[j][i], azimuth.cross(along).normalize())
    };
    let mut surface = Surface::default();
    for i in 0..SIDES {
        let k = (i + 1) % SIDES;
        for j in 0..last {
            surface.quad([corner(j, i), corner(j, k), corner(j + 1, k), corner(j + 1, i)]);
        }
        for (row, left, right, z, n) in [(0, k, i, 0.138, -Vec3::Z), (last, i, k, 1.336, Vec3::Z)] {
            let cap = [
                Vertex::new(Vec3::Z * z, n),
                Vertex::new(rows[row][left], n),
                Vertex::new(rows[row][right], n),
            ];
            surface.triangle(cap, [false; 3]);
        }
    }
    surface.finish()
}
