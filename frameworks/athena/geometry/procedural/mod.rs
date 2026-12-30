//! Procedural instance prototypes and strand sweeps.
pub mod strand;

use glam::Vec3;
use athena_prism::{Mesh, Vertex, geometry::Surface};

/// Low-poly unit sphere for instanced particle streams and CPU snapshots.
pub fn bead() -> Mesh {
    let mut out = Surface::default();
    let sample = |i: usize, j: usize| {
        let a = std::f32::consts::TAU * i as f32 / 16.0;
        let b = std::f32::consts::PI * (j as f32 / 10.0 - 0.5);
        let n = Vec3::new(a.cos() * b.cos(), a.sin() * b.cos(), b.sin());
        Vertex::new(n, n)
    };
    for j in 0..10 {
        for i in 0..16 {
            let a = sample(i, j);
            let b = sample(i + 1, j);
            let c = sample(i + 1, j + 1);
            let d = sample(i, j + 1);
            if j > 0 {
                out.triangle([a, b, c], [false; 3]);
            }
            if j < 9 {
                out.triangle([a, c, d], [false; 3]);
            }
        }
    }
    out.finish()
}
