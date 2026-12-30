//! Equal-mass 3D liquid solvers in SI units. The caller owns time and rendering.

use crate::DVec3;
use glam::DMat3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Marker {
    pub position: DVec3,
    pub velocity: DVec3,
    /// Rows of the local velocity gradient used by APIC.
    pub affine: DMat3,
}

impl Marker {
    pub fn new(position: DVec3, velocity: DVec3) -> Self {
        assert!(position.is_finite() && velocity.is_finite());
        Self {
            position,
            velocity,
            affine: DMat3::ZERO,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Tank {
    pub min: DVec3,
    pub max: DVec3,
}

impl Tank {
    pub fn new(min: DVec3, max: DVec3) -> Self {
        assert!(min.is_finite() && max.is_finite() && min.cmplt(max).all());
        Self {
            min,
            max,
        }
    }

    pub fn block(self, spacing: f64) -> Vec<Marker> {
        let size = lattice(self.max - self.min, spacing);
        let mut result = Vec::new();
        for z in 0..size[2] {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let cell = DVec3::new(x as f64, y as f64, z as f64);
                    result.push(Marker::new(self.min + (cell + 0.5) * spacing, DVec3::ZERO));
                }
            }
        }
        result
    }

    pub(crate) fn contain(self, p: &mut Marker, radius: f64) {
        let min = self.min + radius;
        let max = self.max - radius;
        for a in 0..3 {
            if p.position[a] <= min[a] {
                p.position[a] = min[a];
                p.velocity[a] = p.velocity[a].max(0.0);
            }
            if p.position[a] >= max[a] {
                p.position[a] = max[a];
                p.velocity[a] = p.velocity[a].min(0.0);
            }
        }
    }
}

pub(crate) fn lattice(extent: DVec3, spacing: f64) -> [usize; 3] {
    assert!(spacing > 0.0 && spacing.is_finite());
    let cells = extent / spacing;
    assert!(cells.round().min_element() >= 1.0 && cells.max_element() < i32::MAX as f64);
    assert!((cells.round() - cells).abs().max_element() < 1e-7, "use whole cells");
    cells.round().as_uvec3().to_array().map(|n| n as usize)
}
