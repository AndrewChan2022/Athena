//! Isotropic particle splatting and indexed marching tetrahedra.
use crate::DVec3;
use crate::core::fluid::{Marker, Tank, lattice};
use crate::spatial::uniform_grid::Layout;
use glam::IVec3;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::io::{self, Write};

#[derive(Default)]
pub struct Surface {
    pub vertices: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
}

impl Surface {
    /// Reconstruct the half-rest-density isosurface. The two-cell halo closes
    /// the mesh even when liquid reaches a wall. Cell size is in meters.
    pub fn reconstruct(particles: &[Marker], tank: Tank, spacing: f64, cell: f64) -> Self {
        Self::extract(particles, tank, spacing, cell, None)
    }

    /// Match a prescribed total liquid volume by varying the density threshold.
    /// This changes only the reconstructed surface, never particle positions.
    pub fn reconstruct_volume(
        particles: &[Marker],
        tank: Tank,
        spacing: f64,
        cell: f64,
        volume: f64,
    ) -> Self {
        assert!(volume.is_finite() && volume > 0.0 && !particles.is_empty());
        Self::extract(particles, tank, spacing, cell, Some(volume))
    }

    pub fn volume(&self) -> f64 {
        let origin = self.vertices.first().copied().unwrap_or_default();
        let mut total = 0.0;
        for triangle in &self.triangles {
            let [a, b, c] = triangle.map(|i| self.vertices[i as usize] - origin);
            total += a.dot(b.cross(c));
        }
        total.abs() / 6.0
    }

    fn extract(particles: &[Marker], tank: Tank, spacing: f64, cell: f64, target: Option<f64>) -> Self {
        assert!(spacing.is_finite() && spacing > 0.0 && cell <= spacing);
        let size = lattice(tank.max - tank.min, cell);
        let layout = Layout {
            size: IVec3::from_array(size.map(|v| v as i32 + 4)),
        };
        let origin = tank.min - 2.0 * cell;
        let mut field = vec![0.0; layout.index(layout.size) + 1];
        let radius = 2.0 * spacing;
        let scale = 315.0 / (64.0 * PI) * (spacing / radius).powi(3);
        for p in particles {
            let center = (p.position - origin) / cell;
            let reach = radius / cell;
            let lo = (center - reach).ceil().as_ivec3().max(IVec3::ONE);
            let hi = (center + reach).floor().as_ivec3().min(layout.size - IVec3::ONE);
            for z in lo.z..=hi.z {
                for y in lo.y..=hi.y {
                    for x in lo.x..=hi.x {
                        let q = IVec3::new(x, y, z);
                        let d2 = q.as_dvec3().distance_squared(center);
                        field[layout.index(q)] += scale * (1.0 - d2 / (reach * reach)).max(0.0).powi(3);
                    }
                }
            }
        }
        let Some(target) = target else {
            return Self::contour(&field, layout, origin, cell, 0.5);
        };
        let mut lo = 0.0;
        let mut hi = field.iter().copied().fold(0.0, f64::max);
        let mut best = Self::default();
        let mut error = f64::INFINITY;
        // Enclosed volume is monotone for a piecewise linear scalar field.
        // Keep the closest surface when the requested volume is unattainable.
        for _ in 0..16 {
            let threshold = (lo + hi) * 0.5;
            let mesh = Self::contour(&field, layout, origin, cell, threshold);
            let volume = mesh.volume();
            if (volume - target).abs() < error {
                error = (volume - target).abs();
                best = mesh;
            }
            if error <= target * 0.0005 {
                break;
            }
            if volume > target {
                lo = threshold;
            } else {
                hi = threshold;
            }
        }
        best
    }

    pub(crate) fn contour(field: &[f64], layout: Layout, origin: DVec3, cell: f64, threshold: f64) -> Self {
        let mut mesh = Self::default();
        let mut edges = HashMap::new();
        let corners = [
            IVec3::ZERO,
            IVec3::X,
            IVec3::Y,
            IVec3::X + IVec3::Y,
            IVec3::Z,
            IVec3::X + IVec3::Z,
            IVec3::Y + IVec3::Z,
            IVec3::ONE,
        ];
        for base in layout.cells() {
            let indices = corners.map(|v| layout.index(base + v));
            let values = indices.map(|i| field[i] - threshold);
            if values.iter().all(|v| *v <= 0.0) || values.iter().all(|v| *v > 0.0) {
                continue;
            }
            let coords = corners.map(|v| origin + (base + v).as_dvec3() * cell);
            // All neighboring cubes use the same face diagonals.
            for [u, v] in [[1, 3], [3, 2], [2, 6], [6, 4], [4, 5], [5, 1]] {
                let mut inside = [0; 4];
                let mut outside = [0; 4];
                let mut ni = 0;
                let mut no = 0;
                for i in [0, u, v, 7] {
                    if values[i] > 0.0 {
                        inside[ni] = i;
                        ni += 1;
                    } else {
                        outside[no] = i;
                        no += 1;
                    }
                }
                if ni == 0 || no == 0 {
                    continue;
                }
                let mut cut = |a: usize, b: usize| {
                    let i = indices[a];
                    let j = indices[b];
                    *edges.entry((i.min(j), i.max(j))).or_insert_with(|| {
                        let t = values[a] / (values[a] - values[b]);
                        let id = u32::try_from(mesh.vertices.len()).unwrap();
                        mesh.vertices.push(coords[a].lerp(coords[b], t));
                        id
                    })
                };
                let start = mesh.triangles.len();
                if ni == 2 {
                    let a = cut(inside[0], outside[0]);
                    let b = cut(inside[0], outside[1]);
                    let c = cut(inside[1], outside[1]);
                    let d = cut(inside[1], outside[0]);
                    mesh.triangles.push([a, b, c]);
                    mesh.triangles.push([a, c, d]);
                } else {
                    let (single, others) = if ni == 1 {
                        (inside[0], outside)
                    } else {
                        (outside[0], inside)
                    };
                    mesh.triangles.push([
                        cut(single, others[0]),
                        cut(single, others[1]),
                        cut(single, others[2]),
                    ]);
                }
                let direction = coords[outside[0]] - coords[inside[0]];
                for triangle in &mut mesh.triangles[start..] {
                    let [a, b, c] = triangle.map(|i| mesh.vertices[i as usize]);
                    if (b - a).cross(c - a).dot(direction) < 0.0 {
                        triangle.swap(1, 2);
                    }
                }
            }
        }
        mesh
    }

    pub fn write_obj(&self, mut writer: impl Write) -> io::Result<()> {
        for p in &self.vertices {
            writeln!(writer, "v {} {} {}", p.x, p.y, p.z)?;
        }
        for [a, b, c] in &self.triangles {
            writeln!(writer, "f {} {} {}", a + 1, b + 1, c + 1)?;
        }
        writer.flush()
    }
}
