//! Reconstruct geometry and transported material coordinates from the same
//! particle neighbourhood. Marker order must match the initial reference map.
use super::Surface;
use crate::core::fluid::{Tank, lattice};
use crate::spatial::uniform_grid::Layout;
use glam::{DVec3, IVec3, Vec3, Vec4};

pub struct MappedSurface {
    pub surface: Surface,
    pub reference: Vec<Vec3>,
}

impl MappedSurface {
    /// Poly6 density for the bulk and a minimum kernel for thin sheets and
    /// single markers that would otherwise vanish at half rest density.
    pub fn reconstruct(
        current: &[Vec3],
        reference: &[Vec3],
        tank: Tank,
        spacing: f64,
        cell: f64,
    ) -> Self {
        assert_eq!(current.len(), reference.len());
        assert!(spacing.is_finite() && cell > 0. && cell <= spacing);
        let cells = lattice(tank.max - tank.min, cell);
        let layout = Layout {
            size: IVec3::from_array(cells.map(|n| {
                n as i32 + 4
            })),
        };
        let origin = tank.min - 2. * cell;
        let n = layout.index(layout.size) + 1;
        let mut density = vec![0f64; n];
        let mut map = vec![Vec4::ZERO; n];
        let support = (2.65 * spacing / cell) as f32;
        let inv = 1. / (support * support);
        let scale = 315. / (64. * std::f64::consts::PI * 2.65f64.powi(3));
        let splat = |p: Vec3, add: &mut dyn FnMut(usize, f32)| {
            let lo = (p - support).ceil().as_ivec3().max(IVec3::ONE);
            let hi = (p + support).floor().as_ivec3().min(layout.size - IVec3::ONE);
            for k in lo.z..=hi.z {
                for j in lo.y..=hi.y {
                    for i in lo.x..=hi.x {
                        let q = IVec3::new(i, j, k);
                        let d2 = q.as_vec3().distance_squared(p) * inv;
                        if d2 < 1. {
                            add(layout.index(q), (1. - d2).powi(3));
                        }
                    }
                }
            }
        };
        for (&x, &rest) in current.iter().zip(reference) {
            assert!(x.is_finite() && rest.is_finite());
            let p = ((x.as_dvec3() - origin) / cell).as_vec3();
            splat(p, &mut |id, w| {
                map[id] += (rest - x).extend(1.) * w;
            });
        }
        for (value, record) in density.iter_mut().zip(&map) {
            *value = scale * f64::from(record.w);
        }
        // Compensate for missing neighbours once per marker. Keeping this
        // correction constant across each kernel prevents holes in sheets.
        for &x in current {
            let p = ((x.as_dvec3() - origin) / cell).as_vec3();
            let q = p.round().as_ivec3().clamp(IVec3::ONE, layout.size - 1);
            let sum = map[layout.index(q)].w;
            let factor = 0.91 / f64::from(sum.max(1.)) - scale;
            if factor > 0. {
                splat(p, &mut |id, w| {
                    density[id] += factor * f64::from(w);
                });
            }
        }
        let surface = Surface::contour(&density, layout, origin, cell, 0.5);
        // Sample displacement rather than absolute positions. This preserves
        // translations exactly and leaves an undeformed texture continuous.
        let mut labels = Vec::with_capacity(surface.vertices.len());
        for &v in &surface.vertices {
            let q = (v - origin) / cell;
            let lower = q.floor().as_ivec3();
            let f = (q - lower.as_dvec3()).as_vec3();
            let mut moment = Vec4::ZERO;
            for k in 0..8 {
                let delta = IVec3::new(k & 1, (k >> 1) & 1, k >> 2);
                let w = Vec3::ONE - (f - delta.as_vec3()).abs();
                moment += map[layout.index(lower + delta)] * (w.x * w.y * w.z);
            }
            labels.push(v.as_vec3() + moment.truncate() / moment.w.max(1e-12));
        }
        Self {
            surface,
            reference: labels,
        }
    }

    /// Alternating Laplacian passes reduce grid ripples. Apply the same
    /// operator to both fields so smoothing cannot detach the texture.
    pub fn smooth(&mut self, pairs: usize) {
        let n = self.surface.vertices.len();
        let mut work = vec![(DVec3::ZERO, Vec3::ZERO, 0u32); n];
        for _ in 0..pairs {
            for scale in [0.54, -0.51] {
                work.fill((DVec3::ZERO, Vec3::ZERO, 0));
                for face in &self.surface.triangles {
                    for k in 0..3 {
                        let i = face[k] as usize;
                        let j = face[(k + 1) % 3] as usize;
                        work[i].0 += self.surface.vertices[j];
                        work[i].1 += self.reference[j];
                        work[i].2 += 1;
                    }
                }
                for (i, &(point, uvw, count)) in work.iter().enumerate() {
                    if count > 0 {
                        self.surface.vertices[i] =
                            self.surface.vertices[i].lerp(point / f64::from(count), scale);
                        self.reference[i] = self.reference[i].lerp(uvw / count as f32, scale as f32);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translating_a_detached_drop_preserves_grain() {
        let tank = Tank::new(-DVec3::ONE, DVec3::ONE);
        let rest = Vec3::new(0.13, -0.07, 0.12);
        let delta = Vec3::new(0.19, 0.12, -0.31);
        let mut mesh = MappedSurface::reconstruct(&[rest + delta], &[rest], tank, 0.2, 0.05);
        mesh.smooth(2);
        assert!(mesh.surface.volume() > 0.);
        for (&p, &label) in mesh.surface.vertices.iter().zip(&mesh.reference) {
            assert!((p.as_vec3() - label).abs_diff_eq(delta, 1e-6));
        }
    }
}
