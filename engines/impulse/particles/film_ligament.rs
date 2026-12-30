//! Local free-surface Navier-Stokes solve in a translating rim parcel.
//! Units are one initial neck radius and its inertial capillary time.
//! Positive level set is liquid. Velocities live on the upper MAC faces.
use crate::{flip::Surface, spatial::uniform_grid::Layout};
use glam::{DVec3, IVec3};
#[path = "film_spray.rs"]
mod spray;
pub use spray::{LigamentSpray, Packet};

pub struct Ligament {
    grid: Layout,
    stride: [usize; 3],
    points: Vec<(usize, DVec3)>,
    h: f64,
    phi: Vec<f64>,
    velocity: Vec<DVec3>,
    target: f64,
    oh: f64,
    radius: f64,
    capillary: f64,
    time: f64,
}

impl Ligament {
    /// A detached, pre-stretched packet with a neck and two end bulbs.
    /// Set cells per neck radius independently of the physical volume.
    pub fn new(volume: f64, density: f64, tension: f64, viscosity: f64, resolution: usize) -> Self {
        assert!(volume > 0. && density > 0. && tension > 0. && viscosity >= 0.);
        assert!((3..=32).contains(&resolution));
        let size = IVec3::new(16, 8, 8) * resolution as i32;
        let grid = Layout {
            size,
        };
        let len = grid.index(size) + 1;
        let h = 1. / resolution as f64;
        let mut points = Vec::new();
        let mut phi = vec![-4.; len];
        let mut velocity = vec![DVec3::ZERO; len];
        for p in grid.cells() {
            if p.min_element() < 1 {
                continue;
            }
            let i = grid.index(p);
            let x = ((p - size / 2).as_dvec3() + DVec3::new(0., 0.5, 0.5)) * h;
            // A small transverse bend breaks axial symmetry. A smooth
            // union avoids a kink at the join of each bulb and the thread.
            let b = x.x.abs();
            let y = x.y - 0.1 * (0.8 * x.x).sin();
            let r = y.hypot(x.z);
            let neck = 1. - r.hypot((b - 3.3).max(0.));
            let bulb = 1.68 - r.hypot(b - 3.3);
            phi[i] = neck.max(bulb) + (0.8 - (neck - bulb).abs()).max(0.).powi(2) / 3.2;
            // Extensional flow with zero initial divergence.
            let axial = 0.42 * (x.x + 0.5 * h).tanh();
            let gradient = (axial - 0.42 * (x.x - 0.5 * h).tanh()) / h;
            velocity[i] =
                DVec3::new(axial, -0.5 * gradient * (x.y + 0.5 * h), -0.5 * gradient * (x.z + 0.5 * h));
            points.push((i, p.as_dvec3()));
        }
        let target = Self::measure(&phi, h, 0.);
        let radius = (volume / target).cbrt();
        Self {
            grid,
            stride: IVec3::AXES.map(|v| {
                grid.index(v)
            }),
            points,
            h,
            phi,
            velocity,
            target,
            oh: viscosity / (density * tension * radius).sqrt(),
            capillary: (density * radius.powi(3) / tension).sqrt(),
            radius,
            time: 0.,
        }
    }

    pub fn time_scale(&self) -> f64 {
        self.capillary
    }

    pub fn length_scale(&self) -> f64 {
        self.radius
    }

    fn measure(field: &[f64], h: f64, offset: f64) -> f64 {
        let mut sum = 0.;
        for &d in field {
            sum += ((d + offset) / h + 0.5).clamp(0., 1.);
        }
        sum * h.powi(3)
    }

    pub fn volume(&self) -> f64 {
        Self::measure(&self.phi, self.h, 0.) * self.radius.powi(3)
    }

    pub fn surface(&self) -> Surface {
        self.contour(&self.phi)
    }

    pub fn snapshot(&self) -> Vec<f64> {
        self.phi.clone()
    }

    pub fn interpolate(&self, prior: &[f64], fraction: f64) -> (Surface, Vec<DVec3>) {
        assert_eq!(prior.len(), self.phi.len());
        assert!((0.0..=1.0).contains(&fraction));
        let field: Vec<_> = prior.iter().zip(&self.phi).map(|(a, b)| {
            a + fraction * (b - a)
        }).collect();
        let mesh = self.contour(&field);
        let normals = mesh
            .vertices
            .iter()
            .map(|p| {
                let x = *p / (self.radius * self.h)
                    + (self.grid.size.as_dvec3() - DVec3::new(0., 1., 1.)) * 0.5;
                let grad = DVec3::from_array(
                    self.stride.map(|d| {
                        self.sample(x, |i| {
                            field[i - d] - field[i + d]
                        })
                    }),
                );
                grad.normalize_or_zero()
            })
            .collect();
        (mesh, normals)
    }

    fn contour(&self, field: &[f64]) -> Surface {
        let dx = self.h * self.radius;
        Surface::contour(
            field,
            self.grid,
            (DVec3::new(0., 1., 1.) - self.grid.size.as_dvec3()) * (0.5 * dx),
            dx,
            0.,
        )
    }

    fn sample(&self, x: DVec3, field: impl Fn(usize) -> f64) -> f64 {
        let x = x.clamp(DVec3::ONE, self.grid.size.as_dvec3() - 1.001);
        let i = self.grid.index(x.as_ivec3());
        let f = x.fract();
        let [_, y, z] = self.stride;
        let row = |j| {
            field(j) * (1. - f.x) + field(j + 1) * f.x
        };
        let plane = |j| {
            row(j) * (1. - f.y) + row(j + y) * f.y
        };
        plane(i) * (1. - f.z) + plane(i + z) * f.z
    }

    fn flow(&self, x: DVec3) -> DVec3 {
        DVec3::from_array(std::array::from_fn(|a| {
            self.sample(x - 0.5 * DVec3::AXES[a], |i| {
                self.velocity[i][a]
            })
        }))
    }

    // Extend projected face velocities into a narrow gas band for
    // backtracing. Air has prescribed pressure and negligible inertia.
    fn extend(&mut self) {
        for a in 0..3 {
            let d = self.stride[a];
            let mut layer = vec![5; self.phi.len()];
            let mut band = Vec::new();
            for &(i, _) in &self.points {
                let q = self.phi[i].max(self.phi[i + d]);
                if q > 0. {
                    layer[i] = 0;
                } else if q > -4. * self.h {
                    band.push(i);
                }
            }
            for level in 1..=4 {
                for &i in &band {
                    if layer[i] < level {
                        continue;
                    }
                    let mut n = 0;
                    let mut sum = 0.;
                    for d in self.stride {
                        for j in [i - d, i + d] {
                            if layer[j] < level {
                                n += 1;
                                sum += self.velocity[j][a];
                            }
                        }
                    }
                    if n > 0 {
                        self.velocity[i][a] = sum / f64::from(n);
                        layer[i] = level;
                    }
                }
            }
        }
    }

    fn advect(&mut self, dt: f64) {
        self.extend();
        let mut phi = self.phi.clone();
        let mut u = vec![DVec3::ZERO; phi.len()];
        let trace = |x| {
            let half = x - self.flow(x) * (0.5 * dt / self.h);
            x - self.flow(half) * (dt / self.h)
        };
        for &(i, x) in &self.points {
            if self.phi[i] < -3. * self.h {
                continue;
            }
            phi[i] = self.sample(trace(x), |j| {
                self.phi[j]
            });
            for a in 0..3 {
                let offset = 0.5 * DVec3::AXES[a];
                let mut lap = 0.;
                for d in self.stride {
                    lap += self.velocity[i - d][a] + self.velocity[i + d][a] - 2. * self.velocity[i][a];
                }
                u[i][a] = self.sample(trace(x + offset) - offset, |j| {
                    self.velocity[j][a]
                })
                    + self.oh * dt * lap / self.h.powi(2);
            }
        }
        self.phi = phi;
        self.velocity = u;
    }

    fn redistance(&mut self) {
        // Godunov reinitialization with the original smoothed sign.
        let h = self.h;
        let mut next = self.phi.clone();
        let mut band = Vec::new();

        for &(i, _) in &self.points {
            let q = self.phi[i];
            if q > -4. * h {
                band.push((i, q / q.hypot(h)));
            }
        }
        for _ in 0..3 {
            for &(i, sign) in &band {
                let p = self.phi[i];
                let mut grad = 0.;
                for d in self.stride {
                    let left = (p - self.phi[i - d]) * sign.signum();
                    let right = (p - self.phi[i + d]) * sign.signum();
                    grad += left.max(right).max(0.).powi(2);
                }
                next[i] = p + 0.26 * sign * (h - grad.sqrt());
            }
            std::mem::swap(&mut next, &mut self.phi);
        }
        // Solve for the interface offset restoring the initial liquid volume.
        let mut offset = 0.;
        for _ in 0..6 {
            let mut sum = 0.;
            let mut active = 0.;
            for &(i, _) in &band {
                let f = ((self.phi[i] + offset) / h + 0.5).clamp(0., 1.);
                sum += f;
                if f > 0. && f < 1. {
                    active += 1.;
                }
            }
            assert!(active > 0.);
            let change = (self.target / h.powi(3) - sum) * h / active;
            offset += change;
            if change.abs() < 1e-12 {
                break;
            }
        }
        for (i, _) in band {
            self.phi[i] += offset;
        }
    }

    fn project(&mut self, dt: f64) {
        let h = self.h;
        let mut normal = vec![DVec3::ZERO; self.phi.len()];
        let mut curvature = vec![0.; self.phi.len()];
        let mut pressure = vec![0.; self.phi.len()];
        for &(i, _) in &self.points {
            if self.phi[i].abs() < 3.5 * h {
                normal[i] = DVec3::from_array(self.stride.map(|d| {
                    self.phi[i - d] - self.phi[i + d]
                }))
                    .normalize_or_zero();
            }
        }
        for &(i, _) in &self.points {
            if self.phi[i].abs() < 2. * h {
                for (a, d) in self.stride.into_iter().enumerate() {
                    curvature[i] += (normal[i + d][a] - normal[i - d][a]) / (2. * h);
                }
            }
        }
        let mut rows = Vec::new();
        let mut faces = Vec::new();
        for &(i, _) in &self.points {
            if self.phi[i] <= 0. {
                continue;
            }
            let mut diag = 0.;
            let mut rhs = 0.;
            let mut neighbors = [0; 6];
            for (a, d) in self.stride.into_iter().enumerate() {
                rhs -= (self.velocity[i][a] - self.velocity[i - d][a]) * h / dt;
                for (side, j) in [i - d, i + d].into_iter().enumerate() {
                    let face = i.min(j);
                    if self.phi[j] > 0. {
                        neighbors[2 * a + side] = j;
                        diag += 1.;
                        if j > i {
                            faces.push((face, a, i, j, 0., 1.));
                        }
                    } else {
                        // Young-Laplace Dirichlet value at the actual crossing.
                        let t = self.phi[i] / (self.phi[i] - self.phi[j]);
                        let jump = curvature[i] + t * (curvature[j] - curvature[i]);
                        let w = t.max(0.05).recip();
                        diag += w;
                        rhs += w * jump;
                        let sign = if i < j {
                            1.
                        } else {
                            -1.
                        };
                        faces.push((face, a, i, 0, jump, sign * w));
                    }
                }
            }
            rows.push((i, neighbors, rhs, diag.recip()));
        }
        // Successive over-relaxation. Slot zero is a fixed air sentinel.
        for _ in 0..120 {
            let mut error = 0.0_f64;
            for &(i, neighbors, rhs, inverse) in &rows {
                let mut sum = rhs;
                for j in neighbors {
                    sum += pressure[j];
                }
                let correction = sum * inverse - pressure[i];
                error = error.max(correction.abs());
                pressure[i] += 1.55 * correction;
            }
            if error < 1e-7 {
                break;
            }
        }
        for (face, a, i, j, jump, w) in faces {
            self.velocity[face][a] += dt / h * w * (pressure[i] - pressure[j] - jump);
        }
    }

    /// Advance to a physical time in seconds. The time step is limited by
    /// advection, surface tension and explicit viscosity independently.
    pub fn advance_to(&mut self, seconds: f64) {
        let end = seconds / self.capillary;
        assert!(end.is_finite() && end >= self.time);
        while self.time < end {
            let mut speed = 0.0_f64;
            for &(i, _) in &self.points {
                if self.phi[i] > -self.h {
                    speed = speed.max(self.velocity[i].length());
                }
            }
            let dt = (end - self.time)
                .min(0.38 * self.h.powf(1.5))
                .min(0.48 * self.h / speed)
                .min(0.14 * self.h.powi(2) / self.oh);
            assert!(dt > 0. && self.time + dt > self.time);
            self.advect(dt);
            self.redistance();
            self.project(dt);
            self.time += dt;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn closed_components(mesh: &Surface) -> Vec<usize> {
        let mut adjacent = vec![Vec::new(); mesh.vertices.len()];
        let mut edges = std::collections::BTreeMap::new();
        for tri in &mesh.triangles {
            for j in 0..3 {
                let a = tri[j] as usize;
                let b = tri[(j + 1) % 3] as usize;
                adjacent[a].push(b);
                adjacent[b].push(a);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        for count in edges.values() {
            assert_eq!(*count, 2);
        }
        let mut seen = vec![false; adjacent.len()];
        let mut sizes = Vec::new();
        for i in 0..seen.len() {
            if seen[i] {
                continue;
            }
            let mut stack = vec![i];
            let mut size = 0;
            while let Some(j) = stack.pop() {
                if !seen[j] {
                    seen[j] = true;
                    size += 1;
                    stack.extend_from_slice(&adjacent[j]);
                }
            }
            sizes.push(size);
        }
        sizes.sort_unstable();
        sizes
    }

    #[test]
    fn ligament_neck_breaks_on_three_grids() {
        for res in [4, 6, 8] {
            let mut jet = Ligament::new(1e-12, 1000., 0.032, 0.001, res);
            let dx = jet.length_scale();
            let mut split = false;
            for step in 0..=20 {
                jet.advance_to(step as f64 * 0.25 * jet.time_scale());
                let profile = jet
                    .points
                    .iter()
                    .filter(|(_, p)| {
                        p.x == 8. * res as f64
                    })
                    .map(|&(i, _)| {
                        jet.phi[i]
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                let mesh = jet.surface();
                let error = (mesh.volume() / jet.volume() - 1.).abs();
                println!(
                    "resolution {res}, radius {dx}, step {step}, throat {profile}, volume error {error}"
                );
                assert!((jet.volume() / 1e-12 - 1.).abs() < 1e-8);
                assert!(error < 0.025);
                if step == 0 {
                    assert_eq!(closed_components(&mesh).len(), 1);
                    assert!(profile > 1. - 1. / res as f64);
                }
                if step == 20 {
                    let sizes = closed_components(&mesh);
                    println!("closed component sizes {sizes:?}");
                    assert_eq!(sizes.len(), 2);
                    assert!(sizes[0] > mesh.vertices.len() / 3);
                }
                if profile < -jet.h {
                    split = true;
                }
            }
            assert!(split);
        }
    }
}
