//! Dynamic cohesive fracture and the original offline convex-cut helpers.
pub mod cohesive;
pub mod damage;
pub mod surface;
pub mod voronoi;
use crate::{DT, GRAVITY};
use glam::{DQuat, DVec3};

pub type Face = Vec<DVec3>;

#[derive(Clone, Copy)]
pub struct Breakable {
    pub toughness: f64,
}

impl Breakable {
    pub fn fails(self, mass: f64, closing_speed: f64) -> bool {
        0.5 * mass * closing_speed.max(0.0).powi(2) >= self.toughness
    }
}

pub struct Fragment {
    pub faces: Vec<Face>,
    pub center: DVec3,
    pub rotation: DQuat,
    pub velocity: DVec3,
    pub spin: DVec3,
}

fn bisect(faces: &[Face], point: DVec3, normal: DVec3) -> Vec<Face> {
    let mut result = Vec::new();
    let mut cap = Face::new();
    for face in faces {
        let mut clipped = Face::new();
        let mut a = *face.last().unwrap();
        for &b in face {
            let da = (a - point).dot(normal);
            let db = (b - point).dot(normal);
            if (da > 0.0) != (db > 0.0) {
                let p = a.lerp(b, da / (da - db));
                clipped.push(p);
                let mut duplicate = false;
                for q in &cap {
                    if q.distance_squared(p) < 1e-16 {
                        duplicate = true;
                        break;
                    }
                }
                if !duplicate {
                    cap.push(p);
                }
            }
            if db <= 0.0 {
                clipped.push(b);
            }
            a = b;
        }
        if clipped.len() >= 3 {
            result.push(clipped);
        }
    }
    if cap.len() >= 3 {
        let center = cap.iter().copied().sum::<DVec3>() / cap.len() as f64;
        let u = normal.any_orthonormal_vector();
        let v = normal.cross(u);
        cap.sort_by(|a, b| {
            let p = *a - center;
            let q = *b - center;
            p.dot(v).atan2(p.dot(u)).total_cmp(&q.dot(v).atan2(q.dot(u)))
        });
        result.push(cap);
    }
    result
}

fn centroid(faces: &[Face]) -> DVec3 {
    faces.iter().flatten().copied().sum::<DVec3>() / faces.iter().map(Vec::len).sum::<usize>() as f64
}

pub fn split_block(half: DVec3, levels: u32) -> Vec<Fragment> {
    assert!(half.min_element() > 0.0 && levels <= 10);
    let mut block = Vec::new();
    for n in [DVec3::X, DVec3::Y, DVec3::Z, DVec3::NEG_X, DVec3::NEG_Y, DVec3::NEG_Z] {
        let u = n.any_orthonormal_vector();
        let v = n.cross(u);
        block.push(vec![(n - u - v) * half, (n + u - v) * half, (n + u + v) * half, (n - u + v) * half]);
    }
    split_convex(block, levels)
}

/// Centered, faceted frustum. End caps and all cut planes are closed.
pub fn split_frustum(r0: f64, r1: f64, height: f64, levels: u32) -> Vec<Fragment> {
    assert!(r0 > 0.0 && r1 > 0.0 && height > 0.0);
    let mut base = Vec::new();
    let mut top = Vec::new();
    let mut faces = Vec::new();
    let sides = 20;
    for i in 0..sides {
        let a = (i as f64 + 0.5) * std::f64::consts::TAU / sides as f64;
        let dir = DVec3::new(a.cos(), a.sin(), 0.);
        base.push(dir * r0 - DVec3::Z * height * 0.5);
        top.push(dir * r1 + DVec3::Z * height * 0.5);
    }
    for i in 0..sides {
        let j = (i + 1) % sides;
        faces.push(vec![base[i], base[j], top[j], top[i]]);
    }
    base.reverse();
    faces.push(base);
    faces.push(top);
    split_convex(faces, levels)
}

fn split_convex(block: Vec<Face>, levels: u32) -> Vec<Fragment> {
    assert!(levels <= 10);
    let mut cells = vec![block];
    let mut seed = 0.0_f64;
    for _ in 0..levels {
        let mut children = Vec::new();
        for cell in cells {
            let p = centroid(&cell);
            let mut extent = DVec3::ZERO;
            for &q in cell.iter().flatten() {
                extent = extent.max((q - p).abs());
            }
            seed += 1.0;
            let axis = DVec3::new((seed * 7.2).cos(), (seed * 4.1).sin(), (seed * 1.8).cos());
            let n = (axis * extent * extent).normalize();
            for side in [n, -n] {
                children.push(bisect(&cell, p, side));
            }
        }
        cells = children;
    }
    let mut pieces = Vec::new();
    for mut faces in cells {
        let center = centroid(&faces);
        for p in faces.iter_mut().flatten() {
            *p -= center;
        }
        pieces.push(Fragment {
            faces,
            center,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
        });
    }
    pieces
}

impl Fragment {
    /// Exact support against the floor and a coarse radial proxy against a fixed obstacle.
    pub fn step(&mut self, obstacle: DVec3, radius: f64) {
        self.velocity += GRAVITY * DT;
        self.center += self.velocity * DT;
        self.rotation = (DQuat::from_scaled_axis(self.spin * DT) * self.rotation).normalize();
        let delta = self.center - obstacle;
        if delta.length() < radius {
            let normal = delta.try_normalize().unwrap_or(DVec3::Z);
            self.center = obstacle + normal * radius;
            self.velocity -= normal * 1.35 * self.velocity.dot(normal).min(0.0);
        }
        let mut low = 0.0_f64;
        for &p in self.faces.iter().flatten() {
            low = low.min((self.rotation * p).z);
        }
        if self.center.z + low < 0.0 {
            self.center.z = -low;
            self.velocity.z = 0.36 * (-self.velocity.z).max(0.0);
            self.velocity.x *= 0.84;
            self.velocity.y *= 0.84;
            self.spin *= 0.78;
        }
    }
}
