//! World-space press marks on the cup and residues on the supporting glass.
use super::*;

fn hash(x: i32, y: i32) -> f32 {
    let mut v = (x as u32).wrapping_mul(0x9e3779b1) ^ (y as u32).wrapping_mul(0x85ebca77);
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    ((v ^ (v >> 16)) >> 8) as f32 / 8388608. - 1.
}

fn noise(p: Vec2) -> f32 {
    let q = p.floor();
    let x = q.x as i32;
    let y = q.y as i32;
    let f = p - q;
    let w = f * f * (Vec2::splat(3.) - 2. * f);
    let a = hash(x, y) * (1. - w.x) + hash(x + 1, y) * w.x;
    let b = hash(x, y + 1) * (1. - w.x) + hash(x + 1, y + 1) * w.x;
    a * (1. - w.y) + b * w.y
}

// Sample a continuous, non-periodic field on the cylindrical wall.
// The projection onto two planes avoids a visible seam at the back.
fn patina(p: Vec3, frequency: f32, aspect: f32) -> f32 {
    let uv = Vec2::new(p.x + 0.63 * p.y, p.z * aspect);
    let st = Vec2::new(p.y - 0.71 * p.x, p.z * aspect);
    noise(uv * frequency) * 0.63 + noise(st * frequency * 1.37) * 0.55
}

fn form(v: &mut Vertex) {
    let p = Vec3::from(v.position);
    if p.truncate().length() < 0.43 {
        return;
    }
    let a = p.y.atan2(p.x);
    let radial = Vec3::new(a.cos(), a.sin(), 0.);
    let tangent = Vec3::Z.cross(radial);
    let n = Vec3::from(v.normal);
    let heel = (-((p.z + 0.39) / 0.065).powi(2)).exp();
    let free = ((p.z + 0.423) / 0.055).clamp(0., 1.);
    let press = patina(p, 5.4, 0.64);
    let twist = patina(p, 10.7, 0.47);
    let oxide = patina(p, 23., 0.88);
    let pits = patina(p, 76., 1.12);
    let satin = patina(p, 126., 1.8);
    let stain = (patina(p, 51., 1.) - 0.36).max(0.);
    let scuff = ((oxide + 0.18 * press).abs() - 0.25).max(0.);
    let groove = (-((a + 1.045 + p.z * 0.27) / 0.075).powi(2)).exp() * heel;
    let buckle = (5. * a + 0.9).sin() + 0.5 * (9. * a + 2.).cos();
    let lift = free * (0.0019 * press + 0.0024 * buckle) + heel * 0.008 * twist;
    let dent = 0.0024 * twist + 0.0012 * oxide + heel * (0.008 * buckle - 0.006 * groove);
    v.position = (p + free * dent * radial + lift * Vec3::Z).to_array();
    let across = 0.027 * twist + 0.019 * oxide + 0.038 * pits + 0.044 * satin;
    let vertical = 0.028 * oxide - 0.044 * pits + 0.017 * satin + 0.106 * stain;
    let slope = tangent * (across + 0.054 * heel * buckle)
        + Vec3::Z * (vertical + 0.19 * heel * twist - 0.11 * groove);
    v.normal = (n - slope * n.dot(radial)).normalize().to_array();
    let reflectance = 0.90 + 0.054 * oxide + 0.052 * pits + 0.037 * satin - 0.17 * stain - 0.08 * scuff;
    let tint = Vec3::new(1.0, 0.985, 0.96) + Vec3::new(-0.018, 0., 0.08) * press;
    let [r, g, b] = (255. * reflectance * tint).to_array();
    v.color = [r as u8, g as u8, b as u8, 255];
}

// Small shrinkage depressions and raised irregularities at the cold rim.
// All samples use the undeformed XY coordinates so they survive replay.
fn relief(p: Vec2) -> f32 {
    let r = p.length();
    let rim = ((r - 0.21) / 0.26).clamp(0., 1.);
    let broad = noise(p * 8.5);
    let grain = noise(p * 26.);
    let scar = (grain - 0.48).max(0.);
    (0.00076 * broad + 0.00016 * grain - 0.0008 * scar) * (0.36 + rim)
}

pub(super) fn wax(profile: &[(f32, f32)]) -> Result<Mesh> {
    let surface = solids::lathe(profile, 192);
    let mut vertices = surface.vertices().to_vec();
    for v in &mut vertices {
        let p = Vec3::from(v.position).truncate();
        if v.position[2] < -0.03 {
            continue;
        }
        v.position[2] += relief(p);
        let d = 0.005;
        let a = Vec2::X * d;
        let b = Vec2::Y * d;
        let slope = Vec3::new(relief(p + a) - relief(p - a), relief(p + b) - relief(p - b), 0.) / (2. * d);
        let n = Vec3::from(v.normal);
        v.normal = (n - slope * n.z).normalize().to_array();
        let crystal = noise(p * 15.) + 0.5 * noise(p * 53.);
        let shade = 0.956 + 0.037 * crystal;
        let tint = Vec3::new(shade, shade, shade - 0.021 * crystal);
        let [r, g, b] = (255. * tint).to_array();
        v.color = [r as u8, g as u8, b as u8, 255];
    }
    Mesh::new(vertices)
}

pub(super) fn sleeve() -> Result<Mesh> {
    let mut profile = vec![
        (0., -0.427),
        (0.426, -0.427),
        (0.464, -0.424),
        (0.481, -0.411),
        (0.492, -0.395),
        (0.494, -0.382),
    ];
    for k in 1..=78 {
        let f = k as f32 / 78.;
        profile.push((0.494 + 0.011 * f, -0.382 + 0.37 * f));
    }
    profile.extend([
        (0.507, -0.006),
        (0.507, 0.),
        (0.505, 0.004),
        (0.502, 0.004),
        (0.499, -0.003),
        (0.487, -0.389),
        (0., -0.389),
    ]);
    let body = solids::lathe(&profile, 576);
    let mut vertices = body.vertices().to_vec();
    for vertex in &mut vertices {
        form(vertex);
    }
    Mesh::new(vertices)
}

pub(super) fn foot() -> Result<Mesh> {
    let ring = solids::lathe(
        &[(0.45, -0.426), (0.477, -0.422), (0.492, -0.406), (0.497, -0.389), (0.492, -0.354)],
        576,
    );
    let mut vertices = ring.vertices().to_vec();
    for v in &mut vertices {
        form(v);
    }
    Mesh::new(vertices)
}

// Sparse residue and hairline scratches on the mirror. Keep positions
// stable in world space so they follow focus and perspective during the dolly.
pub(super) fn residue() -> Result<Mesh> {
    let mut state = 3731_u32;
    let mut unit = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.
    };
    let mut marks = Vec::new();
    for _ in 0..22600 {
        let x = 4.1 * (unit() - 0.5);
        let y = 4.6 * unit() - 3.65;
        let p = Vec3::new(x, y, 0.0018);
        if p.truncate().length_squared() < 0.25 {
            continue;
        }
        let angle = std::f32::consts::TAU * unit();
        let size = 0.001 + 0.0038 * unit().powi(4);
        let mut length = size;
        if unit() < 0.06 {
            length *= 12.;
        }
        let axis = Vec3::new(angle.cos(), angle.sin(), 0.);
        let u = length * axis;
        let v = size * Vec3::Z.cross(axis);
        for corner in [p - u, p - v, p + u, p - u, p + u, p + v] {
            marks.push(Vertex::new(corner, Vec3::Z));
        }
    }
    Mesh::new(marks)
}
