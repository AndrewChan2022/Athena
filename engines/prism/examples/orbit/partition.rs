//! Display the STEP tessellation and the pre-assembly samples from the recording.
use super::Sector;
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{Material, Mesh, Scene, Vertex, geometry::Surface};

fn point(bytes: &[u8]) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
    }))
}

pub fn cad(bytes: &[u8]) -> Result<Mesh> {
    ensure!(bytes.len().is_multiple_of(72), "bad STEP tessellation");
    let mut vertices = Vec::new();
    for vertex in bytes.as_chunks::<24>().0 {
        vertices.push(Vertex::new(point(vertex), point(&vertex[12..])));
    }
    Mesh::new(vertices)
}

fn face(surface: &mut Surface, grid: &[Vec3], axis: usize, side: usize) {
    let sample = |i: usize, j: usize, h: usize| {
        let mut xyz = [h, i, j];
        xyz.rotate_right(axis);
        grid[(xyz[0] * 9 + xyz[1]) * 9 + xyz[2]]
    };
    let inner = if side == 0 {
        1
    } else {
        7
    };
    // Share shading within a sampled parametric face, never across block seams.
    let vertex = |i: usize, j: usize| {
        let p = sample(i, j, side);
        let du = sample((i + 1).min(8), j, side) - sample(i.saturating_sub(1), j, side);
        let dv = sample(i, (j + 1).min(8), side) - sample(i, j.saturating_sub(1), side);
        let inward = sample(i, j, inner) - p;
        let mut normal = du.cross(dv).normalize_or_zero();
        if inward.dot(normal) > 0. {
            normal = -normal;
        }
        Vertex::new(p, normal)
    };
    for i in 0..8 {
        for j in 0..8 {
            let corners = [
                sample(i, j, side),
                sample(i + 1, j, side),
                sample(i + 1, j + 1, side),
                sample(i, j + 1, side),
            ];
            let [a, b, c, d] = corners;
            let n = (c - a).cross(d - b).normalize_or_zero();
            let inward = sample(i, j, inner) - a;
            let [a, b, c, d] = [vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)];
            if inward.dot(n) > 0. {
                surface.triangle([a, c, b], [i == 7, j == 0, false]);
                surface.triangle([a, d, c], [j == 7, false, i == 0]);
            } else {
                surface.triangle([a, b, c], [i == 7, false, j == 0]);
                surface.triangle([a, c, d], [j == 7, i == 0, false]);
            }
        }
    }
}

pub fn blocks(scene: &mut Scene, bytes: &[u8], center: DVec3, part: usize) -> Result<Vec<Sector>> {
    const STRIDE: usize = 9 * 9 * 9 * 12;
    const PALETTE: [[u8; 3]; 6] = [
        [45, 188, 199],
        [255, 165, 59],
        [133, 170, 242],
        [95, 226, 186],
        [233, 121, 86],
        [179, 212, 245],
    ];
    ensure!(!bytes.is_empty() && bytes.len().is_multiple_of(STRIDE), "invalid block sample file");
    let mut sectors = Vec::new();
    for (index, data) in bytes.as_chunks::<STRIDE>().0.iter().enumerate() {
        let grid: Vec<_> = data.as_chunks::<12>().0.iter().map(|b| {
            point(b) - center.as_vec3()
        }).collect();
        let mut surface = Surface::default();
        for axis in 0..3 {
            face(&mut surface, &grid, axis, 0);
            face(&mut surface, &grid, axis, 8);
        }
        let mesh = scene.add_mesh(surface.finish());
        let color = PALETTE[index % PALETTE.len()];
        let node = scene.add("Partition", Some(mesh), None, DMat4::IDENTITY, Material::paint(color));
        sectors.push(Sector {
            node,
            origin: DVec3::ZERO,
            outward: grid[364].as_dvec3(),
            part: Some(part),
        });
    }
    Ok(sectors)
}
