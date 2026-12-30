//! Use a common tetrahedral subdivision in space and bounded cubics in time.
//! Surface nets supply tracked material and normal estimates at the keys.
//! No transient triangle index participates in interpolation.
use crate::geometry::reconstruction::buffer;
use impulse_fields::compute::{Kernel, upload};
use wgpu::{Buffer, CommandEncoder, Device, util::DeviceExt};

pub struct Sweep {
    pub keys: [Buffer; 2],
    capture: Kernel,
    evaluate: Kernel,
    polygonize: Kernel,
    cases: Buffer,
    instant: Buffer,
    pub triangles: Buffer,
    pub count: Buffer,
}

pub struct Key<'a> {
    pub layout: &'a Buffer,
    pub field: &'a Buffer,
    pub tracks: &'a Buffer,
    pub flow: &'a Buffer,
    pub elapsed_ticks: u32,
    pub tick: u32,
}

fn parameter(d: &Device, value: f32) -> Buffer {
    d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Surface time"),
        contents: bytemuck::bytes_of(&value),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

impl Sweep {
    pub fn new(d: &Device, n: u32, capacity: u64) -> Self {
        let shader = concat!(include_str!("../geometry/reconstruction/reconstruct.wgsl"), "\n", include_str!("interpolate.wgsl"));
        let bytes = u64::from(n) * 16;
        Self {
            keys: [buffer(d, bytes), buffer(d, bytes)],
            capture: Kernel::new(d, shader, "capture_key"),
            evaluate: Kernel::new(d, shader, "evaluate_time"),
            polygonize: Kernel::new(d, shader, "polygonize"),
            cases: upload(d, &cases()),
            instant: buffer(d, bytes),
            triangles: buffer(d, capacity * 96),
            count: buffer(d, 4),
        }
    }

    pub fn capture(&self, d: &Device, e: &mut CommandEncoder, key: Key<'_>) {
        let age = parameter(d, key.elapsed_ticks as f32);
        self.capture.dispatch(
            d,
            e,
            (self.instant.size() / 16) as u32,
            &[
                (0, key.layout),
                (1, key.field),
                (3, key.tracks),
                (7, key.flow),
                (8, &self.keys[key.tick as usize % 2]),
                (9, &age),
            ],
        );
    }

    pub fn emit(&self, d: &Device, e: &mut CommandEncoder, layout: &Buffer, phase: f32) {
        let time = parameter(d, phase.fract());
        let index = phase.floor() as usize % 2;
        let n = (self.instant.size() / 16) as u32;
        self.evaluate.dispatch(
            d,
            e,
            n,
            &[(9, &time), (10, &self.keys[index]), (11, &self.keys[1 - index]), (8, &self.instant)],
        );
        e.clear_buffer(&self.count, 0, None);
        self.polygonize.dispatch(
            d,
            e,
            n,
            &[
                (0, layout),
                (4, &self.triangles),
                (5, &self.count),
                (10, &self.instant),
                (12, &self.cases),
            ],
        );
    }
}

// Six tetrahedra share the 000–111 body diagonal. Each face uses the same
// low-to-high diagonal on either side. Pack each intersected edge as two
// three-bit corner indices in canonical order for bit-identical crossings.
fn cases() -> Vec<u32> {
    let mut table = vec![0; 256 * 13];
    for (mask, row) in table.as_chunks_mut::<13>().0.iter_mut().enumerate() {
        for (x, y) in [(1, 2), (2, 4), (4, 1), (2, 1), (4, 2), (1, 4)] {
            let corners = [0u32, x, x | y, 7];
            let (inside, outside): (Vec<_>, Vec<_>) =
                corners.into_iter().partition(|i| {
                    mask & (1 << i) != 0
                });
            if inside.is_empty() || outside.is_empty() {
                continue;
            }
            let mut edges = Vec::new();
            for &a in &inside {
                for &b in &outside {
                    edges.push(a.min(b) | (a.max(b) << 3));
                }
            }
            let outward = point(outside[0]) - point(inside[0]);
            let mut add = |a: u32, mut b: u32, mut c: u32| {
                let midpoint = |edge: u32| {
                    point(edge & 7) + point(edge >> 3)
                };
                let u = midpoint(b) - midpoint(a);
                let v = midpoint(c) - midpoint(a);
                if u.cross(v).dot(outward) < 0. {
                    std::mem::swap(&mut b, &mut c);
                }
                row[0] += 1;
                row[row[0] as usize] = a | (b << 6) | (c << 12);
            };
            add(edges[0], edges[1], edges[2]);
            if edges.len() == 4 {
                add(edges[1], edges[2], edges[3]);
            }
        }
    }
    table
}

fn point(i: u32) -> glam::Vec3 {
    glam::Vec3::new((i & 1) as f32, ((i >> 1) & 1) as f32, (i >> 2) as f32)
}

#[test]
fn every_sign_case_has_consistent_interior_edges_and_winding() {
    use std::collections::HashSet;
    let table = cases();
    for (mask, row) in table.as_chunks::<13>().0.iter().enumerate() {
        let n = row[0] as usize;
        assert_eq!(n == 0, mask == 0 || mask == 255);
        assert_eq!(n as u32, table[13 * (255 - mask)]);
        let mut edges = HashSet::new();
        for code in row.iter().skip(1).take(n) {
            let ids = [code & 63, (code >> 6) & 63, (code >> 12) & 63];
            let mut points = [glam::Vec3::ZERO; 3];
            let mut outward = glam::Vec3::ZERO;
            for (k, &id) in ids.iter().enumerate() {
                let a = id & 7;
                let b = id >> 3;
                assert!(a < b);
                assert_eq!(a & b, a);
                assert_ne!((mask >> a) & 1, (mask >> b) & 1);
                points[k] = 0.5 * (point(a) + point(b));
                if (mask >> a) & 1 == 1 {
                    outward += point(b) - point(a);
                } else {
                    outward += point(a) - point(b);
                }
                assert!(edges.insert((id, ids[(k + 1) % 3])));
            }
            let [a, b, c] = points;
            assert!((b - a).cross(c - a).dot(outward) > 0.);
        }
        for &(a, b) in &edges {
            if edges.contains(&(b, a)) {
                continue;
            }
            // Every unpaired edge must lie entirely on a cube face.
            let shared_high = (a & (a >> 3)) & (b & (b >> 3));
            let shared_low = !(a | (a >> 3) | b | (b >> 3)) & 7;
            assert_ne!(shared_high | shared_low, 0, "open interior edge in {mask}");
        }
    }
}
