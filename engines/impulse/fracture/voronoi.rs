//! Fracture a solid of revolution with one 3-D Voronoi diagram.
//! Adjacent profile bands reuse their clipping planes. Each rough cut
//! is triangulated once, then reversed for the neighboring fragment.
use super::{Face, bisect};
use glam::DVec3;
use std::f64::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    Band(usize),
    End,
    Cut(usize),
}

pub struct Facet {
    pub vertices: [DVec3; 3],
    pub surface: Surface,
}

#[derive(Default)]
pub struct Shard {
    pub facets: Vec<Facet>,
    pub volume: f64,
    pub center: DVec3,
}

fn band(first: &[DVec3], last: &[DVec3]) -> Vec<Face> {
    let mut faces = vec![first.iter().rev().copied().collect(), last.to_vec()];
    for i in 0..first.len() {
        let j = (i + 1) % first.len();
        faces.push(vec![first[i], first[j], last[j], last[i]]);
    }
    faces
}

fn insert(shard: &mut Shard, points: [DVec3; 3], surface: Surface) {
    let [a, b, c] = points;
    let volume = a.dot(b.cross(c)) / 6.;
    shard.volume += volume;
    shard.center += (a + b + c) * (volume / 4.);
    shard.facets.push(Facet {
        vertices: points,
        surface,
    });
}

// Displace only interior samples. Limiting the excursion by the shortest
// altitude keeps sliver triangles close to their original plane.
fn relief(tri: [DVec3; 3], normal: DVec3, scale: f64, phase: f64) -> DVec3 {
    let [a, b, c] = tri;
    let width = a.distance(b).max(b.distance(c)).max(c.distance(a));
    let height = (b - a).cross(c - a).length() / width.max(f64::EPSILON);
    let grain = (phase * 73.331 + 1.19).sin();
    (a + b + c) / 3. + normal * (scale.min(0.15 * height) * grain)
}

fn crack(shards: &mut [Shard], owners: [usize; 2], face: &[DVec3], normal: DVec3, scale: f64) {
    let [i, j] = owners;
    let center = face.iter().copied().sum::<DVec3>() / face.len() as f64;
    let mut a = *face.last().unwrap();
    for (edge, &b) in face.iter().enumerate() {
        let seed = (i * 127 + j * 31 + edge) as f64;
        let middle = relief([a, b, center], normal, scale, seed);
        for (k, [u, v]) in [[a, b], [b, center], [center, a]].into_iter().enumerate() {
            let tip = relief([u, v, middle], normal, 0.5 * scale, seed * 5. + k as f64);
            for [p, q] in [[u, v], [v, middle], [middle, u]] {
                insert(&mut shards[i], [p, q, tip], Surface::Cut(j));
                insert(&mut shards[j], [q, p, tip], Surface::Cut(i));
            }
        }
        a = b;
    }
}

/// Profile entries are (height, radius), ordered from bottom to top.
/// Sites must be distinct and inside the faceted solid. Output points and
/// volume centroids are in the input frame. Relief is a length.
pub fn split_profile(
    profile: &[(f64, f64)],
    sides: usize,
    sites: &[DVec3],
    roughness: f64,
) -> Vec<Shard> {
    assert!(profile.len() >= 2 && sides >= 3 && !sites.is_empty());
    assert!(roughness.is_finite() && roughness >= 0.);
    let mut rings = Vec::new();
    let mut scale = 0f64;
    for &(height, radius) in profile {
        assert!(height.is_finite() && radius.is_finite() && radius > 0.);
        scale = scale.max(radius).max(height.abs());
        let mut ring = Vec::new();
        for i in 0..sides {
            let angle = TAU * i as f64 / sides as f64;
            ring.push(DVec3::new(radius * angle.cos(), radius * angle.sin(), height));
        }
        rings.push(ring);
    }
    let eps = scale * 1e-9;
    let mut shards = Vec::new();
    for &site in sites {
        assert!(site.is_finite());
        shards.push(Shard::default());
    }
    for (layer, pair) in rings.windows(2).enumerate() {
        let low = profile[layer].0;
        let high = profile[layer + 1].0;
        assert!(high - low > eps);
        let base = band(&pair[0], &pair[1]);
        for (i, &site) in sites.iter().enumerate() {
            let mut cell = base.clone();
            let mut planes = Vec::new();
            for (j, &other) in sites.iter().enumerate() {
                if i == j {
                    continue;
                }
                let delta = other - site;
                assert!(delta.length() > eps);
                let axis = delta.normalize();
                let origin = (site + other) * 0.5;
                planes.push((j, origin, axis));
                if cell.iter().flatten().all(|p| {
                    (*p - origin).dot(axis) >= -eps
                }) {
                    cell.clear();
                    break;
                }
                if cell.iter().flatten().all(|p| {
                    (*p - origin).dot(axis) <= 0.
                }) {
                    continue;
                }
                cell = bisect(&cell, origin, axis);
                if cell.is_empty() {
                    break;
                }
            }
            for mut face in cell {
                face.dedup_by(|p, q| {
                    p.distance_squared(*q) <= eps * eps
                });
                if face.len() >= 2 && face[0].distance(*face.last().unwrap()) <= eps {
                    face.pop();
                }
                if face.len() < 3 {
                    continue;
                }
                let on_plane = |z: f64| {
                    face.iter().all(|p| {
                        (p.z - z).abs() <= eps
                    })
                };
                let bottom = on_plane(low);
                let top = on_plane(high);
                let cut = planes.iter().find(|(_, origin, axis)| {
                    face.iter().all(|p| {
                        (*p - *origin).dot(*axis).abs() < eps
                    })
                });
                if let Some(&(j, _, normal)) = cut {
                    if i < j {
                        crack(&mut shards, [i, j], &face, normal, roughness);
                    }
                    continue;
                }
                if bottom && layer > 0 || top && layer + 2 < rings.len() {
                    continue;
                }
                let surface = if top || bottom {
                    Surface::End
                } else {
                    Surface::Band(layer)
                };
                for k in 2..face.len() {
                    insert(&mut shards[i], [face[0], face[k - 1], face[k]], surface);
                }
            }
        }
    }
    for shard in &mut shards {
        assert!(shard.volume > 0.);
        shard.center /= shard.volume;
    }
    shards
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn a_cut_at_a_profile_ring_is_emitted_once() {
        let parts = split_profile(
            &[(-1., 1.), (0., 1.), (1., 1.)],
            4,
            &[DVec3::Z * 0.5, DVec3::NEG_Z * 0.5],
            0.,
        );
        for part in parts {
            assert!((part.volume - 2.).abs() < 1e-10);
            assert!((part.center.z.abs() - 0.5).abs() < 1e-10);
        }
    }

    #[test]
    fn rough_interfaces_match_and_preserve_volume() {
        let sites =
            [DVec3::new(0.53, 0.1, 0.), DVec3::new(-0.26, -0.2, 0.3), DVec3::new(-0.21, 0.21, -0.47)];
        let profile = [(-1., 1.), (-0.3, 0.76), (0.43, 0.93), (1., 1.)];
        let shards = split_profile(&profile, 32, &sites, 0.035);
        let mut expected = 0.;
        for band in profile.windows(2) {
            let (a, r) = band[0];
            let (b, s) = band[1];
            expected += 32. * (TAU / 32.).sin() / 6. * (b - a) * (r * r + r * s + s * s);
        }
        let mut volume = 0.;
        let mut cuts = BTreeMap::new();
        for (i, shard) in shards.iter().enumerate() {
            volume += shard.volume;
            let mut edges = BTreeMap::new();
            for tri in &shard.facets {
                let [a, b, c] = tri.vertices.map(|p| {
                    (p * 1e8).round().as_i64vec3().to_array()
                });
                for (u, v) in [(a, b), (b, c), (c, a)] {
                    assert_ne!(u, v);
                    *edges.entry((u, v)).or_insert(0) += 1;
                }
                if let Surface::Cut(j) = tri.surface {
                    if i < j {
                        cuts.insert((i, j, a, b, c), true);
                    } else {
                        assert!(cuts.remove(&(j, i, b, a, c)).is_some());
                    }
                }
            }
            for (&(u, v), &n) in &edges {
                assert_eq!(n, 1);
                assert_eq!(edges.get(&(v, u)), Some(&1));
            }
        }
        assert!(cuts.is_empty());
        assert!((volume - expected).abs() < 1e-10);
    }
}
