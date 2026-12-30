//! Two oriented crack skins for cell-centred Cartesian cohesive lattices.
//! Corner sharing is local. A crack can end inside one connected component.
use super::cohesive::{Bond, Error};
use glam::DVec3;
use std::collections::{BTreeSet, HashMap};
use std::io::{self, Write};

#[derive(Default)]
pub struct Surface {
    pub vertices: Vec<DVec3>,
    pub triangles: Vec<[usize; 3]>,
}

struct Grid<'a> {
    dims: [usize; 3],
    pitch: f64,
    positions: &'a [DVec3],
    intact: BTreeSet<[usize; 2]>,
}

impl Grid<'_> {
    fn xyz(&self, i: usize) -> [usize; 3] {
        let [x, y, _] = self.dims;
        [i % x, (i / x) % y, i / (x * y)]
    }

    fn id(&self, q: [usize; 3]) -> Option<usize> {
        if (0..3).any(|a| q[a] >= self.dims[a]) {
            return None;
        }
        Some(q[0] + self.dims[0] * (q[1] + self.dims[1] * q[2]))
    }

    fn adjacent(&self, i: usize, axis: usize, positive: bool) -> Option<usize> {
        let mut q = self.xyz(i);
        if positive {
            q[axis] += 1;
        } else {
            q[axis] = q[axis].checked_sub(1)?;
        }
        let j = self.id(q)?;
        self.intact.contains(&[i.min(j), i.max(j)]).then_some(j)
    }

    fn corner(&self, start: usize, q: [usize; 3]) -> (usize, DVec3) {
        let mut connected = vec![start];
        let mut pos = DVec3::ZERO;
        let mut k = 0;
        while k < connected.len() {
            let i = connected[k];
            let cell = self.xyz(i);
            pos += self.positions[i];
            for a in 0..3 {
                let positive = cell[a] < q[a];
                let sign = if positive {
                    1.0
                } else {
                    -1.0
                };
                if let Some(j) = self.adjacent(i, a, positive) {
                    if !connected.contains(&j) {
                        connected.push(j);
                    }
                    pos += 0.5 * (self.positions[j] - self.positions[i]);
                } else if let Some(j) = self.adjacent(i, a, !positive) {
                    pos += 0.5 * (self.positions[i] - self.positions[j]);
                } else {
                    pos += 0.5 * sign * self.pitch * DVec3::AXES[a];
                }
            }
            k += 1;
        }
        (*connected.iter().min().unwrap(), pos / connected.len() as f64)
    }
}

impl Surface {
    /// X varies fastest. Diagonal bonds contribute mechanical strength but
    /// only a failed shared face produces triangles. Melted links are absent.
    pub fn reconstruct(
        dims: [usize; 3],
        pitch: f64,
        positions: &[DVec3],
        bonds: &[Bond],
    ) -> Result<Self, Error> {
        let count = dims.into_iter().try_fold(1usize, usize::checked_mul);
        if count != Some(positions.len())
            || positions.is_empty()
            || !pitch.is_finite()
            || pitch <= 0.0
            || positions.iter().any(|p| !p.is_finite())
        {
            return Err(Error::InvalidInput);
        }
        let mut grid = Grid {
            dims,
            pitch,
            positions,
            intact: BTreeSet::new(),
        };
        let mut failed = BTreeSet::new();
        for b in bonds {
            let [i, j] = b.ends;
            if i == j || i >= positions.len() || j >= positions.len() || !(0.0..=1.0).contains(&b.damage)
            {
                return Err(Error::InvalidInput);
            }
            let edge = [i.min(j), i.max(j)];
            if b.damage < 1.0 {
                grid.intact.insert(edge);
            } else {
                failed.insert(edge);
            }
        }
        let mut mesh = Self::default();
        let mut cache = HashMap::new();
        for [i, j] in failed {
            let mut face = grid.xyz(i);
            let end = grid.xyz(j);
            let mut changed = (0..3).filter(|&a| face[a] != end[a]);
            let a = changed.next().unwrap();
            if changed.next().is_some() || end[a] != face[a] + 1 {
                continue;
            }
            face[a] += 1;
            for owner in [i, j] {
                let mut quad = [0; 4];
                for (k, (u, v)) in [(0, 0), (1, 0), (1, 1), (0, 1)].into_iter().enumerate() {
                    let mut q = face;
                    q[(a + 1) % 3] += u;
                    q[(a + 2) % 3] += v;
                    let (root, vertex) = grid.corner(owner, q);
                    if !vertex.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    quad[k] = *cache.entry((q, root)).or_insert_with(|| {
                        mesh.vertices.push(vertex);
                        mesh.vertices.len() - 1
                    });
                }
                if owner == j {
                    quad.reverse();
                }
                mesh.triangles.push([quad[0], quad[1], quad[2]]);
                mesh.triangles.push([quad[0], quad[2], quad[3]]);
            }
        }
        Ok(mesh)
    }

    pub fn write_obj(&self, mut out: impl Write) -> io::Result<()> {
        for p in &self.vertices {
            writeln!(out, "v {} {} {}", p.x, p.y, p.z)?;
        }
        for [a, b, c] in &self.triangles {
            writeln!(out, "f {} {} {}", a + 1, b + 1, c + 1)?;
        }
        Ok(())
    }
}
