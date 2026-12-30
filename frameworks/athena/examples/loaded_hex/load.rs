//! Gmsh input and explicit plane selections for an illustrative compression case.
use anyhow::{Result, anyhow, ensure};
use glam::DVec3;
use athena_impulse::fem::{Boundary, Elastic, Element, Model};
use athena_prism::geometry::hex::{FACES, Volume};
use std::collections::BTreeSet;

pub struct Case {
    pub volume: Volume,
    pub model: Model,
    pub loads: Vec<DVec3>,
    pub fixed: Vec<Boundary>,
    pub groups: BTreeSet<u32>,
    pub area: f64,
    pub faces: usize,
}

impl Case {
    pub fn read(path: &str, scale: f64, material: Elastic, force: f64) -> Result<Self> {
        ensure!(
            scale.is_finite() && scale > 0.0 && force.is_finite() && force > 0.0,
            "invalid scale or compression force"
        );
        let mut volume = Volume::read(&std::fs::read(path)?)?;
        for p in &mut volume.points {
            *p *= scale;
        }
        Self::prepare(volume, material, force)
    }

    fn prepare(volume: Volume, material: Elastic, force: f64) -> Result<Self> {
        let cells =
            volume.cells.iter().map(|cell| Element::Hex8(cell.nodes.map(|n| n as usize))).collect();
        let model = Model::new(volume.points.clone(), cells, material)
            .map_err(|e| anyhow!("model validation failed {e:?}"))?;
        let points = model.nodes();
        let bottom = points.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let top = points.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max);
        let eps = (top - bottom) * 1e-8;
        let mut fixed = Vec::new();
        for (i, p) in points.iter().enumerate() {
            if p.z <= bottom + eps {
                fixed.extend(Boundary::fixed(i));
            }
        }
        let mut weights = vec![0.0; points.len()];
        let mut groups = BTreeSet::new();
        let mut faces = 0;
        for cell in &volume.cells {
            for face in FACES {
                let ids = face.map(|k| cell.nodes[k] as usize);
                if ids.iter().any(|&i| points[i].z < top - eps) {
                    continue;
                }
                let [a, b, c, d] = ids.map(|i| points[i]);
                // Integrate N_i dA on the undeformed bilinear quad using 2x2 Gauss points.
                let t = 0.5 / 3.0_f64.sqrt();
                for u in [0.5 - t, 0.5 + t] {
                    for v in [0.5 - t, 0.5 + t] {
                        let du = (b - a).lerp(c - d, v);
                        let dv = (d - a).lerp(c - b, u);
                        let normal = du.cross(dv);
                        ensure!(normal.z > 0.0, "inconsistent top face at element {}", cell.id);
                        let shape = [(1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v];
                        for k in 0..4 {
                            weights[ids[k]] += shape[k] * normal.length() * 0.25;
                        }
                    }
                }
                groups.insert(cell.group);
                faces += 1;
            }
        }
        let area: f64 = weights.iter().sum();
        ensure!(
            area.is_finite() && area > 0.0 && !fixed.is_empty(),
            "missing horizontal boundary planes"
        );
        let loads = weights.iter().map(|w| -DVec3::Z * (force * w / area)).collect();
        Ok(Self {
            volume,
            model,
            loads,
            fixed,
            groups,
            area,
            faces,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athena_impulse::fem::Newton;

    #[test]
    fn top_traction_matches_homogeneous_compression_across_refinements() {
        let material = Elastic {
            young: 1.0e6,
            poisson: 0.0,
            density: 1000.0,
        };
        let stretch = 0.85;
        let pressure = 0.5 * material.young * (1.0 / stretch - stretch);
        for n in [1, 2, 4] {
            let volume = athena_prism::geometry::hex::beam(n, n, n, 0.0);
            let size = volume.points[volume.points.len() - 1] - volume.points[0];
            let force = pressure * size.x * size.y;
            let case = Case::prepare(volume, material, force).unwrap();
            assert_eq!(case.faces, (n * n) as usize);
            assert!((case.area - size.x * size.y).abs() < 1e-10);
            assert!((case.loads.iter().sum::<DVec3>().z + force).abs() < 1e-8);
            let rest = vec![DVec3::ZERO; case.loads.len()];
            let solution =
                case.model.solve_nonlinear(&case.loads, &case.fixed, &rest, Newton::default()).unwrap();
            let z0 = case.volume.points[0].z;
            for (p, u) in case.volume.points.iter().zip(solution.displacement) {
                assert!(u.distance(DVec3::Z * ((p.z - z0) * (stretch - 1.0))) < 1e-7);
            }
        }
    }
}
