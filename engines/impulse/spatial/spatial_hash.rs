use crate::DVec3;
use glam::I64Vec3;
use std::collections::HashMap;
pub struct SpatialHash {
    cell_size: f64,
    cells: HashMap<I64Vec3, Vec<usize>>,
    points: Vec<DVec3>,
}

impl SpatialHash {
    pub fn new(cell_size: f64) -> Self {
        assert!(cell_size.is_finite() && cell_size > 0.0);
        Self {
            cell_size,
            cells: HashMap::new(),
            points: Vec::new(),
        }
    }

    fn cell(&self, point: DVec3) -> I64Vec3 {
        (point / self.cell_size).floor().as_i64vec3()
    }

    pub fn rebuild(&mut self, points: &[DVec3]) {
        self.cells.clear();
        self.points.clear();
        self.points.extend_from_slice(points);
        for (id, &point) in points.iter().enumerate() {
            assert!(point.is_finite());
            let cell = self.cell(point);
            self.cells.entry(cell).or_default().push(id);
        }
    }

    /// Returns indices in deterministic cell order, including coincident points.
    pub fn within(&self, center: DVec3, radius: f64, out: &mut Vec<usize>) {
        assert!(center.is_finite() && radius.is_finite() && radius >= 0.0);
        out.clear();
        let lo = self.cell(center - radius);
        let hi = self.cell(center + radius);
        let r2 = radius * radius;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    if let Some(bin) = self.cells.get(&I64Vec3::new(x, y, z)) {
                        for &id in bin {
                            if self.points[id].distance_squared(center) <= r2 {
                                out.push(id);
                            }
                        }
                    }
                }
            }
        }
    }
}
