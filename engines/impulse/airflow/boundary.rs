use glam::Vec3;

/// Stationary obstacles. Positive signed distance is free air.
#[derive(Clone, Copy, Debug)]
pub enum Obstacle {
    Plane {
        point: Vec3,
        normal: Vec3,
    },
    Cylinder {
        base: Vec3,
        radius: f32,
        height: f32,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
}

impl Obstacle {
    /// Analytic collision proxy for subcell tracer contacts.
    pub fn packed(self) -> [[f32; 4]; 2] {
        match self {
            Self::Plane {
                point,
                normal,
            } => [point.extend(1.).to_array(), normal.extend(0.).to_array()],
            Self::Sphere {
                center,
                radius,
            } => [center.extend(2.).to_array(), [radius, 0., 0., 0.]],
            Self::Cylinder {
                base,
                radius,
                height,
            } => [base.extend(3.).to_array(), [radius, height, 0., 0.]],
        }
    }

    pub fn distance(self, p: Vec3) -> f32 {
        match self {
            Self::Plane {
                point,
                normal,
            } => (p - point).dot(normal),
            Self::Sphere {
                center,
                radius,
            } => (p - center).length() - radius,
            Self::Cylinder {
                base,
                radius,
                height,
            } => {
                let q = p - base;
                let r = q.truncate().length() - radius;
                let z = (-q.z).max(q.z - height);
                r.max(z).min(0.) + r.max(0.).hypot(z.max(0.))
            }
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct Boundary {
    pub solids: Vec<Obstacle>,
    pub thickness: f32,
    pub drag: f32,
}

impl Boundary {
    pub fn validate(&self) {
        assert!(self.thickness.is_finite() && self.thickness >= 0.);
        assert!(self.drag.is_finite() && self.drag >= 0.);
        for solid in &self.solids {
            match *solid {
                Obstacle::Plane {
                    point,
                    normal,
                } => {
                    assert!(point.is_finite() && normal.is_normalized());
                }
                Obstacle::Cylinder {
                    base,
                    radius,
                    height,
                } => {
                    assert!(base.is_finite() && radius > 0. && radius.is_finite());
                    assert!(height > 0. && height.is_finite());
                }
                Obstacle::Sphere {
                    center,
                    radius,
                } => {
                    assert!(center.is_finite() && radius > 0. && radius.is_finite());
                }
            }
        }
    }

    pub fn distance(&self, point: Vec3) -> f32 {
        let mut nearest = f32::INFINITY;
        for solid in &self.solids {
            nearest = nearest.min(solid.distance(point));
        }
        nearest
    }

    pub fn rasterize(
        &self,
        size: [usize; 3],
        origin: [f32; 3],
        spacing: [f32; 3],
        dt: f32,
    ) -> Vec<[f32; 4]> {
        self.validate();
        for count in size {
            assert!(count > 0);
        }
        let origin = Vec3::from(origin);
        let spacing = Vec3::from(spacing);
        assert!(origin.is_finite() && spacing.is_finite() && spacing.min_element() > 0.);
        assert!(dt.is_finite() && dt > 0.);
        let mut cells = Vec::with_capacity(size.iter().product());
        for z in 0..size[2] {
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let index = Vec3::new(x as f32, y as f32, z as f32);
                    let point = origin + (index + Vec3::splat(0.5)) * spacing;
                    cells.push(self.cell(point, spacing, dt));
                }
            }
        }
        cells
    }

    /// Each face belongs to the cell on its negative side. Sample the union
    /// once so adjacent pressure rows always see the same aperture.
    pub fn cell(&self, center: Vec3, spacing: Vec3, dt: f32) -> [f32; 4] {
        let d = self.distance(center);
        let reach = 0.5 * spacing.length();
        if d < -reach {
            return [0.; 4];
        }
        let mut result = [1.; 4];
        if d.abs() <= reach {
            for axis in 0..3 {
                let mut open = 0;
                for u in 0..4 {
                    for v in 0..4 {
                        let mut p = Vec3::ZERO;
                        p[axis] = 0.5;
                        p[(axis + 1) % 3] = (u as f32 - 1.5) * 0.25;
                        p[(axis + 2) % 3] = (v as f32 - 1.5) * 0.25;
                        if self.distance(center + p * spacing) > 0. {
                            open += 1;
                        }
                    }
                }
                result[axis] = open as f32 / 16.;
            }
        }
        if self.thickness > 0. && d < self.thickness {
            let weight = 1. - d.max(0.) / self.thickness;
            result[3] = (-dt * self.drag * weight * weight).exp();
        }
        result
    }
}
