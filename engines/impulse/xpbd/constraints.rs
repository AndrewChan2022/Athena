use glam::DVec3;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Length,
    Bend,
    Volume,
    Dihedral,
}

pub(super) struct Constraint {
    pub ids: [usize; 4],
    pub kind: Kind,
    pub rest: f64,
    pub compliance: f64,
    pub lambda: f64,
}

impl Constraint {
    pub fn evaluate(&self, points: &[DVec3]) -> (f64, [DVec3; 4]) {
        let [i, j, k, l] = self.ids;
        let (a, b, c, d) = (points[i], points[j], points[k], points[l]);
        let edge = b - a;
        let u = c - a;
        let v = d - a;
        match self.kind {
            Kind::Length => {
                let n = edge.normalize_or_zero();
                (edge.length(), [-n, n, DVec3::ZERO, DVec3::ZERO])
            }
            Kind::Bend => {
                let next = c - b;
                let first = edge.normalize_or_zero();
                let second = next.normalize_or_zero();
                let axis = first.cross(second);
                let dot = first.dot(second);
                if edge.length_squared() < 1e-24 || next.length_squared() < 1e-24 {
                    return (0.0, [DVec3::ZERO; 4]);
                }
                let normal = axis.try_normalize().unwrap_or_else(|| first.any_orthonormal_vector());
                let ga = normal.cross(first) / edge.length();
                let gc = normal.cross(second) / next.length();
                (axis.length().atan2(dot), [ga, -ga - gc, gc, DVec3::ZERO])
            }
            Kind::Volume => {
                let gb = u.cross(v) / 6.0;
                let gc = v.cross(edge) / 6.0;
                let gd = edge.cross(u) / 6.0;
                (edge.dot(gb), [-(gb + gc + gd), gb, gc, gd])
            }
            Kind::Dihedral => {
                let first = edge.cross(u);
                let second = v.cross(edge);
                let len = edge.length();
                if first.length_squared() < 1e-24 || second.length_squared() < 1e-24 || len < 1e-12 {
                    return (self.rest, [DVec3::ZERO; 4]);
                }
                let angle = (edge / len).dot(first.cross(second)).atan2(first.dot(second));
                let gc = -len * first / first.length_squared();
                let gd = -len * second / second.length_squared();
                let gb = -(edge.dot(u) * gc + edge.dot(v) * gd) / edge.length_squared();
                (angle, [-(gb + gc + gd), gb, gc, gd])
            }
        }
    }

    pub fn project(&mut self, points: &mut [DVec3], inverse_mass: &[f64], dt: f64) {
        let (value, grad) = self.evaluate(points);
        let alpha = self.compliance / (dt * dt);
        let mut denom = alpha;
        for (id, g) in self.ids.iter().zip(grad) {
            denom += inverse_mass[*id] * g.length_squared();
        }
        if denom <= 1e-20 {
            return;
        }
        // The shortest signed rotation crosses the branch cut at +/- pi.
        let mut error = self.rest - value;
        if self.kind == Kind::Dihedral && error.abs() > std::f64::consts::PI {
            error -= error.signum() * std::f64::consts::TAU;
        }
        let change = (error - alpha * self.lambda) / denom;
        self.lambda += change;
        for (id, g) in self.ids.iter().zip(grad) {
            points[*id] += g * (change * inverse_mass[*id]);
        }
    }
}

#[test]
fn hinge_gradient_matches_finite_differences() {
    let constraint = Constraint {
        ids: [0, 1, 2, 3],
        kind: Kind::Dihedral,
        rest: 0.0,
        compliance: 0.0,
        lambda: 0.0,
    };
    let mut points = [DVec3::ZERO, DVec3::X, DVec3::new(0.3, 0.7, 0.5), DVec3::new(1.1, -0.8, 0.4)];
    let (_, g) = constraint.evaluate(&points);
    for i in 0..4 {
        for a in 0..3 {
            let old = points[i][a];
            points[i][a] = old + 1e-6;
            let pos = constraint.evaluate(&points).0;
            points[i][a] = old - 1e-6;
            let neg = constraint.evaluate(&points).0;
            points[i][a] = old;
            assert!(((pos - neg) / 2e-6 - g[i][a]).abs() < 1e-7);
        }
    }
}
