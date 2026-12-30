//! Bilateral constraints. Local anchors are measured relative to each center of mass.
use super::contact::inverse_effective_mass;
use crate::{DVec3, RigidBody};

#[derive(Clone, Copy, Debug)]
pub struct Joint {
    pub(crate) a: usize,
    pub(crate) b: usize,
    local_a: DVec3,
    local_b: DVec3,
    length: f64,
    hinge_axes: Option<(DVec3, DVec3)>,
}

impl Joint {
    pub fn distance(a: usize, b: usize, local_a: DVec3, local_b: DVec3, length: f64) -> Self {
        assert!(a != b && length >= 0.0 && length.is_finite());
        assert!(local_a.is_finite() && local_b.is_finite());
        Self {
            a: a + 1,
            b: b + 1,
            local_a,
            local_b,
            length,
            hinge_axes: None,
        }
    }

    pub fn ball(a: usize, b: usize, local_a: DVec3, local_b: DVec3) -> Self {
        Self::distance(a, b, local_a, local_b, 0.0)
    }

    /// A revolute joint with a shared pivot and one free angular axis.
    pub fn hinge(
        a: usize,
        b: usize,
        local_a: DVec3,
        local_b: DVec3,
        axis_a: DVec3,
        axis_b: DVec3,
    ) -> Self {
        let mut joint = Self::ball(a, b, local_a, local_b);
        joint.hinge_axes = Some((
            axis_a.try_normalize().expect("invalid first hinge axis"),
            axis_b.try_normalize().expect("invalid second hinge axis"),
        ));
        joint
    }

    pub(crate) fn solve(&self, a: &mut RigidBody, b: &mut RigidBody, dt: f64) {
        let ra = a.rotation * self.local_a;
        let rb = b.rotation * self.local_b;
        let delta = (a.center + ra) - (b.center + rb);
        let mut solve_axis = |axis: DVec3, error: f64| {
            let k = inverse_effective_mass(a, ra, axis) + inverse_effective_mass(b, rb, axis);
            let v = a.speed_at(ra) - b.speed_at(rb);
            let impulse = -axis * ((v.dot(axis) + 0.2 * error / dt) / k);
            a.impulse(ra, impulse);
            b.impulse(rb, -impulse);
        };
        if self.length > 0.0 {
            let axis = delta.try_normalize().unwrap_or(DVec3::X);
            solve_axis(axis, delta.length() - self.length);
        } else {
            for axis in [DVec3::X, DVec3::Y, DVec3::Z] {
                solve_axis(axis, delta.dot(axis));
            }
        }
        if let Some((local_a, local_b)) = self.hinge_axes {
            let axis = a.rotation * local_a;
            let other = b.rotation * local_b;
            let error = other.cross(axis);
            let (u, v) = axis.any_orthonormal_pair();
            for tangent in [u, v] {
                let k = tangent.dot((a.inv_inertia + b.inv_inertia) * tangent);
                let rate = a.spin - b.spin + error * (0.2 / dt);
                let impulse = -tangent * (rate.dot(tangent) / k);
                a.spin += a.inv_inertia * impulse;
                b.spin -= b.inv_inertia * impulse;
            }
        }
    }
}
