use crate::{DQuat, DVec3, Motion, RigidBody, Shape};
use glam::DMat3;
impl RigidBody {
    pub(crate) fn advance(&mut self, dt: f64) {
        if self.sleeping || self.motion() == Motion::Static {
            return;
        }
        self.center += self.velocity * dt;
        if self.spin == DVec3::ZERO {
            return;
        }
        if self.motion() == Motion::Kinematic || matches!(self.shape(), Shape::Ball(_)) {
            self.rotation = (DQuat::from_scaled_axis(self.spin * dt) * self.rotation).normalize();
            return;
        }
        // Torque-free asymmetric bodies conserve world angular momentum, not spin.
        let momentum = self.inv_inertia.inverse() * self.spin;
        let half = DQuat::from_scaled_axis(self.spin * (dt * 0.5)) * self.rotation;
        let r = DMat3::from_quat(half);
        let midpoint_spin = r * self.local_inv_inertia * r.transpose() * momentum;
        self.rotation = (DQuat::from_scaled_axis(midpoint_spin * dt) * self.rotation).normalize();
        self.update_inertia();
        self.spin = self.inv_inertia * momentum;
    }
}
