//! Projected Gauss-Seidel with accumulated impulses and a Coulomb friction disk.
use crate::collision::Contact;
use crate::{DVec3, Joint, RigidBody};

pub(crate) fn pair(bodies: &mut [RigidBody], i: usize, j: usize) -> (&mut RigidBody, &mut RigidBody) {
    if i > j {
        let (left, right) = bodies.split_at_mut(i);
        (&mut right[0], &mut left[j])
    } else {
        let (left, right) = bodies.split_at_mut(j);
        (&mut left[i], &mut right[0])
    }
}

pub(crate) fn inverse_effective_mass(body: &RigidBody, arm: DVec3, axis: DVec3) -> f64 {
    let torque = arm.cross(axis);
    body.inv_mass + torque.dot(body.inv_inertia * torque)
}

impl Contact {
    fn apply(&self, a: &mut RigidBody, b: &mut RigidBody, impulse: DVec3) {
        a.impulse(self.ra, impulse);
        b.impulse(self.rb, -impulse);
    }

    fn mass(&self, a: &RigidBody, b: &RigidBody, axis: DVec3) -> f64 {
        let k = inverse_effective_mass(a, self.ra, axis) + inverse_effective_mass(b, self.rb, axis);
        k.recip()
    }

    fn solve_velocity(&mut self, a: &mut RigidBody, b: &mut RigidBody) {
        let n = self.normal;
        let relative = a.speed_at(self.ra) - b.speed_at(self.rb);
        let old = n.dot(self.impulse);
        let normal = (old + (self.bounce - n.dot(relative)) * self.mass(a, b, n)).max(0.0);
        self.apply(a, b, n * (normal - old));

        let relative = a.speed_at(self.ra) - b.speed_at(self.rb);
        let slip = relative - n * n.dot(relative);
        let previous = self.impulse - n * old;
        let mut tangent = previous;
        if slip.length_squared() > 1e-24 {
            tangent -= slip * self.mass(a, b, slip.normalize());
        }
        tangent = tangent.clamp_length_max(self.friction * normal);
        self.apply(a, b, tangent - previous);
        self.impulse = n * normal + tangent;
    }
}

fn inactive(a: &RigidBody, b: &RigidBody) -> bool {
    (a.sleeping || a.inv_mass == 0.0) && (b.sleeping || b.inv_mass == 0.0)
}

#[derive(Default)]
pub(crate) struct Solver {
    offsets: Vec<DVec3>,
}

impl Solver {
    pub fn solve(
        &mut self,
        bodies: &mut [RigidBody],
        contacts: &mut [Contact],
        joints: &[Joint],
        iterations: usize,
        dt: f64,
    ) -> usize {
        let mut warmed = 0;
        for c in contacts.iter_mut() {
            let (a, b) = pair(bodies, c.a, c.b);
            if inactive(a, b) {
                continue;
            }
            if c.impulse.dot(c.normal) > 0.0 {
                c.apply(a, b, c.impulse);
                warmed += 1;
            } else {
                c.impulse = DVec3::ZERO;
            }
        }

        // Keep penetration correction separate from physical velocity and restitution.
        self.offsets.resize(bodies.len(), DVec3::ZERO);
        self.offsets.fill(DVec3::ZERO);
        for _ in 0..iterations {
            for joint in joints {
                let (a, b) = pair(bodies, joint.a, joint.b);
                if !inactive(a, b) {
                    joint.solve(a, b, dt);
                }
            }
            for c in contacts.iter_mut() {
                let (a, b) = pair(bodies, c.a, c.b);
                if inactive(a, b) {
                    continue;
                }
                c.solve_velocity(a, b);
                let moved = self.offsets[c.a] - self.offsets[c.b];
                let error = c.depth - moved.dot(c.normal);
                if error > 0.0 {
                    let correction = c.normal * (error / (a.inv_mass + b.inv_mass));
                    self.offsets[c.a] += correction * a.inv_mass;
                    self.offsets[c.b] -= correction * b.inv_mass;
                }
            }
        }
        for (body, offset) in bodies.iter_mut().zip(&self.offsets) {
            body.center += *offset;
        }
        warmed
    }
}
