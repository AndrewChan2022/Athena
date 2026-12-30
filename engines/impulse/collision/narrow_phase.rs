use super::{Collision, Contact, SKIN};
use crate::core::geometry::vec3;
use crate::{DVec3, Impact, RigidBody};
use parry3d_f64::query::{DefaultQueryDispatcher, PersistentQueryDispatcher};
impl Collision {
    pub fn generate(&mut self, bodies: &[RigidBody], impacts: &mut Vec<Impact>, bounce_threshold: f64) {
        self.contacts.clear();
        for patch in self.cache.values_mut() {
            patch.touched = false;
        }
        for &(i, j) in &self.pairs {
            let a = &bodies[i];
            let b = &bodies[j];
            let pa = a.pose();
            let pb = b.pose();
            let patch = self.cache.entry((i, j)).or_default();
            patch.touched = true;
            DefaultQueryDispatcher
                .contact_manifolds(
                    &pa.inv_mul(&pb),
                    &*self.shapes[i],
                    &*self.shapes[j],
                    SKIN,
                    &mut patch.manifolds,
                    &mut patch.workspace,
                )
                .expect("unsupported collider pair");
            let mut event = None;
            let mut peak = bounce_threshold;
            for (manifold, m) in patch.manifolds.iter_mut().enumerate() {
                // Keep a resting support through sub-millimeter positional corrections,
                // but require actual contact to start a new patch or report an impact.
                let touching = m.points.iter().any(|p| p.dist <= 1e-8);
                if !touching && m.points.iter().all(|p| p.data == DVec3::ZERO) {
                    continue;
                }
                let pose_a = m.subshape_pos1().map_or(pa, |p| pa * *p);
                let pose_b = m.subshape_pos2().map_or(pb, |p| pb * *p);
                let normal = -vec3(pose_a.rotation * m.local_n1);
                for (point, p) in m.points.iter().enumerate() {
                    if p.dist > SKIN {
                        continue;
                    }
                    let pos_a = vec3(pose_a * p.local_p1);
                    let pos_b = vec3(pose_b * p.local_p2);
                    let ra = pos_a - a.center;
                    let rb = pos_b - b.center;
                    let speed = normal.dot(b.speed_at(rb) - a.speed_at(ra));
                    let mut bounce = 0.0;
                    if touching && speed >= bounce_threshold {
                        bounce = speed * a.material.restitution.min(b.material.restitution);
                    }
                    if touching && speed >= peak {
                        peak = speed;
                        event = Some(Impact {
                            body: i - 1,
                            other: j.checked_sub(1),
                            point: (pos_a + pos_b) * 0.5,
                            normal,
                            speed,
                        });
                    }
                    self.contacts.push(Contact {
                        a: i,
                        b: j,
                        ra,
                        rb,
                        normal,
                        depth: -p.dist,
                        bounce,
                        friction: (a.material.friction * b.material.friction).sqrt(),
                        impulse: p.data,
                        manifold,
                        point,
                    });
                }
            }
            if let Some(event) = event {
                impacts.push(event);
            }
        }
        // An empty patch can retain a GJK search direction based on a distant
        // false positive. Only actual contact history should affect the next tick.
        self.cache
            .retain(|_, patch| patch.touched && patch.manifolds.iter().any(|m| !m.points.is_empty()));
    }

    pub fn store_impulses(&mut self) {
        for contact in &self.contacts {
            let patch = self.cache.get_mut(&(contact.a, contact.b)).unwrap();
            patch.manifolds[contact.manifold].points[contact.point].data = contact.impulse;
        }
    }
}
