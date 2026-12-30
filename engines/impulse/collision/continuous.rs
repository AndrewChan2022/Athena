use super::Collision;
use crate::RigidBody;
use crate::core::geometry::{vec3, vector};
use parry3d_f64::query::{ShapeCastOptions, cast_shapes};
impl Collision {
    pub fn first_hit(&self, bodies: &[RigidBody], dt: f64) -> f64 {
        let mut earliest = dt;
        for &(i, j) in &self.pairs {
            let a = &bodies[i];
            let b = &bodies[j];
            if !(a.ccd || b.ccd) || a.velocity == b.velocity {
                continue;
            }
            let options = ShapeCastOptions {
                max_time_of_impact: earliest,
                stop_at_penetration: false,
                ..Default::default()
            };
            let hit = cast_shapes(
                &a.pose(),
                vector(a.velocity),
                &*self.shapes[i],
                &b.pose(),
                vector(b.velocity),
                &*self.shapes[j],
                options,
            )
            .expect("unsupported CCD pair");
            if let Some(hit) = hit {
                let closing = vec3(a.pose().rotation * hit.normal1).dot(a.velocity - b.velocity);
                if closing > 1e-9 {
                    earliest = earliest.min(hit.time_of_impact.max(0.0));
                }
            }
        }
        earliest
    }
}
