//! Solve once at Impulse's fixed rate and interpolate rigid transforms at
//! shutter time. Shards retain the intact head's local material coordinates.
use crate::shots::{CONTACT, EGG_CENTER, HEAD};
use glam::{DMat4, DQuat, DVec3};
use athena_impulse::{HZ, RigidBody, Shape, World, fracture::voronoi::Shard};
use std::f64::consts::TAU;

pub(super) struct Track {
    center: DVec3,
    poses: Vec<(DVec3, DQuat)>,
    support: Vec<DVec3>,
}

impl Track {
    pub(super) fn at(&self, seconds: f64) -> DMat4 {
        let last = self.poses.len() - 1;
        let t = (seconds * HZ as f64).clamp(0., last as f64);
        let i = t.floor() as usize;
        let (a, p) = self.poses[i];
        let (b, q) = self.poses[(i + 1).min(last)];
        let rotation = p.slerp(q, t.fract());
        let mut translation = a.lerp(b, t.fract()) - rotation * self.center;
        // Rough tips extend beyond the reduced collision hull. Evaluate the
        // actual support at shutter time, including between rigid-body keys.
        let up = rotation.inverse() * DVec3::Z;
        for point in &self.support {
            translation.z = translation.z.max(-up.dot(*point));
        }
        DMat4::from_rotation_translation(rotation, translation)
    }
}

fn egg() -> Shape {
    let mut points = vec![DVec3::Z * 0.49, DVec3::NEG_Z * 0.49];
    for i in 0..24 {
        let a = TAU * i as f64 / 24.;
        for j in -7..=7 {
            let b = TAU * j as f64 / 32.;
            points.push(DVec3::new(
                0.383 * a.cos() * b.cos(),
                0.383 * a.sin() * b.cos(),
                0.49 * b.sin(),
            ));
        }
    }
    Shape::Hull(points)
}

fn proxy(shard: &Shard) -> Shape {
    // Sample support directions for the broad faces and chip tips.
    let mut points = Vec::new();
    for i in 0..48 {
        let a = i as f64 * 2.39996322973;
        let z = 2. * i as f64 / 47. - 1.;
        let r = (1. - z * z).sqrt();
        let n = DVec3::new(a.cos() * r, a.sin() * r, z);
        let mut support = 0.;
        let mut point = DVec3::ZERO;
        for face in &shard.facets {
            for p in face.vertices {
                let offset = p - shard.center;
                if offset.dot(n) > support {
                    point = offset;
                    support = offset.dot(n);
                }
            }
        }
        if !points.contains(&point) {
            points.push(point);
        }
    }
    for point in &mut points {
        *point *= 0.98;
    }
    Shape::Hull(points)
}

pub(super) fn solve(shards: &[Shard]) -> Vec<Track> {
    let mut world = World::default();
    world.add(RigidBody::fixed(egg(), EGG_CENTER));
    let mut tracks = Vec::new();
    let total = shards.iter().map(|part| {
        part.volume
    }).sum::<f64>();
    let speed = 2. * 0.47 * 2.63 / (f64::from(CONTACT) - 0.89);
    for (i, shard) in shards.iter().enumerate() {
        let center = HEAD + shard.center;
        let mass = 1.2 * shard.volume / total;
        let mut body = RigidBody::dynamic(proxy(shard), center, mass).with_surface(0.32, 0.57);
        let phase = i as f64 * 71.853;
        let outward = DVec3::new(shard.center.x, shard.center.y, 0.).normalize_or_zero();
        let deflection = DQuat::from_rotation_z(0.24 * phase.sin());
        let chip = (0.008 / mass).cbrt().clamp(0.5, 1.6);
        let radial = 0.34 + 0.34 * chip + 0.14 * phase.cos();
        let vertical = 0.08 + 0.55 * shard.center.z + 0.22 * (phase * 1.73).sin();
        body.velocity = speed * (deflection * outward * radial + DVec3::Z * vertical);
        body.spin = DVec3::new(phase.sin(), phase.cos(), (phase * 0.57).cos()) * chip * 11.;
        world.add(body);
        let mut support = Vec::new();
        for face in &shard.facets {
            support.extend_from_slice(&face.vertices);
        }
        support.sort_unstable_by(|a, b| {
            a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z))
        });
        support.dedup();
        tracks.push(Track {
            support,
            center: shard.center,
            poses: vec![(center, DQuat::IDENTITY)],
        });
    }
    let steps = ((4. - f64::from(CONTACT)) * 0.61 * HZ as f64).ceil() as usize;
    for _ in 0..steps {
        world.step();
        for (track, body) in tracks.iter_mut().zip(&world.bodies()[1..]) {
            track.poses.push((body.center, body.rotation));
        }
    }
    tracks
}
