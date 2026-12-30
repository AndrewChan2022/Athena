//! Two-way contact at MPM grid nodes and XPBD triangles, in world coordinates.
//! The World tick owns rollback, including impulses already transferred to solids.
use super::surface::closest;
use crate::spatial::{AabbTree, Bounds};
use crate::{DVec3, Motion, RigidBody, Shape, World, mpm, xpbd};

pub struct Granular<'a> {
    pub solver: &'a mut mpm::Solver,
    pub points: &'a mut [mpm::Point],
    pub floor: Option<mpm::Floor>,
}

pub struct Fabric<'a> {
    pub cloth: &'a mut xpbd::Cloth,
    pub integration: xpbd::Step,
}

#[derive(Clone, Copy)]
pub struct Contact {
    pub friction: f64,
    pub restitution: f64,
    /// Distance from the midsurface for XPBD contact, in meters.
    pub thickness: f64,
}

impl Default for Contact {
    fn default() -> Self {
        Self {
            friction: 0.3,
            restitution: 0.0,
            thickness: 0.001,
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub candidates: usize,
    pub rigid_grid: usize,
    pub rigid_fabric: usize,
    pub material_fabric: usize,
    pub granular_impulse: DVec3,
    pub rigid_impulse: DVec3,
    pub fabric_impulse: DVec3,
    pub support_impulse: DVec3,
    pub max_overlap: f64,
    pub substeps: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Error {
    InvalidInput,
    UnsupportedShape(usize),
    Mpm(mpm::Error),
    CollisionBudget,
    NonFinite,
}

#[derive(Default)]
pub struct Solver {
    solids: AabbTree,
    triangles: AabbTree,
    bounds: Vec<Bounds>,
    near: Vec<usize>,
}

fn swept(position: DVec3, travel: DVec3, radius: f64) -> Bounds {
    Bounds {
        min: position + travel.min(DVec3::ZERO) - radius,
        max: position + travel.max(DVec3::ZERO) + radius,
    }
}

// Exact signed distance for a sphere or an oriented box. On interior medial
// axes choose a deterministic nearest face.
fn distance(body: &RigidBody, p: DVec3) -> (f64, DVec3) {
    let delta = p - body.center;
    match *body.shape() {
        Shape::Ball(r) => (delta.length() - r, delta.try_normalize().unwrap_or(DVec3::Z)),
        Shape::Box(half) => {
            let local = body.rotation.conjugate() * delta;
            let outside = local - local.clamp(-half, half);
            if let Some(n) = outside.try_normalize() {
                return (outside.length(), body.rotation * n);
            }
            let gap = local.abs() - half;
            let mut axis = 0;
            for a in 1..3 {
                if gap[a] > gap[axis] {
                    axis = a;
                }
            }
            (gap[axis], body.rotation * DVec3::AXES[axis] * local[axis].signum())
        }
        _ => unreachable!(),
    }
}

struct Pair {
    normal: DVec3,
    gap: f64,
    relative: DVec3,
    inverse_mass: f64,
}

impl Pair {
    /// Positive gaps allow closing up to the available distance. Penetrations
    /// receive a small separation bias. Friction is bounded by the normal impulse.
    fn impulse(&self, dt: f64, law: Contact, rotation: impl Fn(DVec3) -> DVec3) -> DVec3 {
        let n = self.normal;
        let vn = n.dot(self.relative);
        let target = if self.gap > 0.0 {
            -self.gap / dt
        } else {
            (-0.15 * self.gap / dt).max(-law.restitution * vn)
        };
        if vn >= target || self.inverse_mass <= 0.0 {
            return DVec3::ZERO;
        }
        let magnitude = (target - vn) / (self.inverse_mass + n.dot(rotation(n)));
        let push = magnitude * n;
        let v = self.relative + self.inverse_mass * push + rotation(push);
        let tangent = v - n * v.dot(n);
        let Some(t) = tangent.try_normalize() else {
            return push;
        };
        let stick = tangent.length() / (self.inverse_mass + t.dot(rotation(t)));
        push - t * stick.min(law.friction * magnitude)
    }
}

fn rigid_pair(pair: Pair, body: &RigidBody, point: DVec3, dt: f64, law: Contact) -> DVec3 {
    let r = point - body.center;
    let pair = Pair {
        inverse_mass: pair.inverse_mass + body.inv_mass,
        relative: pair.relative - body.speed_at(r),
        ..pair
    };
    pair.impulse(dt, law, |j| (body.inv_inertia * r.cross(j)).cross(r))
}

fn react(world: &mut World, id: usize, point: DVec3, impulse: DVec3, report: &mut Report) {
    if world.bodies()[id].motion() == Motion::Dynamic {
        world.apply_impulse(id, point, impulse);
        report.rigid_impulse += impulse;
    } else {
        report.support_impulse += impulse;
    }
}

struct Patch {
    ids: [usize; 3],
    weights: DVec3,
    point: DVec3,
    normal: DVec3,
    velocity: DVec3,
    inverse_mass: f64,
}

impl Patch {
    fn sample(cloth: &xpbd::Cloth, face: usize, p: DVec3) -> Self {
        let ids = cloth.triangles[face];
        let vertices = ids.map(|i| cloth.body.points[i]);
        let (point, weights) = closest(p, vertices);
        let mut velocity = DVec3::ZERO;
        let mut inverse_mass = 0.0;
        for (k, i) in ids.into_iter().enumerate() {
            velocity += weights[k] * cloth.body.velocity[i];
            inverse_mass += weights[k] * weights[k] * cloth.body.inverse_mass(i);
        }
        let normal = (p - point).try_normalize().unwrap_or_else(|| {
            let [a, b, c] = vertices;
            (b - a).cross(c - a).try_normalize().unwrap_or(DVec3::Z)
        });
        Self {
            ids,
            weights,
            point,
            normal,
            velocity,
            inverse_mass,
        }
    }

    fn apply(&self, cloth: &mut xpbd::Cloth, impulse: DVec3, report: &mut Report) {
        for (k, i) in self.ids.into_iter().enumerate() {
            let j = self.weights[k] * impulse;
            let inverse = cloth.body.inverse_mass(i);
            if inverse == 0.0 {
                report.support_impulse += j;
            } else {
                cloth.body.velocity[i] += inverse * j;
                report.fabric_impulse += j;
            }
        }
    }
}

impl Solver {
    fn rebuild(&mut self, world: &World, fabric: Option<&Fabric<'_>>, dt: f64, law: Contact) {
        self.bounds.clear();
        for body in world.bodies() {
            let radius = match *body.shape() {
                Shape::Ball(r) => r,
                Shape::Box(h) => h.length(),
                _ => unreachable!(),
            };
            self.bounds.push(swept(body.center, body.velocity * dt, radius));
        }
        self.solids.update(&self.bounds);
        self.bounds.clear();
        if let Some(sheet) = fabric {
            let body = &sheet.cloth.body;
            for face in &sheet.cloth.triangles {
                let mut min = DVec3::splat(f64::INFINITY);
                let mut max = DVec3::splat(f64::NEG_INFINITY);
                for &i in face {
                    let b = swept(body.points[i], body.velocity[i] * dt, law.thickness);
                    min = min.min(b.min);
                    max = max.max(b.max);
                }
                self.bounds.push(Bounds {
                    min,
                    max,
                });
            }
        }
        self.triangles.update(&self.bounds);
    }

    fn hits(tree: &AabbTree, near: &mut Vec<usize>, bounds: Bounds) {
        near.clear();
        tree.query(bounds, |id| {
            near.push(id);
        });
        near.sort_unstable();
    }

    fn cloth_contacts(
        &mut self,
        world: &mut World,
        sheet: &mut Fabric<'_>,
        dt: f64,
        law: Contact,
        report: &mut Report,
    ) {
        for id in 0..world.bodies().len() {
            let b = &world.bodies()[id];
            let radius = b.radius();
            Self::hits(&self.triangles, &mut self.near, swept(b.center, b.velocity * dt, radius));
            report.candidates += self.near.len();
            for &face in &self.near {
                let b = &world.bodies()[id];
                let patch = Patch::sample(sheet.cloth, face, b.center);
                let gap = b.center.distance(patch.point) - radius - law.thickness;
                let pair = Pair {
                    normal: -patch.normal,
                    gap,
                    relative: patch.velocity,
                    inverse_mass: patch.inverse_mass,
                };
                let j = rigid_pair(pair, b, patch.point, dt, law);
                if j != DVec3::ZERO {
                    patch.apply(sheet.cloth, j, report);
                    react(world, id, patch.point, -j, report);
                    report.rigid_fabric += 1;
                    report.max_overlap = report.max_overlap.max(-gap);
                }
            }
        }
    }

    /// Perform one fixed tick. Rejected attempts leave all participants at
    /// the old time. A finer subdivision may be requested on retry.
    pub fn step(
        &mut self,
        world: &mut World,
        mut grains: Option<Granular<'_>>,
        mut fabric: Option<Fabric<'_>>,
        law: Contact,
        subdivisions: usize,
    ) -> Result<Report, Error> {
        if subdivisions == 0
            || !world.gravity.is_finite()
            || world.settings().dt / subdivisions as f64 <= 0.0
            || (grains.is_none() && fabric.is_none())
            || !law.friction.is_finite()
            || law.friction < 0.0
            || !(0.0..=1.0).contains(&law.restitution)
            || !law.thickness.is_finite()
            || law.thickness < 0.0
        {
            return Err(Error::InvalidInput);
        }
        for (id, body) in world.bodies().iter().enumerate() {
            if !matches!(body.shape(), Shape::Ball(_))
                && !(fabric.is_none() && matches!(body.shape(), Shape::Box(_)))
            {
                return Err(Error::UnsupportedShape(id));
            }
        }
        if let Some(s) = &fabric {
            let step = s.integration;
            if !s.cloth.body.valid_state()
                || s.cloth.triangles.is_empty()
                || s.cloth.triangles.iter().any(|&[i, j, k]| {
                    i == j || j == k || i == k || i.max(j).max(k) >= s.cloth.body.points.len()
                })
                || step.dt != world.settings().dt
                || step.gravity != world.gravity
                || step.iterations == 0
                || !step.thickness.is_finite()
                || step.thickness < 0.0
                || !(0.0..=1.0).contains(&step.retention)
            {
                return Err(Error::InvalidInput);
            }
        }
        let initial = world.checkpoint();
        let points = grains.as_ref().map(|g| g.points.to_vec());
        let cloth =
            fabric.as_ref().map(|s| (s.cloth.body.points.clone(), s.cloth.body.velocity.clone()));
        world.begin();
        let mut report = Report::default();
        let dt = world.settings().dt / subdivisions as f64;
        for _ in 0..subdivisions {
            let attempt = self.advance(world, grains.as_mut(), fabric.as_mut(), law, dt, &mut report);
            if let Err(error) = attempt {
                world.restore(&initial);
                if let (Some(saved), Some(g)) = (points, grains) {
                    g.points.copy_from_slice(&saved);
                }
                if let (Some((positions, velocity)), Some(f)) = (cloth, fabric) {
                    f.cloth.body.points = positions;
                    f.cloth.body.velocity = velocity;
                }
                return Err(error);
            }
            report.substeps += 1;
        }
        world.commit();
        Ok(report)
    }

    fn advance(
        &mut self,
        world: &mut World,
        grains: Option<&mut Granular<'_>>,
        mut fabric: Option<&mut Fabric<'_>>,
        law: Contact,
        dt: f64,
        report: &mut Report,
    ) -> Result<(), Error> {
        world.kick(dt);
        if let Some(sheet) = &mut fabric {
            let body = &mut sheet.cloth.body;
            for i in 0..body.points.len() {
                if body.inverse_mass(i) > 0.0 {
                    body.velocity[i] += world.gravity * dt;
                }
            }
        }
        self.rebuild(world, fabric.as_deref(), dt, law);
        if let Some(sheet) = &mut fabric {
            self.cloth_contacts(world, sheet, dt, law, report);
        }
        if let Some(g) = grains {
            g.solver
                .step_grid(g.points, dt, world.gravity, g.floor, |p, m, v| {
                    let bounds = swept(p, *v * dt, 0.0);
                    if !world.bodies().is_empty() {
                        Self::hits(&self.solids, &mut self.near, bounds);
                        report.candidates += self.near.len();
                        for &id in &self.near {
                            let body = &world.bodies()[id];
                            let (gap, normal) = distance(body, p);
                            // Grid support extends into neighboring solids. Only constrain
                            // incoming nodal velocity, never eject kernel mass by depth / dt.
                            let pair = Pair {
                                normal,
                                gap: gap.max(0.0),
                                relative: *v,
                                inverse_mass: m.recip(),
                            };
                            let j = rigid_pair(pair, body, p, dt, law);
                            if j != DVec3::ZERO {
                                *v += j / m;
                                react(world, id, p, -j, report);
                                report.granular_impulse += j;
                                report.rigid_grid += 1;
                                report.max_overlap = report.max_overlap.max(-gap);
                            }
                        }
                    }
                })
                .map_err(Error::Mpm)?;
            // A grid stencil straddles a thin sheet and cannot identify which
            // side owns its mass. Resolve the material points after G2P instead.
            if let Some(sheet) = &mut fabric {
                for point in g.points.iter_mut() {
                    let start = point.position - point.velocity * dt;
                    let radius = 0.5 * point.rest_volume().cbrt();
                    let bounds = swept(start, point.velocity * dt, radius);
                    Self::hits(&self.triangles, &mut self.near, bounds);
                    report.candidates += self.near.len();
                    for &face in &self.near {
                        let patch = Patch::sample(sheet.cloth, face, start);
                        let gap = start.distance(patch.point) - radius - law.thickness;
                        let pair = Pair {
                            normal: patch.normal,
                            gap,
                            relative: point.velocity - patch.velocity,
                            inverse_mass: point.mass().recip() + patch.inverse_mass,
                        };
                        let j = pair.impulse(dt, law, |_| DVec3::ZERO);
                        if j != DVec3::ZERO {
                            point.velocity += j / point.mass();
                            patch.apply(sheet.cloth, -j, report);
                            report.granular_impulse += j;
                            report.material_fabric += 1;
                            report.max_overlap = report.max_overlap.max(-gap);
                        }
                    }
                    point.position = start + dt * point.velocity;
                    if !point.velocity.is_finite() || !point.position.is_finite() {
                        return Err(Error::NonFinite);
                    }
                }
            }
        }
        if let Some(s) = fabric {
            let step = xpbd::Step {
                dt,
                gravity: DVec3::ZERO,
                retention: s.integration.retention.powf(dt / s.integration.dt),
                ..s.integration
            };
            s.cloth.body.advance(step, &[]);
            if !s.cloth.body.valid_state() {
                return Err(Error::NonFinite);
            }
        }
        if !world.drift(dt) {
            return Err(Error::CollisionBudget);
        }
        Ok(())
    }
}
