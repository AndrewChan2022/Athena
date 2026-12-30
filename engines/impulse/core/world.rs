use crate::collision::Collision;
use crate::rigid::contact::Solver;
use crate::rigid::island::Islands;
use crate::spatial::{AabbTree, BroadPhase};
use crate::{DVec3, GRAVITY, Joint, Motion, RigidBody, Settings, Shape, Statistics};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impact {
    pub body: usize,
    /// None denotes the floor.
    pub other: Option<usize>,
    pub point: DVec3,
    /// Points towards the first body.
    pub normal: DVec3,
    pub speed: f64,
}

pub(crate) struct Checkpoint {
    bodies: Vec<RigidBody>,
    cache: crate::collision::ContactCache,
    last_gravity: DVec3,
}

pub struct World {
    pub gravity: DVec3,
    last_gravity: DVec3,
    settings: Settings,
    bodies: Vec<RigidBody>,
    collision: Collision,
    solver: Solver,
    joints: Vec<Joint>,
    islands: Islands,
    impacts: Vec<Impact>,
    tick: u64,
    stats: Statistics,
}

impl Default for World {
    fn default() -> Self {
        Self::new(Settings::default())
    }
}

impl World {
    pub fn new(settings: Settings) -> Self {
        Self::with_broad_phase(settings, Box::<AabbTree>::default())
    }

    pub fn with_broad_phase(settings: Settings, broad: Box<dyn BroadPhase>) -> Self {
        assert!(settings.dt.is_finite() && settings.dt > 0.0);
        assert!(settings.iterations > 0 && settings.max_ccd_steps > 0);
        assert!(settings.bounce_threshold.is_finite() && settings.bounce_threshold > 0.0);
        // Slot zero supplies static mass and material to the half-space contact solver.
        let mut floor = RigidBody::fixed(Shape::Ball(1.0), DVec3::ZERO);
        if let Some(material) = settings.floor {
            material.validate();
            floor.material = material;
        }
        Self {
            gravity: GRAVITY,
            last_gravity: GRAVITY,
            settings,
            bodies: vec![floor],
            collision: Collision::new(broad),
            solver: Solver::default(),
            joints: Vec::new(),
            islands: Islands::default(),
            impacts: Vec::new(),
            tick: 0,
            stats: Statistics::default(),
        }
    }

    pub fn add(&mut self, mut body: RigidBody) -> usize {
        let id = self.bodies.len() - 1;
        self.collision.shapes.push(body.prepare());
        body.wake();
        self.bodies.push(body);
        id
    }

    pub fn add_joint(&mut self, joint: Joint) {
        assert!(self.bodies[joint.a].inv_mass + self.bodies[joint.b].inv_mass > 0.0);
        self.bodies[joint.a].wake();
        self.bodies[joint.b].wake();
        self.joints.push(joint);
    }

    pub fn apply_impulse(&mut self, id: usize, point: DVec3, impulse: DVec3) {
        assert!(point.is_finite() && impulse.is_finite());
        let body = &mut self.bodies[id + 1];
        assert_eq!(body.motion(), Motion::Dynamic);
        body.wake();
        body.impulse(point - body.center, impulse);
    }

    pub fn set_kinematic_velocity(&mut self, id: usize, linear: DVec3, angular: DVec3) {
        assert!(linear.is_finite() && angular.is_finite());
        let body = &mut self.bodies[id + 1];
        assert_eq!(body.motion(), Motion::Kinematic);
        body.velocity = linear;
        body.spin = angular;
    }

    pub fn bodies(&self) -> &[RigidBody] {
        &self.bodies[1..]
    }

    /// Physical time in seconds. Failed attempts never increment this clock.
    pub fn seconds(&self) -> f64 {
        self.tick as f64 * self.settings.dt
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn statistics(&self) -> Statistics {
        self.stats
    }

    pub fn settings(&self) -> Settings {
        self.settings
    }

    /// Advance one fixed tick, splitting at linear time of impact for flagged bodies.
    pub fn step(&mut self) -> &[Impact] {
        let backup = self.bodies.iter().any(|body| body.ccd).then(|| self.checkpoint());
        self.begin();
        if self.substep(self.settings.dt) {
            self.commit();
        } else {
            self.restore(backup.as_ref().expect("CCD requires a checkpoint"));
        }
        &self.impacts
    }

    pub(crate) fn checkpoint(&self) -> Checkpoint {
        Checkpoint {
            bodies: self.bodies.clone(),
            cache: self.collision.cache.clone(),
            last_gravity: self.last_gravity,
        }
    }

    pub(crate) fn restore(&mut self, state: &Checkpoint) {
        self.bodies.clone_from(&state.bodies);
        self.collision.cache.clone_from(&state.cache);
        self.last_gravity = state.last_gravity;
        self.impacts.clear();
        self.stats.substeps = 0;
    }

    pub(crate) fn begin(&mut self) {
        assert!(self.gravity.is_finite());
        self.impacts.clear();
        self.stats = Statistics::default();
        self.stats.requested_dt = self.settings.dt;
    }

    pub(crate) fn substep(&mut self, interval: f64) -> bool {
        self.kick(interval);
        self.drift(interval)
    }

    pub(crate) fn kick(&mut self, interval: f64) {
        for body in &mut self.bodies[1..] {
            if self.last_gravity != self.gravity {
                body.wake();
            }
            if body.motion() == Motion::Dynamic && !body.sleeping {
                body.velocity += self.gravity * interval;
            }
        }
        self.last_gravity = self.gravity;
    }

    pub(crate) fn drift(&mut self, interval: f64) -> bool {
        let ccd = self.bodies[1..].iter().any(|body| body.ccd);
        let mut splits = 0;
        let mut remaining = interval;
        while remaining > 0.0 {
            let mut dt = remaining;
            if ccd {
                self.collision.candidates(&self.bodies, self.settings.floor.is_some(), remaining);
                dt = self.collision.first_hit(&self.bodies, remaining);
                if dt < remaining {
                    // A final collision-free sweep is safe even after the last split.
                    if splits == self.settings.max_ccd_steps {
                        self.stats.ccd_limit_reached = true;
                        return false;
                    }
                    splits += 1;
                    self.stats.ccd_splits += 1;
                }
            }
            for body in &mut self.bodies {
                body.advance(dt);
            }
            self.solve_contacts(interval);
            remaining -= dt;
        }
        self.stats.substeps += 1;
        true
    }

    pub(crate) fn commit(&mut self) {
        self.stats.accepted_dt = self.settings.dt;
        self.islands.sleep(&mut self.bodies, self.settings.sleep_ticks);
        self.stats.sleeping = self.bodies.iter().filter(|b| b.sleeping()).count();
        self.tick += 1;
    }

    pub fn impacts(&self) -> &[Impact] {
        &self.impacts
    }

    fn solve_contacts(&mut self, interval: f64) {
        self.collision.candidates(&self.bodies, self.settings.floor.is_some(), 0.0);
        self.collision.generate(&self.bodies, &mut self.impacts, self.settings.bounce_threshold);
        self.stats.candidates += self.collision.pairs.len();
        self.stats.contacts += self.collision.contacts.len();
        self.stats.islands =
            self.islands.build(&mut self.bodies, &self.collision.contacts, &self.joints);
        self.stats.warm_starts += self.solver.solve(
            &mut self.bodies,
            &mut self.collision.contacts,
            &self.joints,
            self.settings.iterations,
            interval,
        );
        self.collision.store_impulses();
    }
}
