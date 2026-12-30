//! Components contain dynamic bodies only. A common floor must never connect independent stacks.
use crate::collision::Contact;
use crate::{DVec3, Joint, Motion, RigidBody};

#[derive(Default)]
pub(crate) struct Islands {
    parent: Vec<usize>,
    active: Vec<bool>,
    moving: Vec<bool>,
}

impl Islands {
    fn root(&mut self, mut i: usize) -> usize {
        while self.parent[i] != i {
            self.parent[i] = self.parent[self.parent[i]];
            i = self.parent[i];
        }
        i
    }

    pub fn build(&mut self, bodies: &mut [RigidBody], contacts: &[Contact], joints: &[Joint]) -> usize {
        self.parent.clear();
        self.parent.extend(0..bodies.len());
        self.active.resize(bodies.len(), false);
        self.active.fill(false);
        self.moving.resize(bodies.len(), false);
        self.moving.fill(false);
        let edges = contacts.iter().map(|c| (c.a, c.b)).chain(joints.iter().map(|j| (j.a, j.b)));
        for (a, b) in edges.clone() {
            if bodies[a].inv_mass > 0.0 && bodies[b].inv_mass > 0.0 {
                let ra = self.root(a);
                let rb = self.root(b);
                self.parent[ra.max(rb)] = ra.min(rb);
            }
        }
        let mut count = 0;
        for (i, body) in bodies.iter().enumerate() {
            let root = self.root(i);
            self.parent[i] = root;
            if body.inv_mass > 0.0 {
                self.active[root] |= !body.sleeping;
                count += usize::from(root == i);
            }
        }
        for (a, b) in edges {
            for (i, j) in [(a, b), (b, a)] {
                if bodies[i].motion() == Motion::Kinematic
                    && (bodies[i].velocity != DVec3::ZERO || bodies[i].spin != DVec3::ZERO)
                {
                    self.moving[self.parent[j]] = true;
                }
            }
        }
        for (i, body) in bodies.iter_mut().enumerate() {
            let root = self.parent[i];
            if body.sleeping && (self.active[root] || self.moving[root]) {
                body.wake();
            }
        }
        count
    }

    pub fn sleep(&mut self, bodies: &mut [RigidBody], ticks: u32) {
        if ticks == 0 {
            return;
        }
        for (i, body) in bodies.iter().enumerate() {
            if body.inv_mass > 0.0
                && (body.velocity.length_squared() > 1e-6 || body.spin.length_squared() > 1e-6)
            {
                self.moving[self.parent[i]] = true;
            }
        }
        self.active.fill(false);
        for (i, body) in bodies.iter_mut().enumerate() {
            if body.inv_mass == 0.0 {
                continue;
            }
            let root = self.parent[i];
            if self.moving[root] {
                body.wake();
            } else {
                body.quiet = body.quiet.saturating_add(1);
            }
            self.active[root] |= body.quiet < ticks;
        }
        for (i, body) in bodies.iter_mut().enumerate() {
            if body.inv_mass > 0.0 && !self.active[self.parent[i]] {
                body.sleeping = true;
                body.velocity = DVec3::ZERO;
                body.spin = DVec3::ZERO;
            }
        }
    }
}
