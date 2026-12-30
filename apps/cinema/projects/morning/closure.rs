//! Reduced cavity and ejecta model for the fine impact study.
use super::liquid::{DT, KINEMATIC_VISCOSITY, RADIUS, SPEED, TENSION_OVER_DENSITY};
use glam::Vec3;

// Scene coordinates are model units. Calibrate the common length scale
// from the reference flight duration, keeping the solver and shutter clocks.
pub const GRAVITY: f32 = 9.81 / 0.44;
pub const ENTRY_RATIO: f32 = 1.21;
pub const RIM_SPEED_RATIO: f64 = 1.13;
pub const SHEET_SPEED_RATIO: f64 = 1.19;

// Effective height of the draining column relative to immersion depth.
// The work fraction and speed limit calibrate the unresolved axial jet.
const HEAD_FRACTION: f32 = 0.39;
const FOCUS_FRACTION: f32 = 0.041;
const JET_LIMIT: f32 = 5.90;

#[derive(Default)]
pub struct Cavity {
    radius: f32,
    speed: f32,
    started: bool,
}

impl Cavity {
    // Rayleigh collapse of an empty spherical cavity under hydrostatic head.
    // Stop at the marker resolution, before the singular end of collapse.
    pub fn close(&mut self, depth: f32, spacing: f32) -> bool {
        if !self.started {
            self.radius = RADIUS;
            self.started = true;
        }
        let cutoff = 2. * spacing;
        let mut remaining = DT;
        while remaining > 0. && self.radius > cutoff {
            let r = self.radius;
            let head = HEAD_FRACTION * GRAVITY * depth
                + (2. * TENSION_OVER_DENSITY + 4. * KINEMATIC_VISCOSITY * self.speed) / r;
            let acceleration = -(head + 1.5 * self.speed.powi(2)) / r;
            let dt = remaining.min(0.1 * r / (self.speed.abs() + remaining * acceleration.abs()));
            self.speed += dt * acceleration;
            self.radius += dt * self.speed;
            remaining -= dt;
        }
        self.radius <= cutoff
    }

    pub fn launch_speed(&self, work: f32, mass: f32) -> f32 {
        // Bound the focused jet by both the available impact work and
        // the inward speed of the collapsing wall.
        (2. * FOCUS_FRACTION * work / mass).sqrt().min(-self.speed).min(JET_LIMIT)
    }
}

pub fn ejecta(v: Vec3, radial: Vec3, tangent: Vec3, angle: f32, section: f32) -> Vec3 {
    let speed = v.length();
    let intensity = speed / SPEED;
    let t = ((intensity - 1.04) / 0.43).clamp(0., 1.);
    let tip = t * t * (3. - 2. * t);
    let cross = 0.55 * (5. * angle + 1.1).sin() + 0.26 * (13. * angle).cos();
    let shear = (intensity - 0.75) * cross + 0.22 * section.tanh() * (7. * angle + 0.5).sin();
    // Send the slower body of the sheet outward. Concentrate axial
    // velocity in a narrow skin at the crests of the incident pulse.
    let slope = 0.21 * (intensity - 0.95);
    let tilt = slope * (0.54 * Vec3::Z - 0.84 * radial);
    v + speed * (shear * tangent + tilt + 0.058 * tip * Vec3::Z)
}

// The moving surface layer leaves a broader, slower annular sheet
// below the fast crests. The entry projection enforces the total
// momentum and kinetic-energy budget after distributing both streams.
pub fn feed_rim(v: Vec3, flow: Vec3, radial: Vec3, section: f32, depth: f32) -> Vec3 {
    let width = section * section + depth * depth;
    let layer = (-width * width * 0.65).exp();
    let wall = (0.26 * radial + 0.92 * Vec3::Z) * (SPEED * layer);
    let skin = v.length() / SPEED;
    let crest = ((skin - 0.62) / 0.82).clamp(0., 1.);
    0.34 * wall + (0.66 + 0.070 * crest + 0.022 * crest * (1. - crest)) * flow
}

// Transverse shear varies more strongly in the exposed skin than in
// the shared sheet at the root. Retain the angular velocity variation
// of the fastest tips, filling troughs with the annular mean below.
pub fn sheet_flow(v: Vec3, flow: Vec3, radial: Vec3, section: f32, depth: f32) -> Vec3 {
    let envelope = (-(section * section + depth * depth)).exp();
    let mean = (0.558 * radial + 0.87 * Vec3::Z) * (SPEED * envelope);
    let deficit = (mean.length() - v.length()).max(0.);
    let tangent = Vec3::Z.cross(radial);
    let shear = flow.dot(tangent);
    // Opposing circulation cells vary the launch angle across the
    // moving surface layer without imposing a single swirl direction.
    let azimuth = radial.y.atan2(radial.x);
    let cross = 0.24 * (depth + 0.44) * (4. * azimuth + 0.6).cos();
    flow + 0.40 * deficit * Vec3::Z + (cross * v.length() - 0.05 * shear) * tangent
}

// The fastest crests shear across the entry section and turn upward.
// The projection in expand_impact restores the combined impulse and work.
pub fn crest_turn(v: Vec3, radial: Vec3, section: f32, depth: f32) -> Vec3 {
    let speed = v.length();
    let skin = ((speed / SPEED - 1.04) / 0.46).clamp(0., 1.);
    let fraction = skin * skin * (3. - 2. * skin);
    let azimuth = radial.y.atan2(radial.x);
    let tilt = 0.018 * (Vec3::Z - 0.62 * radial);
    let slip = (0.10 * section + 0.54 * (depth + 0.18) * (5. * azimuth).cos()) * Vec3::Z.cross(radial);
    (tilt + slip) * fraction * speed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_fast_crests_turn_and_shear_across_the_section() {
        let radial = Vec3::X;
        assert_eq!(crest_turn(SPEED * radial, radial, 0.8, -0.3), Vec3::ZERO);
        let fast = 1.5 * SPEED * radial;
        let outer = crest_turn(fast, radial, 0.25, -0.18);
        let inner = crest_turn(fast, radial, -0.25, -0.18);
        assert!(outer.z > 0. && outer.x < 0.);
        assert!(outer.y > 0. && inner.y < 0.);
        assert_eq!(outer.z, inner.z);
        assert!(crest_turn(fast, radial, 0., 0.).y > outer.y);
    }

    fn collapse(depth: f32) -> (usize, Cavity) {
        let mut cavity = Cavity::default();
        for tick in 1..=600 {
            let closed = cavity.close(depth, 0.014);
            assert!(cavity.radius > 0. && cavity.speed.is_finite());
            assert!(cavity.speed < 0.);
            if closed {
                return (tick, cavity);
            }
        }
        panic!("cavity did not close");
    }

    #[test]
    fn head_controls_closure_and_a_rejected_transfer_can_retry() {
        let (ticks, mut cavity) = collapse(0.25);
        assert!(collapse(0.125).0 > ticks);
        let speed = cavity.speed;
        assert!(cavity.close(0.25, 0.014));
        assert_eq!(cavity.speed, speed);
    }

    #[test]
    fn launch_is_limited_by_work_wall_speed_and_jet_limit() {
        let (_, cavity) = collapse(0.25);
        assert_eq!(cavity.launch_speed(0., 2.), 0.);
        assert!((cavity.launch_speed(4., 2.).powi(2) - 4. * FOCUS_FRACTION).abs() < 1e-6);
        assert_eq!(cavity.launch_speed(1e6, 2.), JET_LIMIT);
        let slow = Cavity {
            speed: -0.5,
            ..cavity
        };
        assert_eq!(slow.launch_speed(1e6, 2.), 0.5);
    }
}
