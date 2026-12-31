use super::{Envelope, FlowField};
use glam::Vec3;

/// Finite, round inlet. The center is the upstream end of the forcing
/// slab, usually just outside the inflow boundary of the wake.
#[derive(Clone, Copy, Debug)]
pub struct RoundInlet {
    pub center: Vec3,
    pub direction: Vec3,
    pub radius: f32,
    pub lip_width: f32,
    pub length: f32,
    pub speed: f32,
    pub start: f32,
    pub duration: f32,
    pub disturbance: f32,
    pub strouhal: f32,
}

impl RoundInlet {
    pub(super) fn packed(&self) -> [[f32; 4]; 4] {
        assert!(self.center.is_finite() && self.direction.is_normalized());
        for length in [self.radius, self.length, self.speed, self.duration, self.strouhal] {
            assert!(length.is_finite() && length > 0.);
        }
        assert!(self.start.is_finite());
        assert!(self.lip_width > 0. && self.lip_width <= self.radius * 0.5);
        assert!((0.0..=0.5).contains(&self.disturbance));
        [
            self.center.extend(self.radius).to_array(),
            self.direction.extend(self.speed).to_array(),
            [5., self.lip_width, self.start, self.duration],
            [self.length, self.disturbance, self.strouhal, 0.],
        ]
    }

    /// First, second and fourth azimuthal harmonics on the lip.
    /// Their angular integrals vanish at every radius and instant.
    fn modes(&self, radial: Vec3, time: f32) -> f32 {
        let reference = if self.direction.z.abs() < 0.9 {
            Vec3::Z
        } else {
            Vec3::Y
        };
        let e = self.direction.cross(reference).normalize();
        let theta = radial.dot(self.direction.cross(e)).atan2(radial.dot(e));
        let frequency = self.strouhal * self.speed / (2. * self.radius);
        let phase = std::f32::consts::TAU * frequency * (time - self.start);
        0.5 * (theta - phase).cos()
            + 0.32 * (2. * theta + 1.73 * phase).sin()
            + 0.18 * (4. * theta - 2.41 * phase).cos()
    }
}

impl FlowField for RoundInlet {
    fn velocity(&self, point: Vec3, time: f32) -> Vec3 {
        let relative = point - self.center;
        let axial = relative.dot(self.direction);
        if axial < 0. || axial >= self.length || time <= self.start || time >= self.start + self.duration
        {
            return Vec3::ZERO;
        }
        let radial = relative - axial * self.direction;
        let r = radial.length();
        let q = (r - self.radius) / self.lip_width;
        if q > 6. {
            return Vec3::ZERO;
        }
        let pulse = Envelope::Pulse {
            start: self.start,
            duration: self.duration,
        }
        .gain(time);
        let t = ((axial / self.length - 0.5) * 2.).max(0.);
        let taper = 1. - t * t * (3. - 2. * t);
        let profile = 0.5 * (1. - q.tanh());
        let shear = 4. * profile * (1. - profile) * (r / self.radius).min(1.);
        let shape = profile * (1. + self.disturbance * shear * self.modes(radial, time));
        self.direction * (self.speed * pulse * taper * shape)
    }
}
