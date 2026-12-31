use glam::Vec3;

/// A velocity field in solver units per second.
pub trait FlowField {
    fn velocity(&self, point: Vec3, time: f32) -> Vec3;
}

#[derive(Clone, Copy, Debug)]
pub enum Envelope {
    Steady,
    Pulse {
        start: f32,
        duration: f32,
    },
}

impl Envelope {
    pub(super) fn gain(self, time: f32) -> f32 {
        match self {
            Self::Steady => 1.,
            Self::Pulse {
                start,
                duration,
            } => {
                let t = ((time - start) / duration).clamp(0., 1.);
                0.5 - 0.5 * (std::f32::consts::TAU * t).cos()
            }
        }
    }
}

/// Axis direction and aperture in world space. Spread is radial growth per axial unit.
#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub center: Vec3,
    pub direction: Vec3,
    pub radius: f32,
    pub speed: f32,
    pub spread: f32,
    pub envelope: Envelope,
}

#[derive(Clone, Copy, Debug)]
pub enum Source {
    Gust {
        velocity: Vec3,
        envelope: Envelope,
    },
    Jet(Emitter),
    Inlet(super::RoundInlet),
    /// A translating, axisymmetric puff with a zero-net-flux return flow.
    /// Center is specified at pulse start. Speed and translation are independent.
    VortexRing {
        center: Vec3,
        direction: Vec3,
        radius: f32,
        speed: f32,
        translation: f32,
        start: f32,
        duration: f32,
    },
    Fan {
        outlet: Emitter,
        swirl: f32,
        hub_fraction: f32,
    },
}

impl Source {
    /// Four float4 rows shared with the GPU wake pass.
    pub fn packed(&self) -> [[f32; 4]; 4] {
        let (position, direction, spread, envelope, kind, swirl, hub) = match *self {
            Self::Inlet(nozzle) => {
                return nozzle.packed();
            }
            Self::Gust {
                velocity,
                envelope,
            } => {
                assert!(velocity.is_finite());
                ([0.; 4], velocity.extend(0.).to_array(), 0., envelope, 1., 0., 0.)
            }
            Self::VortexRing {
                center,
                direction,
                radius,
                speed,
                translation,
                start,
                duration,
            } => {
                assert!(center.is_finite() && direction.is_normalized());
                assert!(radius.is_finite() && radius > 0.);
                assert!(speed.is_finite() && translation.is_finite());
                (
                    center.extend(radius).to_array(),
                    direction.extend(speed).to_array(),
                    translation,
                    Envelope::Pulse {
                        start,
                        duration,
                    },
                    4.,
                    0.,
                    0.,
                )
            }
            Self::Jet(e)
            | Self::Fan {
                outlet: e,
                ..
            } => {
                assert!(e.center.is_finite() && e.direction.is_normalized());
                assert!(e.speed > 0. && e.speed.is_finite());
                assert!(e.radius > 0. && e.radius.is_finite());
                assert!(e.spread >= 0. && e.spread.is_finite());
                let (kind, swirl, hub) = match *self {
                    Self::Fan {
                        swirl,
                        hub_fraction,
                        ..
                    } => {
                        assert!(swirl.is_finite() && (0.0..1.).contains(&hub_fraction));
                        (3., swirl, hub_fraction)
                    }
                    _ => (2., 0., 0.),
                };
                (
                    e.center.extend(e.radius).to_array(),
                    e.direction.extend(e.speed).to_array(),
                    e.spread,
                    e.envelope,
                    kind,
                    swirl,
                    hub,
                )
            }
        };
        let (start, duration) = match envelope {
            Envelope::Steady => (0., 0.),
            Envelope::Pulse {
                start,
                duration,
            } => {
                assert!(start.is_finite() && duration.is_finite() && duration > 0.);
                (start, duration)
            }
        };
        [position, direction, [kind, spread, start, duration], [swirl, hub, 0., 0.]]
    }
}

impl FlowField for Source {
    fn velocity(&self, point: Vec3, time: f32) -> Vec3 {
        let outlet = match *self {
            Self::Inlet(nozzle) => {
                return nozzle.velocity(point, time);
            }
            Self::Gust {
                velocity,
                envelope,
            } => {
                return velocity * envelope.gain(time);
            }
            Self::VortexRing {
                center,
                direction,
                radius,
                speed,
                translation,
                start,
                duration,
            } => {
                let gain = Envelope::Pulse {
                    start,
                    duration,
                }
                .gain(time);
                let relative = (point - center - direction * (translation * (time - start))) / radius;
                let axial = relative.dot(direction);
                let radial = relative - axial * direction;
                let shape = (-0.5 * relative.length_squared()).exp();
                let through = 1. - 0.5 * radial.length_squared();
                return speed * gain * shape * (through * direction + 0.5 * axial * radial);
            }
            Self::Jet(e)
            | Self::Fan {
                outlet: e,
                ..
            } => e,
        };
        let axis = outlet.direction;
        let delta = point - outlet.center;
        let s = delta.dot(axis);
        if s < 0. {
            return Vec3::ZERO;
        }
        let width = outlet.radius + outlet.spread * s;
        let delay = s * (1. + 0.5 * outlet.spread * s / outlet.radius) / outlet.speed;
        let speed = outlet.speed * outlet.radius / width * outlet.envelope.gain(time - delay);
        let radial = (delta - s * axis) / width;
        let r2 = radial.length_squared();
        if let Self::Fan {
            swirl,
            hub_fraction,
            ..
        } = *self
        {
            let r = r2.sqrt();
            let core = ((r - hub_fraction) / 0.12).clamp(0., 1.);
            let tip = ((1. - r) / 0.12).clamp(0., 1.);
            return speed * core * tip * (axis + swirl * axis.cross(radial));
        }
        let profile = (-0.5 * r2).exp();
        // Continuity for the steady Gaussian. The entrainment is inward
        // outside the mixing layer. Limit its far-field reach smoothly.
        let ratio = if r2 < 1e-4 {
            0.5 - 0.125 * r2
        } else {
            (1. - profile) / r2
        };
        let transverse = outlet.spread * (profile - ratio) * (-r2 / 64.).exp();
        speed * (axis * profile + radial * transverse)
    }
}

#[derive(Default, Clone, Debug)]
pub struct Airflow {
    sources: Vec<Source>,
}

impl Airflow {
    pub fn add(&mut self, source: Source) {
        source.packed();
        self.sources.push(source);
    }

    pub fn sources(&self) -> &[Source] {
        &self.sources
    }
}

impl FlowField for Airflow {
    fn velocity(&self, point: Vec3, time: f32) -> Vec3 {
        let mut total = Vec3::ZERO;
        for source in &self.sources {
            total += source.velocity(point, time);
        }
        total
    }
}
