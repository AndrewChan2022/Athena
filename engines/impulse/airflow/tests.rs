use super::*;
use glam::Vec3;

fn nozzle() -> Emitter {
    Emitter {
        center: Vec3::ZERO,
        direction: Vec3::X,
        radius: 0.1,
        speed: 2.,
        spread: 0.1,
        envelope: Envelope::Steady,
    }
}

#[test]
fn spreading_jet_preserves_axial_momentum_and_entrains() {
    let source = Source::Jet(nozzle());
    assert_eq!(source.velocity(-Vec3::X, 0.), Vec3::ZERO);
    assert_eq!(source.velocity(Vec3::X, 0.), Vec3::X);
    assert!(source.velocity(Vec3::new(1., 0.5, 0.), 0.).y < 0.);
    let integral = |x| {
        let mut sum = 0.;
        for i in 0..1200 {
            let r = (i as f32 + 0.5) * 0.001;
            let u = source.velocity(Vec3::new(x, r, 0.), 0.).x;
            sum += u * u * r;
        }
        sum
    };
    assert!((integral(0.) / integral(1.) - 1.).abs() < 1e-4);
}

#[test]
fn pulse_arrival_and_superposition() {
    let mut field = Airflow::default();
    field.add(Source::Gust {
        velocity: Vec3::Z,
        envelope: Envelope::Steady,
    });
    field.add(Source::Jet(Emitter {
        envelope: Envelope::Pulse {
            start: 0.,
            duration: 0.5,
        },
        ..nozzle()
    }));
    for (time, value) in [(0.5, 0.), (1., 1.), (1.5, 0.)] {
        assert_eq!(field.velocity(Vec3::X, time), Vec3::new(value, 0., 1.));
    }
}

#[test]
fn fan_has_hub_tip_and_signed_swirl() {
    let fan = Source::Fan {
        outlet: nozzle(),
        swirl: -0.4,
        hub_fraction: 0.2,
    };
    assert_eq!(fan.velocity(Vec3::ZERO, 0.), Vec3::ZERO);
    assert_eq!(fan.velocity(Vec3::Y, 0.), Vec3::ZERO);
    let v = fan.velocity(Vec3::Y * 0.05, 0.);
    assert_eq!(v, Vec3::new(2., 0., -0.4));
}

#[test]
fn half_face_wall_drag_and_union() {
    let mut wall = Boundary {
        solids: vec![Obstacle::Plane {
            point: Vec3::ZERO,
            normal: Vec3::Z,
        }],
        thickness: 1.,
        drag: 10.,
    };
    let cut = wall.cell(Vec3::ZERO, Vec3::ONE, 0.1);
    assert_eq!(cut[..3], [0.5, 0.5, 1.]);
    assert!((cut[3] - (-1_f32).exp()).abs() < 1e-6);
    assert_eq!(wall.cell(-Vec3::Z, Vec3::ONE, 0.1), [0.; 4]);
    assert_eq!(wall.cell(Vec3::Z, Vec3::ONE, 0.1), [1.; 4]);
    wall.solids.push(Obstacle::Cylinder {
        base: Vec3::ZERO,
        height: 2.,
        radius: 1.,
    });
    assert_eq!(wall.distance(Vec3::Z), -1.);
    assert_eq!(wall.distance(3. * Vec3::Z), 1.);
}

#[test]
fn translating_ring_has_return_flow_and_zero_divergence() {
    let direction = Vec3::new(-0.8, 0., 0.6);
    let puff = Source::VortexRing {
        center: Vec3::ZERO,
        direction,
        radius: 0.2,
        speed: 2.,
        translation: 0.8,
        start: 1.,
        duration: 0.5,
    };
    let t = 1.25;
    let core = 0.2 * direction;
    assert_eq!(puff.velocity(core, 0.9), Vec3::ZERO);
    assert_eq!(puff.velocity(core, 1.6), Vec3::ZERO);
    assert!((puff.velocity(core, t) - 2. * direction).length() < 1e-5);
    assert!(puff.velocity(core + 0.4 * Vec3::Y, t).dot(direction) < 0.);
    for axial in [-0.2, 0., 0.2] {
        let center = core + axial * direction;
        let mut flux = 0.;
        let dr = 0.001;
        for k in 0..1500 {
            let r = (k as f32 + 0.5) * dr;
            let p = center + r * Vec3::Y;
            flux += std::f32::consts::TAU * r * dr * puff.velocity(p, t).dot(direction);
            if k % 50 == 0 {
                let eps = 0.001;
                let mut div = 0.;
                for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
                    let diff = puff.velocity(p + eps * axis, t) - puff.velocity(p - eps * axis, t);
                    div += diff.dot(axis) / (2. * eps);
                }
                assert!(div.abs() < 0.002);
            }
        }
        assert!(flux.abs() < 2e-6);
    }
}

fn nozzle_pulse() -> RoundInlet {
    RoundInlet {
        center: Vec3::new(1., 0., 0.),
        direction: Vec3::X,
        radius: 0.125,
        lip_width: 0.025,
        length: 0.2,
        speed: 4.,
        start: 1.,
        duration: 0.5,
        disturbance: 0.21,
        strouhal: 0.36,
    }
}

#[test]
fn inlet_is_local_and_preserves_azimuthal_mean() {
    let jet = nozzle_pulse();
    let center = jet.center + 0.05 * jet.direction;
    for t in [0., 1., 1.5, 2.] {
        assert_eq!(jet.velocity(center, t), Vec3::ZERO);
    }
    let peak = 1.25;
    assert_eq!(jet.velocity(jet.center - 0.01 * Vec3::X, peak), Vec3::ZERO);
    assert_eq!(jet.velocity(center + jet.length * Vec3::X, peak), Vec3::ZERO);
    assert!((jet.velocity(center, peak).x - jet.speed).abs() < 0.001);
    let mut min = jet.speed;
    let mut max = 0_f32;
    let mut avg = 0.;
    for k in 0..256 {
        let phase = std::f32::consts::TAU * k as f32 / 256.;
        let p = center + jet.radius * (phase.cos() * Vec3::Y + phase.sin() * Vec3::Z);
        let u = jet.velocity(p, peak);
        assert_eq!(u.y, 0.);
        assert_eq!(u.z, 0.);
        avg += u.x / 256.;
        min = min.min(u.x);
        max = max.max(u.x);
    }
    assert!((avg - 0.5 * jet.speed).abs() < 1e-5);
    assert!(max - min > 0.2);
}

#[test]
fn tilted_inlet_keeps_axis_and_pulse_integral() {
    let mut jet = nozzle_pulse();
    jet.direction = Vec3::new(0., 0.2, 1.).normalize();
    let mut flow = Airflow::default();
    flow.add(Source::Inlet(jet));
    let mut stroke = Vec3::ZERO;
    for k in 0..256 {
        let time = jet.start + (k as f32 + 0.5) * jet.duration / 256.;
        stroke += flow.velocity(jet.center + 0.05 * jet.direction, time) * (jet.duration / 256.);
    }
    let expected = 0.5 * jet.speed * jet.duration * jet.direction;
    assert!((stroke - expected).length() < 1e-4);
}

#[test]
#[should_panic]
fn invalid_inlet_lip_is_rejected() {
    let mut jet = nozzle_pulse();
    jet.lip_width = 0.;
    Airflow::default().add(Source::Inlet(jet));
}
