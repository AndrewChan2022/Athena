//! Freely suspended tile. Both tile and striker take part in the integration.
use athena_impulse::{
    DVec3,
    fracture::cohesive::{Cohesion, Lattice, Particle},
};

pub const STRIKER: usize = 0;
pub const DT: f64 = 0.00005;
pub const STEPS: usize = 800;

pub fn tile(speed: f64) -> Lattice {
    // Set the free flight to 3 ms for comparable contact durations across speeds.
    let spacing = 0.026;
    let radius = 0.075;
    let offset = DVec3::new(0.01, 0.0, 0.012);
    let reach: f64 = radius + spacing * 0.46;
    let gap = (reach * reach - offset.length_squared()).sqrt();
    let mut points = vec![Particle {
        position: offset - DVec3::Y * (spacing + gap + 0.003 * speed),
        velocity: speed * DVec3::Y,
        mass: 1.2,
        radius,
    }];
    for z in -7..=7 {
        for y in -1..=0 {
            for x in -11..=11 {
                points.push(Particle {
                    position: spacing * DVec3::new(x as f64, y as f64, z as f64),
                    velocity: DVec3::ZERO,
                    mass: 0.016,
                    radius: spacing * 0.46,
                });
            }
        }
    }
    let law = Cohesion {
        stiffness: 9600.0,
        contact_stiffness: 180000.0,
        onset: 0.009,
        failure: 0.025,
    };
    Lattice::new(points, spacing * 1.75, law).unwrap()
}
