//! Shared fixture for numerical validation and rendered playback.
use athena_impulse::{
    DVec3,
    coupling::surface::Interface,
    fluid::{Pressure, Sph, Tank},
    xpbd::{Cloth, Fabric, Step},
};

pub fn sheet() -> Cloth {
    let mut cloth = Cloth::grid(
        DVec3::new(0.24, 0.24, 0.48),
        0.72 * DVec3::X,
        0.72 * DVec3::Y,
        [12, 12],
        Fabric {
            density: 14.0,
            stretch: 0.00003,
            shear: 0.00005,
            bend: 500.0,
        },
    );
    for i in 0..cloth.body.points.len() {
        if i % 13 == 0 || i % 13 == 12 || !(13..156).contains(&i) {
            cloth.body.pin(i, cloth.body.points[i]);
        }
    }
    cloth
}

pub fn setup(refinement: usize) -> (Sph, Interface, Step) {
    assert!(refinement > 0);
    let mut fluid =
        Sph::new(Tank::new(DVec3::ZERO, DVec3::splat(1.2)), 0.04, 1000.0, Pressure::default());
    fluid.particles = Tank::new(DVec3::new(0.46, 0.46, 0.62), DVec3::new(0.74, 0.74, 0.78)).block(0.04);
    for p in &mut fluid.particles {
        p.velocity = -1.2 * DVec3::Z;
    }
    let step = Step {
        dt: 0.001 / refinement as f64,
        retention: 0.993_f64.powf(1.0 / refinement as f64),
        iterations: 12,
        ..Step::default()
    };
    let surface = Interface::new(0.022, 0.08, 3).unwrap();
    (fluid, surface, step)
}
