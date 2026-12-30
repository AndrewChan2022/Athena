use athena_impulse::{
    DVec3,
    coupling::surface::{Error, Interface},
    fluid::{Marker, Pressure, Sph, Tank},
    xpbd::{Cloth, Fabric, SoftBody, Step},
};

fn scenario() -> (Sph, SoftBody) {
    let mut liquid =
        Sph::new(Tank::new(DVec3::splat(-1.0), DVec3::ONE), 0.1, 1000.0, Pressure::default());
    liquid.particles.push(Marker::new(DVec3::new(0.25, 0.25, 0.04), -DVec3::Z));
    let mut solid = SoftBody::default();
    for p in [DVec3::ZERO, DVec3::X, DVec3::Y] {
        solid.add_point(p, 1.0);
    }
    (liquid, solid)
}

#[test]
fn barycentric_reaction_matches_effective_mass_and_conserves_momentum() {
    let (mut liquid, mut body) = scenario();
    let mut contact = Interface::new(0.05, 0.0, 1).unwrap();
    let r = contact.exchange(&mut liquid, &mut body, &[[0, 1, 2]]).unwrap();
    let expected = 1.0 / (1.0 + 0.5 * 0.5 + 2.0 * 0.25 * 0.25);
    assert!((r.fluid_impulse.z - expected).abs() < 1e-12);
    assert!((r.fluid_impulse + r.solid_impulse).length() < 1e-12);
    assert_eq!(r.support_impulse, DVec3::ZERO);
    assert!((body.velocity[0].z + 0.5 * expected).abs() < 1e-12);
    let center = 0.5 * body.points[0] + 0.25 * (body.points[1] + body.points[2]);
    assert!((liquid.particles[0].position.z - center.z - 0.05).abs() < 1e-12);
    let mut l =
        liquid.particles[0].position.cross(liquid.particles[0].velocity) * liquid.particle_mass();
    for (p, v) in body.points.iter().zip(body.velocity) {
        l += p.cross(v);
    }
    assert!(l.distance(DVec3::new(-0.25, 0.25, 0.0)) < 1e-12);
}

#[test]
fn friction_is_capped_and_supports_receive_reaction_on_both_sides() {
    for sign in [-1.0, 1.0] {
        let (mut liquid, mut body) = scenario();
        for i in 0..3 {
            body.pin(i, body.points[i]);
        }
        liquid.particles[0].position.z *= sign;
        liquid.particles[0].velocity = DVec3::new(2.0, 0.0, -sign);
        let mut contact = Interface::new(0.05, 0.4, 1).unwrap();
        let r = contact.exchange(&mut liquid, &mut body, &[[0, 1, 2]]).unwrap();
        assert!(r.fluid_impulse.distance(DVec3::new(-0.4, 0.0, sign)) < 1e-12);
        assert_eq!(r.solid_impulse, DVec3::ZERO);
        assert!((r.support_impulse + r.fluid_impulse).length() < 1e-12);
        assert!(body.velocity.iter().all(|v| *v == DVec3::ZERO));
    }
}

#[test]
fn invalid_faces_rejected_and_separating_edges_do_not_gain_speed() {
    let (mut fluid, mut body) = scenario();
    let mut coupling = Interface::new(0.05, 0.0, 1).unwrap();
    for face in [[0, 0, 1], [0, 1, 3]] {
        assert!(matches!(coupling.exchange(&mut fluid, &mut body, &[face]), Err(Error::InvalidSurface)));
    }
    fluid.particles[0].position = DVec3::new(0.2, -0.02, 0.0);
    fluid.particles[0].velocity = -DVec3::Y;
    let r = coupling.exchange(&mut fluid, &mut body, &[[0, 1, 2]]).unwrap();
    assert_eq!(r.contacts, 1);
    assert_eq!(r.fluid_impulse, DVec3::ZERO);
}

#[test]
fn water_load_bends_cloth_and_changes_the_fluid_velocity() {
    let (mut fluid, _) = scenario();
    let mut cloth = Cloth::grid(
        DVec3::new(-0.3, -0.3, 0.0),
        0.6 * DVec3::X,
        0.6 * DVec3::Y,
        [4, 4],
        Fabric {
            density: 8.0,
            ..Fabric::default()
        },
    );
    for i in 0..25 {
        if i % 5 == 0 || i % 5 == 4 {
            cloth.body.pin(i, cloth.body.points[i]);
        }
    }
    fluid.particles[0].position = DVec3::Z * 0.065;
    let mut coupling = Interface::new(0.05, 0.0, 2).unwrap();
    let step = Step {
        gravity: DVec3::ZERO,
        dt: 0.001,
        retention: 1.0,
        ..Step::default()
    };
    let mut total = DVec3::ZERO;
    for _ in 0..32 {
        let r = coupling.step_cloth(&mut fluid, &mut cloth, step, &[]).unwrap();
        total += r.fluid_impulse;
        assert!((r.fluid_impulse + r.solid_impulse + r.support_impulse).length() < 1e-12);
    }
    assert!(total.z > 0.0 && fluid.particles[0].velocity.z > -1.0);
    assert!(cloth.body.points[12].z < -0.001);
    assert!(fluid.particles[0].position.z > cloth.body.points[12].z);
}
