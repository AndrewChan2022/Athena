use athena_impulse::{
    DVec3, HZ,
    elastic::SoftBody,
    film::SoapFilm,
    fracture::{Breakable, Fragment, split_block, split_frustum},
};

fn volume(parts: &[Fragment]) -> f64 {
    let mut total = 0.;
    for piece in parts {
        let mut sum = 0.;
        for face in &piece.faces {
            for i in 2..face.len() {
                sum += face[0].dot(face[i - 1].cross(face[i])) / 6.;
            }
        }
        assert!(sum > 0.);
        total += sum;
    }
    total
}

#[test]
fn cuts_preserve_solid_volume() {
    let block = split_block(DVec3::new(1., 0.2, 0.4), 5);
    assert_eq!(block.len(), 32);
    assert!((volume(&block) - 0.64).abs() < 1e-10);
    let cap = split_frustum(0.3, 0.15, 0.4, 0);
    let chips = split_frustum(0.3, 0.15, 0.4, 5);
    assert!((volume(&chips) - volume(&cap)).abs() < 1e-10);
}

#[test]
fn contact_energy_respects_material_override_and_separation() {
    let steel = Breakable {
        toughness: 8.,
    };
    let shell = Breakable {
        toughness: 200.,
    };
    assert!(steel.fails(1.2, 5.26));
    assert!(!shell.fails(1.2, 5.26));
    assert!(!steel.fails(1.2, -5.26));
    assert!(!steel.fails(1.2, 1.));
}

#[test]
fn spinning_fragments_rest_above_floor() {
    let mut chips = split_block(DVec3::splat(0.25), 3);
    for chip in &mut chips {
        chip.center.z += 1.;
        chip.spin = DVec3::new(3., 5., 8.);
        for _ in 0..HZ * 3 {
            chip.step(DVec3::splat(10.), 0.5);
            for &v in chip.faces.iter().flatten() {
                assert!((chip.center + chip.rotation * v).z >= -1e-9);
            }
        }
        assert!(chip.velocity.length() < 0.03);
        assert!(chip.spin.length() < 0.002);
    }
}

#[test]
fn incompressible_tetrahedron_recovers_after_impact() {
    let mut soft = SoftBody::default();
    for p in [DVec3::ZERO, DVec3::X, DVec3::Y] {
        soft.add_point(p, 0.);
    }
    soft.add_point(DVec3::Z, 1.);
    soft.volume([0, 1, 2, 3], 0.);
    soft.velocity[3] = DVec3::new(1., 2., -45.);
    for _ in 0..120 {
        soft.step(0.);
        assert!((soft.points[3].z - 1.).abs() < 1e-9);
    }
    assert!(soft.points[3].x > 0.1);
}

#[test]
fn strand_bends_without_losing_length() {
    let mut rod = SoftBody::rod(DVec3::new(-1., 0., 2.), DVec3::new(1., 0., 2.), 20, 0.00001);
    rod.pin(10, DVec3::Z * 2.);
    rod.set_strand_radius(0.06);
    for _ in 0..HZ {
        rod.step(0.);
    }
    assert!(rod.points[0].z < 1.7);
    assert_eq!(rod.points[10], DVec3::Z * 2.);
    for segment in rod.points.windows(2) {
        assert!((segment[0].distance(segment[1]) - 0.1).abs() < 0.004);
    }
}

#[test]
fn film_tension_restores_shape_and_conserves_volume() {
    let mut f = SoapFilm {
        radius: 0.45,
        strain: 0.18,
        rate: 0.,
        effective_mass: 0.008,
        tension: 0.032,
    };
    f.step();
    assert!(f.rate < 0.);
    for _ in 0..HZ * 6 {
        f.step();
        let (r, h) = f.axes();
        assert!((r * r * h - f.radius.powi(3)).abs() < 1e-12);
    }
    assert!(f.strain.abs() < 0.002);
}
