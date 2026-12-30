use athena_impulse::{
    DVec3,
    xpbd::{Cloth, Fabric, Obstacle, SoftBody, Step},
};

#[test]
fn cloth_drapes_without_crossing_floor_or_sphere() {
    let mut cloth = Cloth::grid(
        DVec3::new(-0.6, -0.6, 1.0),
        DVec3::X * 1.2,
        DVec3::Y * 1.2,
        [12, 12],
        Fabric::default(),
    );
    let center = DVec3::Z * 0.42;
    let obstacles = [
        Obstacle::Floor(0.0),
        Obstacle::Sphere {
            center,
            radius: 0.3,
        },
    ];
    let step = Step {
        thickness: 0.01,
        iterations: 10,
        ..Step::default()
    };
    for _ in 0..150 {
        cloth.body.advance(step, &obstacles);
    }
    assert_eq!(cloth.triangles.len(), 288);
    for p in &cloth.body.points {
        assert!(p.is_finite() && p.z >= 0.009999 && p.distance(center) >= 0.31 - 1e-9);
    }
    eprintln!("corner {:?} center {:?}", cloth.body.points[0], cloth.body.points[84]);
    assert!(cloth.body.points[0].z < 0.55);
    assert!(cloth.body.points[84].z > 0.70);
}

#[test]
fn shared_tetrahedron_edges_resist_volume_collapse() {
    let points = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z, -DVec3::Z];
    let cells = [[0, 1, 2, 3], [0, 2, 1, 4]];
    let mut body = SoftBody::tetrahedra(&points, &cells, 1.0, 1e-4, 1e-10);
    body.pin(0, DVec3::ZERO);
    body.velocity[3] = -DVec3::Z * 8.0;
    for _ in 0..60 {
        body.advance(
            Step {
                gravity: DVec3::ZERO,
                ..Step::default()
            },
            &[],
        );
    }
    assert_eq!(body.points[0], DVec3::ZERO);
    for cell in cells {
        let [a, b, c, d] = cell.map(|i| body.points[i]);
        assert!(((b - a).dot((c - a).cross(d - a)) - 1.0).abs() < 0.001);
    }
}

#[test]
fn spatial_contact_excludes_direct_neighbors() {
    let mut body = SoftBody::default();
    for x in [0.0, 0.1, 0.1] {
        body.add_point(DVec3::X * x, 1.0);
    }
    body.distance(0, 1, 0.0);
    body.set_contact_radius(0.1);
    body.advance(
        Step {
            gravity: DVec3::ZERO,
            ..Step::default()
        },
        &[],
    );
    assert!((body.points[0].distance(body.points[1]) - 0.1).abs() < 1e-5);
    assert!(body.points[1].distance(body.points[2]) > 0.19999);
}

#[test]
fn bending_stiffness_changes_the_loaded_rod_response() {
    let mut deflections = Vec::new();
    for young in [1e6, 1e8] {
        let mut rod = SoftBody::elastic_rod(DVec3::ZERO, DVec3::X * 0.5, 6, 0.01, 700.0, young);
        rod.pin(0, rod.points[0]);
        rod.pin(1, rod.points[1]);
        for _ in 0..60 {
            rod.advance(
                Step {
                    iterations: 60,
                    ..Step::default()
                },
                &[],
            );
        }
        let deflection = -rod.points[6].z;
        assert!(deflection.is_finite() && deflection > 0.0);
        deflections.push(deflection);
    }
    eprintln!("rod deflections {deflections:?}");
    assert!(deflections[0] > deflections[1] * 1.5);
}
