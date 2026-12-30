//! Headless validation examples. The replay consumes recorded vertices only.
#[path = "../../benchmarks/beam.rs"]
mod beam;
mod record;

use beam::Beam;
use athena_impulse::{
    DVec3,
    fem::{Boundary, Elastic, Element, Model, State},
    math::Tolerance,
    xpbd::{Cloth, Fabric, Obstacle, SoftBody, Step},
};
use record::Scene;

fn drape() -> Scene {
    let mut cloth = Cloth::grid(
        DVec3::new(-0.6, -0.6, 1.0),
        1.2 * DVec3::X,
        1.2 * DVec3::Y,
        [20, 20],
        Fabric::default(),
    );
    let mut scene = Scene::new("Cloth", "XPBD", "441 vertices · 800 triangles", 1.0, 0.0);
    scene.triangles = cloth.triangles;
    let center = DVec3::Z * 0.42;
    scene.sphere = Some((center, 0.30));
    let obstacles = [
        Obstacle::Floor(0.0),
        Obstacle::Sphere {
            center,
            radius: 0.3,
        },
    ];
    let step = Step {
        iterations: 15,
        thickness: 0.008,
        ..Step::default()
    };
    for tick in 0..=240 {
        if tick % 4 == 0 {
            scene.record(&cloth.body.points);
        }
        cloth.body.advance(step, &obstacles);
    }
    scene
}

fn rod() -> Scene {
    let mut body = SoftBody::elastic_rod(
        DVec3::new(-0.55, 0.0, 1.15),
        DVec3::new(0.55, 0.0, 1.15),
        28,
        0.012,
        600.0,
        4.0e7,
    );
    body.pin(0, body.points[0]);
    body.pin(1, body.points[1]);
    body.set_contact_radius(0.012);
    let mut scene = Scene::new("Rod", "XPBD", "28 segments · clamped left end", 1.5, 0.0);
    for tick in 0..=360 {
        if tick % 4 == 0 {
            scene.record(&body.points);
        }
        body.step(0.0);
    }
    scene
}

fn cube() -> Vec<DVec3> {
    vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ]
}

fn soft() -> Scene {
    let mut points = cube();
    for p in &mut points {
        *p = (*p - DVec3::splat(0.5)) * 0.5 + DVec3::Z * 1.1;
    }
    let cells = [[1, 2], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]].map(|[i, j]| [0, i, j, 6]);
    let mut body = SoftBody::tetrahedra(&points, &cells, 100.0, 0.001, 0.00001);
    let mut scene = Scene::new("Soft block", "XPBD", "Six tetrahedra · floor impact", 1.0, 0.0);
    scene.hex_surface(&[Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])]);
    for tick in 0..=240 {
        if tick % 4 == 0 {
            scene.record(&body.points);
        }
        body.step(0.0);
    }
    scene
}

fn cantilever() -> Scene {
    let case = Beam::new(4);
    let solution = case.solve();
    let tip = case.tip(&solution.displacement);
    println!(
        "beam static tip={tip:.9} m reference={:.9} m relative error={:.5}",
        case.reference,
        (tip / case.reference - 1.0).abs()
    );
    let mut scene = Scene::new(
        "Beam",
        "Hex8 · backward Euler",
        "640 elements · 1 N tip load · displacement ×20",
        1.5,
        20.0,
    );
    scene.hex_surface(case.model.cells());
    let mut state = State::rest(&case.model);
    let mut peak = 0.0f64;
    for tick in 0..=180 {
        if tick % 3 == 0 {
            scene.record_deformed(&case.model, &state.displacement);
        }
        if tick < 180 {
            case.model
                .step_implicit(&mut state, &case.loads, &case.support, 1.0 / 120.0, Tolerance::default())
                .unwrap();
            peak = peak.max(case.tip(&state.displacement));
        }
    }
    println!("beam dynamic peak tip={peak:.9} m");
    assert!(peak > tip && peak < 2.1 * tip);
    scene
}

fn compression() -> Scene {
    let material = Elastic {
        young: 1e6,
        poisson: 0.25,
        density: 1000.0,
    };
    let model = Model::new(cube(), vec![Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])], material).unwrap();
    let mut scene =
        Scene::new("Compression", "Hex8 · static", "0.1% axial strain · displacement ×100", 0.0, 100.0);
    scene.hex_surface(model.cells());
    for increment in 0..=40 {
        let mut bc = Vec::new();
        for (node, p) in model.nodes().iter().enumerate() {
            for axis in 0..3 {
                if p[axis] == 0.0 {
                    bc.push(Boundary {
                        node,
                        axis,
                        value: 0.0,
                    });
                }
            }
            if p.z > 0.0 {
                bc.push(Boundary {
                    node,
                    axis: 2,
                    value: -0.001 * increment as f64 / 40.0,
                });
            }
        }
        let result = model.solve_static(&[DVec3::ZERO; 8], &bc, Tolerance::default()).unwrap();
        scene.record_deformed(&model, &result.displacement);
        if increment == 40 {
            let force: f64 = result.reactions[4..].iter().map(|f| f.z).sum();
            println!("compression top reaction={force:.6} N");
        }
    }
    scene
}

fn main() -> std::io::Result<()> {
    let experiments = [drape(), rod(), soft(), cantilever(), compression()];
    record::save(&experiments)
}
