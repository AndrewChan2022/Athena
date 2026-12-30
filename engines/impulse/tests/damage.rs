use athena_impulse::{
    DVec3,
    fem::{Boundary, DamageModel, Elastic, Element, Model, Newton},
    fracture::{cohesive::Bond, damage::Law, surface::Surface},
    mpm,
};

fn law() -> Law {
    Law {
        onset: 0.01,
        failure: 0.04,
        residual: 0.01,
    }
}

#[test]
fn finite_elements_commit_only_converged_damage() {
    let nodes = vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ];
    for tet in [false, true] {
        let mut coords = nodes.clone();
        let cell = if tet {
            coords = vec![DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z];
            Element::Tet4([0, 1, 2, 3])
        } else {
            Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])
        };
        let model = Model::new(
            coords.clone(),
            vec![cell],
            Elastic {
                young: 1e5,
                poisson: 0.25,
                density: 1000.0,
            },
        )
        .unwrap();
        let mut damaged = DamageModel::new(&model, law()).unwrap();
        let zero = vec![DVec3::ZERO; coords.len()];
        let mut bc: Vec<_> = (0..coords.len()).flat_map(Boundary::fixed).collect();
        for boundary in &mut bc {
            if boundary.axis == 0 {
                boundary.value = 0.02 * coords[boundary.node].x;
            }
        }
        let options = Newton::default();
        assert!(damaged.solve(&zero, &bc, &zero, options, 1).is_err());
        assert!(damaged.history().iter().all(|h| h.damage == 0.0));
        let result = damaged.solve(&zero, &bc, &zero, options, 4).unwrap();
        let virgin = model.finite_state(&result.displacement).unwrap();
        let ratio = result.state.energy / virgin.energy;
        assert!((ratio - 0.34).abs() < 1e-9);
        let history = damaged.history().to_vec();
        assert!(history.iter().all(|h| h.released > 0.0));
        for boundary in &mut bc {
            boundary.value = 0.0;
        }
        damaged.solve(&zero, &bc, &zero, options, 4).unwrap();
        assert_eq!(history, damaged.history());
    }
}

#[test]
fn mpm_damage_weakens_stress_and_preserves_mass() {
    let material = mpm::Material {
        density: 1000.0,
        young: 20000.0,
        poisson: 0.25,
        law: mpm::Law::Rubber,
    };
    let mut p =
        mpm::Point::new(DVec3::ZERO, DVec3::ZERO, 0.001, material).unwrap().with_damage(law()).unwrap();
    p.affine.x_axis.x = 20.0;
    let mut solver = mpm::Solver::new(0.1).unwrap();
    solver.step(std::slice::from_mut(&mut p), 0.001, DVec3::ZERO, None).unwrap();
    let history = p.damage();
    let stress = material.update(p.state().elastic, 1.0).unwrap().stress;
    assert!(history.damage > 0.5 && history.released > 0.0);
    assert!((p.state().stress.x_axis.x / stress.x_axis.x - (1.0 - history.damage)).abs() < 1e-10);
    assert_eq!(p.mass(), 1.0);
    assert!(solver.step(std::slice::from_mut(&mut p), 1.0, DVec3::ZERO, None).is_err());
    assert_eq!(history, p.damage());
}

#[test]
fn fractured_plane_shares_vertices_with_opposite_winding() {
    let mut positions = Vec::new();
    let mut bonds = Vec::new();
    for i in 0..36 {
        let cell = [i % 4, (i / 4) % 3, i / 12];
        let mut x = DVec3::from_array(cell.map(|v| v as f64));
        if cell[0] >= 2 {
            x.x += 0.25;
        }
        positions.push(x);
        for (axis, offset) in [1, 4, 12].into_iter().enumerate() {
            if cell[axis] > 0 {
                let failed = axis == 0 && cell[0] == 2;
                bonds.push(Bond {
                    ends: [i - offset, i],
                    rest: 1.0,
                    damage: if failed {
                        1.0
                    } else {
                        0.0
                    },
                    dissipated: 0.0,
                });
            }
        }
    }
    let surface = Surface::reconstruct([4, 3, 3], 1.0, &positions, &bonds).unwrap();
    assert_eq!(surface.vertices.len(), 32);
    assert_eq!(surface.triangles.len(), 36);
    for triangle in surface.triangles {
        let [a, b, c] = triangle.map(|i| surface.vertices[i]);
        let n = (b - a).cross(c - a);
        assert_eq!(n.length(), 1.0);
        assert!((a.x == 1.5 && n.x > 0.0) || (a.x == 1.75 && n.x < 0.0));
    }
}

#[test]
fn released_hex_lateral_faces_remain_in_equilibrium() {
    let nodes = vec![
        DVec3::ZERO,
        DVec3::X,
        DVec3::X + DVec3::Y,
        DVec3::Y,
        DVec3::Z,
        DVec3::X + DVec3::Z,
        DVec3::ONE,
        DVec3::Y + DVec3::Z,
    ];
    let model = Model::new(
        nodes,
        vec![Element::Hex8([0, 1, 2, 3, 4, 5, 6, 7])],
        Elastic {
            young: 1e5,
            poisson: 0.25,
            density: 1000.0,
        },
    )
    .unwrap();
    let mut solver = DamageModel::new(&model, law()).unwrap();
    let mut bc = Vec::new();
    for (i, x) in model.nodes().iter().enumerate() {
        for axis in 0..3 {
            if axis == 0 || x[axis] == 0.0 {
                bc.push(Boundary {
                    node: i,
                    axis,
                    value: 0.02 * x[axis],
                });
            }
        }
    }
    let mut options = Newton::default();
    options.equilibrium.absolute = 1e-7;
    let result = solver.solve(&[DVec3::ZERO; 8], &bc, &[DVec3::ZERO; 8], options, 8).unwrap();
    assert!(result.displacement[6].y < 0.0 && result.displacement[6].z < 0.0);
    assert!(result.state.internal[6].y.abs() < 1e-7);
    assert!(solver.history().iter().all(|q| q.damage > 0.6));
    assert!(result.reactions.into_iter().sum::<DVec3>().length() < 1e-6);
}
