use super::{Sample, hammer, motion, shell};
use crate::offline::bridge::Stage;
use crate::shots::{CONTACT, HEAD, Shot};
use glam::{DMat4, DVec3, Vec3};
use std::collections::BTreeMap;

fn closed(triangles: impl Iterator<Item = [DVec3; 3]>) -> f64 {
    let mut edges = BTreeMap::new();
    let mut volume = 0.;
    for tri in triangles {
        let [p, q, r] = tri;
        volume += p.dot(q.cross(r)) / 6.;
        let [a, b, c] = tri.map(|v| {
            (v * 1e7).round().as_i64vec3().to_array()
        });
        for (u, v) in [(a, b), (b, c), (c, a)] {
            assert_ne!(u, v);
            assert!(edges.insert((u, v), true).is_none(), "duplicate edge {u:?} {v:?}");
        }
    }
    for &(u, v) in edges.keys() {
        assert!(edges.contains_key(&(v, u)), "open edge {u:?} {v:?}");
    }
    assert!(volume > 0.);
    volume
}

#[test]
fn forged_profile_has_closed_shards_and_preserves_volume() {
    let shards = hammer::fracture();
    let mut expected = 0.;
    let mut volume = 0.;
    let mut count = 0;
    for pair in hammer::PROFILE.windows(2) {
        let (a, r) = pair[0];
        let (b, s) = pair[1];
        expected += 80. * (std::f64::consts::TAU / 80.).sin() * (b - a) * (r * r + r * s + s * s) / 6.;
    }
    for part in &shards {
        count += part.facets.len();
        volume += closed(part.facets.iter().map(|face| {
            face.vertices
        }));
    }
    eprintln!(
        "{} shards, {count} facets, {volume} total, error {}",
        shards.len(),
        (volume - expected).abs()
    );
    assert!((volume - expected).abs() < 1e-10);
}

#[test]
fn shell_halves_close_and_share_the_same_jagged_lip() {
    let mut lips = Vec::new();
    for upper in [true, false] {
        let parts = shell::geometry(upper);
        let volume = closed(parts.iter().flat_map(|part| {
            part.vertices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|tri| {
                    tri.map(|v| {
                        Vec3::from(v.position).as_dvec3()
                    })
                })
        }));
        assert!((0.007..0.014).contains(&volume));
        let mut lip = parts[2].vertices.iter().map(|v| {
            v.position.map(f32::to_bits)
        }).collect::<Vec<_>>();
        lip.sort();
        lips.push(lip);
    }
    assert_eq!(lips[0], lips[1]);
}

#[test]
fn motion_is_rigid_and_seekable() {
    let shards = hammer::fracture();
    let tracks = motion::solve(&shards);
    let mut lowest = f64::INFINITY;
    let mut floor = f64::INFINITY;
    let mut highest = 0_f64;
    for (track, part) in tracks.iter().zip(shards) {
        assert!(track.at(0.).abs_diff_eq(DMat4::from_translation(HEAD), 1e-12));
        let before = track.at(0.077);
        for i in 0..=162 {
            let transform = track.at(i as f64 * 0.01);
            assert!((transform.determinant() - 1.).abs() < 1e-10);
            let center = transform.transform_point3(part.center);
            lowest = lowest.min(center.z);
            for face in &part.facets {
                for p in face.vertices {
                    floor = floor.min(transform.transform_point3(p).z);
                }
            }
            highest = highest.max(center.length());
        }
        assert_eq!(before, track.at(0.077));
    }
    eprintln!("min center z={lowest} max distance={highest} floor={floor}");
    assert!(floor >= -1e-10);
    assert!(lowest >= 0. && highest < 10.);
}

#[test]
fn cuts_appear_only_after_the_impact_key() {
    let mut stage = Stage::studio(2, false);
    stage.install_fracture();
    let mut shot = Shot::new(2);
    for t in [CONTACT - 0.01, CONTACT, CONTACT + 0.01] {
        let sample = Sample::capture(&mut shot, t, &[]).unwrap();
        let (scene, _) = stage.publish(&sample).unwrap();
        let mut cuts = 0;
        for draw in scene.draws() {
            let name = &scene.node(draw.id).name;
            assert_ne!(name, "fracture");
            if name == "torn metal" {
                cuts += 1;
            }
        }
        if t > CONTACT {
            assert_eq!(cuts, 59);
        } else {
            assert_eq!(cuts, 0);
        }
    }
}

#[test]
fn shell_rests_on_the_floor_after_opening() {
    let mut stage = Stage::studio(7, false);
    stage.install_fracture();
    let mut shot = Shot::new(7);
    for i in 0..=30 {
        let seconds = i as f32 * 0.1;
        let sample = Sample::capture(&mut shot, seconds, &[]).unwrap();
        let (scene, _) = stage.publish(&sample).unwrap();
        let mut shells = 0;
        for draw in scene.draws() {
            let name = &scene.node(draw.id).name;
            assert_ne!(name, "fracture");
            if name != "shell exterior" {
                continue;
            }
            shells += 1;
            let mut height = f64::INFINITY;
            for v in scene.meshes()[draw.mesh.index()].vertices() {
                let p = Vec3::from(v.position).as_dvec3();
                height = height.min(draw.transform.transform_point3(p).z);
            }
            assert!(height >= -1e-6);
            if seconds >= 2.4 {
                assert!(height.abs() < 1e-6);
            }
        }
        assert_eq!(shells, 2);
    }
}
