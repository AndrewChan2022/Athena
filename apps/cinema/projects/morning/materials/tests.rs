use super::{Board, Finish, Library, Production, primitive, assets, bundled};
use crate::offline::{Stage, bridge::Role, cache::Sample};
use anyhow::Result;
use glam::Vec4;
use athena_prism::{Material, NodeId, geometry::solids, raytracing::path::Bsdf};

#[test]
fn board_binds_five_finishes_and_preserves_geometry() -> Result<()> {
    let board = Board::new(&bundled())?;
    let mut sample = board.sample(7.1, None)?;
    let before = sample.sample.scene.draws();
    let mut mapped = std::collections::BTreeSet::new();
    let mut unique = std::collections::BTreeSet::new();
    for draw in &before {
        if let Some(finish) = board.finishes.get(&draw.id) {
            unique.insert(*finish);
            mapped.insert(draw.id);
        }
        if let Some(uv) = board.coordinates.get(&draw.id) {
            assert_eq!(uv.len(), sample.sample.scene.meshes()[draw.mesh.index()].vertices().len());
        }
    }
    assert_eq!(unique.len(), 5);
    assert_eq!(mapped.len(), 6);
    assert_eq!(board.coordinates.len(), 1);
    let production = Production::Materials(Box::new(board));
    Library {
        mapped,
    }.apply(&production, &mut sample);
    assert_eq!(sample.sample.lighting.materials.len(), 6);
    let after = sample.sample.scene.draws();
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(after) {
        assert_eq!(a.mesh, b.mesh);
        assert_eq!(a.transform, b.transform);
        assert_eq!(a.material.color, b.material.color);
    }
    Ok(())
}

#[test]
fn wax_and_metal_are_distinct_from_light_sources() {
    let paint = Material::paint([246, 221, 181]);
    let (_, solid) = Finish::Wax.surface(paint, true);
    assert!(matches!(solid, Bsdf::Subsurface { scattering, .. } if scattering > 0.));
    let (paint, metal) = Finish::Metal.surface(paint, true);
    assert_eq!(paint.metallic, 1.);
    assert!(matches!(metal, Bsdf::Layered { anisotropy, .. } if anisotropy > 0.));
    for tag in [crate::scene::FILM, crate::scene::GLOW] {
        assert_eq!(primitive(Vec4::new(0., 0., 0., tag), 1), None);
    }
}

#[test]
fn live_candle_keeps_its_material_roles_across_extinction() -> Result<()> {
    let mut shot = crate::shots::Shot::new(6);
    let mut stage = Stage::studio(6, false);
    stage.install_candle();
    let mut previous = None;
    for seconds in [0.5, 2.75] {
        let sample = Sample::capture(&mut shot, seconds, &[])?;
        let (scene, _) = stage.publish(&sample)?;
        let mut finishes = std::collections::BTreeMap::new();
        for draw in scene.draws() {
            if let Some(Role::Finish(finish)) = stage.bindings.get(&draw.id) {
                finishes.insert(draw.id, *finish);
            }
        }
        for expected in [Finish::Metal, Finish::Ceramic, Finish::Wax] {
            assert!(finishes.values().any(|&value| {
                value == expected
            }));
        }
        if let Some(last) = previous {
            assert_eq!(finishes, last);
        }
        previous = Some(finishes);
    }
    Ok(())
}

#[test]
fn projection_retains_face_corners_and_wraps_longitude() {
    let mesh = solids::sphere_mesh(1., 48);
    let uv = assets::project(&mesh);
    assert_eq!(uv.len(), mesh.vertices().len());
    for triangle in uv.as_chunks::<3>().0 {
        for pair in triangle.windows(2) {
            assert!((pair[1][0] - pair[0][0]).abs() <= 0.8);
        }
    }
}

#[test]
fn missing_texture_reports_its_path() {
    let root = bundled().join("missing");
    let mut atlas = assets::Atlas::new(&root);
    let result = atlas.bind(NodeId(1), Finish::Ceramic, vec![[0., 0.]; 3]);
    assert!(result.unwrap_err().to_string().contains("ceramic-color.png"));
}

#[test]
fn wax_has_one_closed_outward_skin() {
    check_wax_skin(super::candle());
    check_wax_skin(super::pool());
}

fn check_wax_skin(mesh: athena_prism::Mesh) {
    use glam::DVec3;
    let mut edges = std::collections::BTreeMap::new();
    let mut volume = 0.;
    for tri in mesh.vertices().as_chunks::<3>().0 {
        let points = tri.map(|v| {
            DVec3::from_array(v.position.map(f64::from))
        });
        let [a, b, c] = points;
        let face = (b - a).cross(c - a);
        assert!(face.length() > 1e-12);
        volume += a.dot(b.cross(c)) / 6.;
        for i in 0..3 {
            let x = tri[i].position.map(f32::to_bits);
            let y = tri[(i + 1) % 3].position.map(f32::to_bits);
            assert!(edges.insert((x, y), ()).is_none());
        }
    }
    for &(a, b) in edges.keys() {
        assert!(edges.contains_key(&(b, a)));
    }
    assert!((0.6..0.8).contains(&volume));
}
