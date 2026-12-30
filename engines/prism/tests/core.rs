use glam::{DMat4, DVec2, DVec3};
use athena_prism::animation::{Key, Track};
use athena_prism::{
    Camera, Material, Scene, View,
    geometry::{
        hex::{self, Attribute, Volume},
        solids,
    },
};

#[test]
fn cell_topology_and_section() {
    let volume = hex::beam(2, 1, 1, 0.);
    assert_eq!(volume.min_corner(&volume.cells[0]), 1.);
    let (_, skin) = volume
        .skin(Attribute::Corner, |_| {
            true
        })
        .unwrap();
    assert_eq!(skin.vertices().len(), 10 * 6);
    let (_, half) = volume
        .skin(Attribute::Corner, |c| {
            c.id == 2
        })
        .unwrap();
    assert_eq!(half.vertices().len(), 6 * 6);
    assert!(half.vertices().iter().all(|v| {
        v.element == 2
    }));
    assert!(Volume::read(b"bad input").is_err());
}

#[test]
fn hierarchy_snapshot_and_pick_at_large_coordinates() {
    let mut scene = Scene::default();
    let m = scene.add_mesh(solids::sphere(1.));
    let paint = Material::paint([180; 3]);
    let base = scene.add("assembly", None, None, DMat4::from_translation(DVec3::splat(1e9)), paint);
    let ball = scene.add("contact", Some(m), Some(base), DMat4::IDENTITY, paint);
    let old = scene.clone();
    let mut camera = Camera::fit(scene.bounds());
    let size = DVec2::new(1024., 720.);
    for perspective in [false, true] {
        camera.perspective = perspective;
        let view = View::new(camera);
        let hit = scene.pick(&view, size * 0.5, size, false).unwrap();
        assert_eq!(hit.object, ball);
        assert!(camera.project(hit.position, size).distance(size * 0.5) < 0.01);
        let box_select = [DVec2::ZERO, DVec2::X * size.x, size, DVec2::Y * size.y];
        assert_eq!(scene.lasso(&view, &box_select, size).len(), 1);
    }
    let mut v = scene.meshes()[0].vertices()[0];
    v.value = 42.;
    scene.mesh_mut(m).patch(0, &[v]).unwrap();
    assert_eq!(old.meshes()[0].vertices()[0].value, 0.);
    scene.node_mut(base).visible = false;
    assert!(scene.draws().is_empty());
    assert_eq!(old.draws().len(), 1);
}

#[test]
fn reversible_sampling() {
    let key = |seconds| Key {
        seconds,
        translation: DVec3::X * seconds,
        rotation: glam::DQuat::IDENTITY,
    };
    let track = Track::new(vec![key(0.), key(1.)]).unwrap();
    assert_eq!(track.sample(2.).w_axis.x, 1.);
    assert_eq!(track.sample(0.5).w_axis.x, 0.5);
    assert!(Track::new(vec![key(1.), key(1.)]).is_err());
}

#[test]
fn cap_keeps_bore_open() {
    use glam::Vec3;
    use athena_prism::geometry::section;
    let ring = solids::ring(0.5, 1., 0.3);
    let cut = section::clip(&ring, Vec3::Z, 0.0123).unwrap();
    let cap = cut.cap.unwrap();
    let mut area = 0.;
    for tri in cap.vertices().as_chunks::<3>().0 {
        let [a, b, c] = [0, 1, 2].map(|i| {
            Vec3::from(tri[i].position)
        });
        area += (b - a).cross(c - a).length() * 0.5;
    }
    assert!((area - 0.75 * std::f32::consts::PI).abs() < 0.005);
}

#[test]
fn invalid_patch_batch_is_atomic() {
    let mut mesh = solids::sphere(1.);
    let mut changed = mesh.vertices()[0];
    changed.value = 7.;
    let mut invalid = changed;
    invalid.value = f32::NAN;
    let count = mesh.vertices().len();
    assert!(mesh.patch_many(&[(0, &[changed]), (3, &[invalid])]).is_err());
    assert!(mesh.patch_many(&[(0, &[changed]), (count, &[changed])]).is_err());
    assert_eq!(mesh.vertices()[0].value, 0.);
    mesh.patch_many(&[(0, &[changed]), (1, &[changed])]).unwrap();
    assert_eq!(mesh.vertices()[1].value, 7.);
}

#[test]
fn pick_through_ghost_returns_solver_ids() {
    let volume = hex::beam(1, 1, 1, 0.);
    let (origin, mesh) = volume
        .skin(Attribute::Corner, |_| {
            true
        })
        .unwrap();
    let mut scene = Scene::default();
    let m = scene.add_mesh(mesh);
    let paint = Material::paint([140; 3]);
    let id = scene.add("cell", Some(m), None, DMat4::from_translation(origin), paint);
    let glass = Material {
        opacity: 0.25,
        ..paint
    };
    let ghost = scene.add("ghost", Some(m), None, DMat4::from_scale(DVec3::splat(1.5)), glass);
    let mut view = View::new(Camera::fit(scene.bounds()));
    let size = DVec2::splat(512.);
    let hit = scene.pick(&view, size * 0.5, size, false).unwrap();
    assert_eq!(hit.object, id);
    assert_eq!(hit.element, 1);
    assert!(hit.nearest_point > 0);
    assert_eq!(scene.pick(&view, size * 0.5, size, true).unwrap().object, ghost);
    view.mode = athena_prism::Mode::Scalar;
    view.field.threshold = 0.9;
    assert!(scene.pick(&view, size * 0.5, size, false).is_none());
}
