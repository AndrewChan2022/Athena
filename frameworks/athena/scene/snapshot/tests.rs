use super::*;
use athena_impulse::core::snapshot::Pose;
use athena_prism::geometry::solids;

fn fixture() -> (Bridge, Snapshot) {
    let mut bridge = Bridge::default();
    bridge.add_surface("sheet", Material::paint([38, 150, 120]));
    bridge.add_group("markers", solids::sphere(0.14), Material::metal([244, 166, 66]));
    let skin = Skin {
        points: vec![-DVec3::X, DVec3::X, DVec3::Y, -DVec3::Y],
        faces: vec![[0, 1, 2]],
        values: vec![0.0, 1.0, 0.5, 0.2],
    };
    let sample = Snapshot {
        seconds: 0.0,
        surfaces: vec![skin],
        instances: vec![vec![Pose::at(DVec3::Z * 0.3)]],
    };
    (bridge, sample)
}

#[test]
fn topology_and_visibility_reuse_the_same_scene_slots() {
    let (mut bridge, mut frame) = fixture();
    bridge.publish(&frame).unwrap();
    let first = bridge.scene().draws()[0].id;
    let mesh = &bridge.scene().meshes()[0];
    assert_eq!(mesh.vertices()[1].point, 2);
    assert_eq!(mesh.vertices()[1].value, 1.0);
    assert_eq!(mesh.vertices()[1].normal, [0.0, 0.0, 1.0]);
    frame.surfaces[0].faces.push([1, 0, 3]);
    frame.instances[0].push(Pose::at(DVec3::X));
    bridge.publish(&frame).unwrap();
    assert_eq!(bridge.scene().meshes()[0].vertices().len(), 6);
    assert_eq!(bridge.scene().draws().len(), 3);
    frame.surfaces[0].points[1].z = 0.2;
    bridge.publish(&frame).unwrap();
    assert_eq!(bridge.scene().meshes()[0].vertices()[1].position[2], 0.2);
    let empty = Snapshot {
        surfaces: vec![Skin::default()],
        instances: vec![Vec::new()],
        ..Snapshot::default()
    };
    bridge.publish(&empty).unwrap();
    assert!(bridge.scene().draws().is_empty());
    bridge.publish(&frame).unwrap();
    assert_eq!(bridge.scene().draws()[0].id, first);
    assert_eq!(bridge.scene().meshes().len(), 2);
}

#[test]
fn malformed_frames_are_rejected_before_scene_edits() {
    let (mut bridge, mut frame) = fixture();
    bridge.publish(&frame).unwrap();
    let old = bridge.scene().revision();
    frame.surfaces[0].points[1].z = 10.0;
    frame.instances[0][0].center.x = f64::NAN;
    assert!(bridge.publish(&frame).is_err());
    frame.instances[0].clear();
    frame.surfaces[0].faces[0][2] = 99;
    assert!(bridge.publish(&frame).is_err());
    assert!(bridge.publish(&Snapshot::default()).is_err());
    assert_eq!(bridge.scene().revision(), old);
}

#[test]
#[ignore = "requires a native GPU"]
fn native_prism_refreshes_deformation_and_replaced_topology() {
    use athena_prism::{Camera, Renderer, View, Viewport, capture::Headless};
    let gpu = pollster::block_on(Headless::open()).unwrap();
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    let (mut bridge, mut frame) = fixture();
    let view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.3,
        azimuth: -1.4,
        elevation: 1.0,
        zoom: 1.0,
        perspective: true,
    });
    let mut capture = |frame: &Snapshot| {
        bridge.publish(frame).unwrap();
        renderer.render(bridge.scene(), &view, [320, 240], &mut port).unwrap();
        gpu.read(&port).unwrap()
    };
    let initial = capture(&frame);
    frame.surfaces[0].points[2] *= 0.45;
    let moved = capture(&frame);
    assert_ne!(initial, moved);
    frame.surfaces[0].faces.push([1, 0, 3]);
    let grown = capture(&frame);
    assert_ne!(moved, grown);
    frame.surfaces[0].faces.pop();
    assert_eq!(moved, capture(&frame));
}

#[test]
fn surface_bounds_are_independent_of_previously_displayed_ticks() {
    let (mut sequence, mut sample) = fixture();
    let (mut seek, _) = fixture();
    sample.surfaces[0].points[2].z = 4.0;
    sequence.publish(&sample).unwrap();
    sample.surfaces[0].points[2].z = 0.23;
    sequence.publish(&sample).unwrap();
    seek.publish(&sample).unwrap();
    let a = sequence.scene().bounds();
    let b = seek.scene().bounds();
    assert_eq!(a.min, b.min);
    assert_eq!(a.max, b.max);
}

#[test]
fn particle_keys_survive_compaction_reordering_and_reentry() {
    let (mut bridge, mut sample) = fixture();
    let first = Pose::at(DVec3::X);
    let second = Pose::at(DVec3::Y);
    sample.instances[0] = vec![first, second];
    bridge.publish_tracked(&sample, &[vec![91, 42]], &[Some(1)]).unwrap();
    let a = bridge.instance_node(0, 91).unwrap();
    let b = bridge.instance_node(0, 42).unwrap();
    assert_ne!(a, b);
    sample.instances[0] = vec![second, first];
    bridge.publish_tracked(&sample, &[vec![42, 91]], &[Some(1)]).unwrap();
    assert_eq!(bridge.scene().node(a).local.transform_point3(DVec3::ZERO), DVec3::X);
    assert_eq!(bridge.scene().node(b).local.transform_point3(DVec3::ZERO), DVec3::Y);
    let revision = bridge.scene().revision();
    assert!(bridge.publish_tracked(&sample, &[vec![42, 42]], &[Some(1)]).is_err());
    assert!(bridge.publish_tracked(&sample, &[vec![42]], &[Some(1)]).is_err());
    assert_eq!(bridge.scene().revision(), revision);
    sample.instances[0] = vec![second];
    bridge.publish_tracked(&sample, &[vec![42]], &[Some(1)]).unwrap();
    assert!(!bridge.scene().node(a).visible);
    assert!(bridge.scene().node(b).visible);
    sample.instances[0] = vec![first];
    bridge.publish_tracked(&sample, &[vec![91]], &[Some(1)]).unwrap();
    assert_eq!(bridge.instance_node(0, 91), Some(a));
    assert!(bridge.scene().node(a).visible);
}

#[cfg(feature = "rt")]
#[test]
#[ignore = "requires Vulkan ray queries"]
fn tracking_stops_on_topology_change_even_with_the_same_triangle_count() {
    use athena_prism::{
        Camera, View,
        capture::Headless,
        raytracing::path::{Lighting, Motion, PathTracer, Sampling, Settings},
    };
    let gpu = pollster::block_on(Headless::open_rt()).unwrap();
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default()).unwrap();
    tracer.set_sampling(Some(Sampling::Fixed)).unwrap();
    let (mut bridge, mut sample) = fixture();
    sample.instances[0].clear();
    let view = View::new(Camera {
        target: DVec3::ZERO,
        radius: 1.3,
        azimuth: -1.4,
        elevation: 1.2,
        zoom: 1.0,
        perspective: false,
    });
    let mut motion = Motion::default();
    let mut measure = |frame: &Snapshot, epoch| {
        bridge.publish_tracked(frame, &[vec![]], &[Some(epoch)]).unwrap();
        tracer.render(bridge.scene(), &view, [64, 64], Settings::default(), 1).unwrap();
        let mut film = tracer.read_film().unwrap();
        motion.update(&mut film);
        let mut hits = 0;
        let mut tracked = 0;
        for p in film.pixels() {
            if p.object != 0 {
                hits += 1;
            }
            if p.motion_valid && p.motion.length() > 0.01 {
                tracked += 1;
            }
        }
        assert!(hits > 50);
        tracked
    };
    assert_eq!(measure(&sample, 1), 0);
    sample.surfaces[0].points[2].x += 0.15;
    assert!(measure(&sample, 1) > 50);
    sample.surfaces[0].faces[0] = [1, 0, 3];
    assert_eq!(measure(&sample, 1), 0);
    sample.surfaces[0].points[3].x += 0.2;
    assert_eq!(measure(&sample, 2), 0);
}
