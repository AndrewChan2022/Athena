//! Opt-in Morning set. Support geometry is fixed in simulation coordinates.
use super::{bridge::Role, cache::Header, materials::Finish};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Material, NodeId, Vertex,
    geometry::{Surface, solids},
};
use athena::Bridge;
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI};

pub(super) fn compose(id: u32, camera: &mut Header) {
    let t = camera.seconds;
    match id {
        1 => {
            // Keep room above the descending striker and open up for the scatter.
            let drop = ((t - 0.6) / 1.32).clamp(0., 1.);
            let zoom = drop * drop * (3. - 2. * drop);
            camera.eye[2] += 0.82 * (1. - zoom);
            camera.height *= 0.91 + 0.09 * zoom;
            camera.target[2] += 0.055 * (1. - zoom);
        }
        2 => {
            // Move the counter line away from the top of the striking face.
            camera.eye[2] += 0.62;
            camera.eye[0] -= 0.34;
            camera.target[0] += 0.17;
        }
        3 => {
            // Look into the vessel at pickup. Ease back as the live rods rise.
            let lift = ((camera.target[2] - 0.93) / 0.37).clamp(0., 1.);
            camera.height *= 0.86 + 0.165 * lift;
            camera.eye[2] += 1.36 - 0.68 * lift;
            camera.target[2] -= 0.23 - 0.19 * lift;
        }
        _ => {}
    }
}

fn enamel(color: [u8; 3], roughness: f32) -> Material {
    Material {
        metallic: 0.,
        roughness,
        ..Material::paint(color)
    }
}

const RAD: f64 = 0.060;
const BASE: f64 = 0.168;
const ROWS: i32 = 5;

// Two crossed layers on the flat inner base. The resting shafts touch at
// their crossings. Their upper envelope stays below the cached z=0.413 plane.
fn layout(layer: i32, slot: i32) -> (DMat4, f64) {
    let y = f64::from(slot) * 0.145;
    let angle = if layer == 0 {
        -0.74
    } else {
        0.23
    };
    let mut yaw = angle;
    if (slot + layer).rem_euclid(2) == 1 {
        yaw += PI;
    }
    let variation = (f64::from(slot * 7 - layer * 3)).cos();
    let length = 2. * (0.967_f64.powi(2) - (y.abs() + RAD).powi(2)).sqrt() - 0.095 * (1. - variation);
    let z = BASE + RAD + f64::from(layer) * 2. * RAD;
    let shift = 0.029 * (f64::from(slot * 9 + layer * 7)).sin();
    let pose = DMat4::from_rotation_z(angle)
        * DMat4::from_translation(DVec3::new(shift, y, z))
        * DMat4::from_rotation_z(yaw - angle)
        * DMat4::from_rotation_y(FRAC_PI_2);
    (pose, length)
}

pub(super) fn pencils(bridge: &mut Bridge, roles: &mut BTreeMap<NodeId, Role>) {
    let bowl = solids::lathe(
        &[
            (0., 0.024),
            (0.61, 0.024),
            (0.64, 0.002),
            (0.72, 0.002),
            (0.74, 0.04),
            (0.78, 0.065),
            (0.93, 0.103),
            (1.02, 0.14),
            (1.1, 0.209),
            (1.155, 0.297),
            (1.19, 0.386),
            (1.193, 0.404),
            (1.183, 0.412),
            (1.155, 0.412),
            (1.143, 0.4),
            (1.1, 0.29),
            (1.065, 0.218),
            (1.04, 0.185),
            (1.01, BASE as f32),
            (0., BASE as f32),
        ],
        160,
    );
    let node = bridge.add_static("celadon bowl", bowl, DMat4::IDENTITY, enamel([44, 99, 100], 0.21));
    roles.insert(node, Role::Finish(Finish::Ceramic));
    let trim = solids::lathe(&[(1.19, 0.387), (1.194, 0.388), (1.197, 0.402), (1.19, 0.402)], 160);
    bridge.add_static("gilt lip", trim, DMat4::IDENTITY, Material::metal([202, 152, 76]));
    let barrel = solids::lathe(&[(0., 0.), (1., 0.), (1., 1.), (0., 1.)], 24);
    let collar = solids::lathe(
        &[
            (0., 0.),
            (0.99, 0.),
            (1., 0.09),
            (0.94, 0.12),
            (1., 0.15),
            (1., 0.24),
            (0.93, 0.27),
            (1., 0.30),
            (1., 0.82),
            (0.94, 0.85),
            (1., 0.88),
            (1., 1.),
            (0., 1.),
        ],
        28,
    );
    let cone = solids::lathe(&[(0., 0.), (1., 0.), (0.24, 1.), (0., 1.)], 32);
    let lead = solids::lathe(&[(0., 0.), (1., 0.), (0., 1.)], 20);
    let colors = [[228, 157, 28], [217, 126, 26], [39, 121, 111], [239, 188, 51], [204, 89, 34]];
    for layer in 0..2 {
        for slot in -ROWS..=ROWS {
            let (pose, length) = layout(layer, slot);
            let half = length * 0.5;
            let part = |z, span, radius| {
                pose * DMat4::from_translation(DVec3::Z * z)
                    * DMat4::from_scale(DVec3::new(radius, radius, span))
            };
            let color = colors[(slot * 3 + layer).rem_euclid(5) as usize];
            let id = bridge.add_static(
                "resting pencil",
                barrel.clone(),
                part(-half + 0.22, length - 0.47, RAD),
                enamel(color, 0.31),
            );
            roles.insert(id, Role::Lacquer);
            bridge.add_static(
                "ferrule",
                collar.clone(),
                part(-half + 0.10, 0.12, RAD),
                Material::metal([203, 158, 84]),
            );
            bridge.add_static(
                "eraser",
                barrel.clone(),
                part(-half, 0.10, 0.056),
                enamel([205, 98, 81], 0.72),
            );
            bridge.add_static(
                "cedar",
                cone.clone(),
                part(half - 0.25, 0.19, RAD),
                enamel([226, 182, 122], 0.54),
            );
            bridge.add_static(
                "graphite",
                lead.clone(),
                part(half - 0.06, 0.06, 0.0144),
                enamel([39, 42, 46], 0.38),
            );
        }
    }
}

// A fixed warm equator and hotter poles on the emitter itself. Each latitude
// is a real area light, so its colour also reaches the shell and the table.
const BANDS: usize = 64;
const SEGMENTS: usize = 96;

fn point(row: usize, column: usize) -> Vertex {
    let a = std::f32::consts::TAU * (column % SEGMENTS) as f32 / SEGMENTS as f32;
    let b = std::f32::consts::PI * row as f32 / BANDS as f32;
    let mut ring = b.sin();
    if row == 0 || row == BANDS {
        ring = 0.;
    }
    let n = Vec3::new(ring * a.cos(), -b.cos(), ring * a.sin());
    Vertex::new(n, n)
}

pub(super) fn sun(bridge: &mut Bridge, roles: &mut BTreeMap<NodeId, Role>) {
    for row in 0..BANDS {
        let mut surface = Surface::default();
        for col in 0..SEGMENTS {
            let a = point(row, col);
            let b = point(row + 1, col);
            let c = point(row + 1, col + 1);
            let d = point(row, col + 1);
            if row + 1 < BANDS {
                surface.triangle([a, b, c], [false; 3]);
            }
            if row > 0 {
                surface.triangle([a, c, d], [false; 3]);
            }
        }
        let id = bridge.add_static("sun", surface.finish(), DMat4::IDENTITY, Material::paint([255; 3]));
        let angle = std::f32::consts::PI * (row as f32 + 0.5) / BANDS as f32;
        roles.insert(id, Role::Sun(angle.cos().abs()));
    }
}

pub(super) fn emission(seconds: f64, latitude: f32) -> [f32; 3] {
    let source = Vec3::from(super::dawn::radiance(seconds));
    let gain = Vec3::new(0.78, 0.47, 0.19) + Vec3::new(0.44, 1.06, 1.62) * latitude;
    (source * gain).to_array()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offline::{bridge::Stage, cache::Sample};
    use crate::shots::Shot;
    use anyhow::Result;

    #[test]
    fn stacked_pencils_clear_the_inner_wall_and_live_rods() {
        for layer in 0..2 {
            for slot in -ROWS..=ROWS {
                let (pose, length) = layout(layer, slot);
                for end in [-0.5, 0.5] {
                    for angle in 0..24 {
                        let phi = 2. * PI * f64::from(angle) / 24.;
                        let p = pose.transform_point3(DVec3::new(
                            RAD * phi.cos(),
                            RAD * phi.sin(),
                            length * end,
                        ));
                        assert!(p.truncate().length() < 1.01);
                        assert!(p.z >= BASE - 1e-9 && p.z <= 0.413);
                    }
                }
            }
        }
    }

    #[test]
    fn lacquer_remains_attached_to_the_same_six_dynamic_surfaces() -> Result<()> {
        let mut stage = Stage::studio(3, false);
        stage.install_morning();
        let mut shot = Shot::new(3);
        let mut initial = None;
        for frame in 0..96 {
            let t = frame as f32 / 24.;
            let sample = Sample::capture(&mut shot, t, &[])?;
            let (scene, _) = stage.publish(&sample)?;
            let mut moving = Vec::new();
            let mut resting = 0;
            let mut bowls = 0;
            for draw in scene.draws() {
                match scene.node(draw.id).name.as_str() {
                    "lacquer" => {
                        assert!(matches!(stage.bindings.get(&draw.id), Some(Role::Lacquer)));
                        let mesh = &scene.meshes()[draw.mesh.index()];
                        for vertex in mesh.vertices() {
                            let p = Vec3::from(vertex.position).as_dvec3();
                            let z = draw.transform.transform_point3(p).z;
                            assert!(
                                z >= BASE + 4. * RAD,
                                "shaft crosses resting pencils at {frame}, z={z}"
                            );
                        }
                        moving.push(draw.id);
                    }
                    "resting pencil" => {
                        resting += 1;
                    }
                    "celadon bowl" => {
                        bowls += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!((moving.len(), resting, bowls), (6, 22, 1));
            if let Some(first) = &initial {
                assert_eq!(first, &moving);
            } else {
                initial = Some(moving);
            }
        }
        Ok(())
    }

    #[test]
    fn graded_emitter_tracks_the_original_ball_without_a_duplicate() -> Result<()> {
        let mut stage = Stage::studio(7, false);
        stage.install_morning();
        stage.install_fracture();
        stage.install_dawn()?;
        let mut shot = Shot::new(7);
        for t in [0., 1.65, 3.8] {
            let sample = Sample::capture(&mut shot, t, &[])?;
            let center = sample.geometry[0][0].truncate().as_dvec3();
            let (scene, _) = stage.publish(&sample)?;
            let mut count = 0;
            for draw in scene.draws() {
                let name = scene.node(draw.id).name.as_str();
                assert_ne!(name, "yolk");
                if name == "sun" {
                    count += 1;
                    assert!(draw.transform.transform_point3(DVec3::ZERO).abs_diff_eq(center, 1e-6));
                    let mesh = &scene.meshes()[draw.mesh.index()];
                    for face in mesh.vertices().chunks_exact(3) {
                        let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(face[i].position));
                        assert!((b - a).cross(c - a).dot(a) > 0.);
                    }
                }
            }
            assert_eq!(count, BANDS);
        }
        assert!(emission(2., 1.)[1] > emission(2., 0.)[1]);
        Ok(())
    }
}
