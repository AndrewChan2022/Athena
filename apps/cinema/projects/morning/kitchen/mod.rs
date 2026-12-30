//! Finite studio set. Keep meshes alive across shutter samples and frames.
mod daylight;
mod exterior;
mod joinery;
mod props;

use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Material, Mesh, Scene, Vertex,
    geometry::{Surface, solids},
    raytracing::path::{Bsdf, Environment, Lighting, Rectangle, SceneSample},
};

const YAW: f64 = 0.115;

struct Part {
    name: &'static str,
    mesh: Mesh,
    pose: DMat4,
    finish: Material,
    optics: Option<Bsdf>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Viewpoint {
    Close,
    Wide,
    Window,
    Tabletop,
}

pub(super) struct Kitchen {
    parts: Vec<Part>,
    view: Viewpoint,
}

fn paint(color: [u8; 3], roughness: f32) -> Material {
    Material {
        metallic: 0.,
        roughness,
        ..Material::paint(color)
    }
}

fn at(p: [f64; 3]) -> DMat4 {
    DMat4::from_translation(p.into())
}

// Six faces, twelve chamfers and eight corner triangles. The local origin
// is at the centre so the same profile works for doors, rails and planks.
fn bevel(size: [f32; 3], width: f32) -> Mesh {
    let half = Vec3::from(size) * 0.5;
    let inner = half - Vec3::splat(width.min(0.42 * half.min_element()));
    let mut surface = Surface::default();
    for (n, u, v) in
        [(Vec3::X, Vec3::Y, Vec3::Z), (Vec3::Y, Vec3::Z, Vec3::X), (Vec3::Z, Vec3::X, Vec3::Y)]
    {
        for side in [-1., 1.] {
            let center = n * half * side;
            let a = u * inner * side;
            let b = v * inner;
            surface.flat([center - a - b, center + a - b, center + a + b, center - a + b]);
            for sign in [-1., 1.] {
                let first = center + a * sign;
                let second = n * inner * side + u * half * sign * side;
                let edge = b * sign;
                surface.flat([first - edge, second - edge, second + edge, first + edge]);
            }
        }
    }
    for x in [-1., 1.] {
        for y in [-1., 1.] {
            for z in [-1., 1.] {
                let sign = Vec3::new(x, y, z);
                let mut corner = [Vec3::X, Vec3::Y, Vec3::Z]
                    .map(|axis| Vertex::new(sign * (inner + axis * (half - inner)), sign.normalize()));
                if x * y * z < 0. {
                    corner.swap(1, 2);
                }
                surface.triangle(corner, [true; 3]);
            }
        }
    }
    surface.finish()
}

impl Kitchen {
    pub(super) fn new(view: Viewpoint) -> Self {
        let mut set = Self {
            parts: Vec::new(),
            view,
        };
        set.shell();
        set.cabinets();
        set.table();
        set.dress();
        set.courtyard();
        set
    }

    fn place(&mut self, name: &'static str, mesh: Mesh, pose: DMat4, finish: Material) -> &mut Part {
        self.parts.push(Part {
            name,
            mesh,
            pose,
            finish,
            optics: None,
        });
        self.parts.last_mut().unwrap()
    }

    fn block(
        &mut self,
        name: &'static str,
        pos: [f64; 3],
        size: [f32; 3],
        finish: Material,
    ) -> &mut Part {
        self.place(name, bevel(size, 0.018), at(pos), finish)
    }

    fn add_to(&self, scene: &mut Scene, lighting: &mut Lighting) {
        for part in &self.parts {
            let mesh = scene.add_mesh(part.mesh.clone());
            let pose = DMat4::from_rotation_z(YAW) * part.pose;
            let id = scene.add(part.name, Some(mesh), None, pose, part.finish);
            if let Some(optics) = &part.optics {
                lighting.materials.insert(id, optics.clone());
            }
        }
    }

    pub(super) fn stage(&self, frame: &mut SceneSample, gain: f32, fill: f32, detail: bool) {
        let lighting = &mut frame.lighting;
        self.add_to(&mut frame.scene, lighting);
        let spin = DMat4::from_rotation_z(YAW);
        lighting.environment = Environment::default().film_variance().film_shadows().panel_portal(
            spin.transform_point3(DVec3::new(-10.08, -5.35, 3.85)),
            spin.transform_vector3(DVec3::Y * 6.8).as_vec3(),
            Vec3::Z * 8.6,
        );
        if self.view == Viewpoint::Close {
            lighting.environment = lighting.environment.clone().film_footprint();
        }
        // The window is open to the courtyard. The broad sky and sun
        // sit behind the trees so the same geometry casts and receives light.
        lighting.lights = vec![
            Rectangle {
                center: DVec3::new(-33., -14., 8.),
                u: Vec3::Y * 44.,
                v: Vec3::Z * 37.,
                radiance: Vec3::new(14., 16., 19.) * gain,
            },
            Rectangle {
                // Bounce the fill off the wall behind the camera. The white
                // wall provides a continuous reflection across the films.
                center: DVec3::new(-1.1, -6.8, 10.6),
                u: Vec3::X * 10.,
                v: Vec3::new(0., -1.35, 4.1),
                radiance: Vec3::new(16.2, 18.4, 22.) * fill,
            },
            Rectangle {
                center: DVec3::new(-23., -7.6, 13.82),
                u: Vec3::Y * 5.1,
                v: Vec3::Z * 4.7,
                radiance: Vec3::new(153., 130., 109.) * gain,
            },
            Rectangle {
                center: DVec3::new(-21.8, -10., 21.),
                u: Vec3::X * 23.,
                v: -Vec3::Y * 36.,
                radiance: Vec3::new(2.6, 3.3, 4.) * gain,
            },
        ];
        for light in &mut lighting.lights {
            light.center = spin.transform_point3(light.center);
            light.u = spin.transform_vector3(light.u.as_dvec3()).as_vec3();
            light.v = spin.transform_vector3(light.v.as_dvec3()).as_vec3();
        }
        // Lens expects metres. Convert the physical pupil radius to the
        // same five-centimetre units used by the bubbles and the furniture.
        if let Some(lens) = &mut frame.lens {
            lens.f_number *= super::soap::METRES as f32;
        }
        if self.view == Viewpoint::Close && !detail {
            frame.view.camera.elevation += 0.029;
        }
        if self.view != Viewpoint::Close {
            let camera = &mut frame.view.camera;
            let (eye, target, focal) = match self.view {
                Viewpoint::Window => (DVec3::new(0.45, -1.7, 4.3), DVec3::new(-10., -5.35, 3.76), 31.),
                Viewpoint::Wide => (DVec3::new(6.75, -9.7, 5.45), DVec3::new(-0.6, 3.1, 1.72), 21.),
                Viewpoint::Close | Viewpoint::Tabletop => unreachable!(),
            };
            let eye = spin.transform_point3(eye);
            camera.target = spin.transform_point3(target);
            let delta = eye - camera.target;
            camera.radius = delta.length() / 3.6;
            camera.azimuth = delta.y.atan2(delta.x);
            camera.elevation = (delta.z / delta.length()).asin();
            if let Some(lens) = &mut frame.lens {
                lens.focal_mm = focal;
                lens.focus_m = delta.length() as f32;
                if self.view == Viewpoint::Window {
                    // Keep the eye in place and fit the far sky plane
                    // inside the camera clip volume.
                    camera.target -= delta * 0.4;
                    camera.radius *= 1.4;
                    lens.focus_m *= 1.38;
                    frame.view.exposure *= 0.46;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bevel_has_outward_faces_and_paired_edges() {
        let mesh = bevel([2., 3., 1.], 0.05);
        let mut edges = std::collections::BTreeMap::new();
        for face in mesh.vertices().chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| Vec3::from(face[i].position));
            assert!((b - a).cross(c - a).dot(a) > 0.);
            for (start, end) in [(a, b), (b, c), (c, a)] {
                let key = [start, end].map(|v| v.to_array().map(f32::to_bits));
                assert!(edges.insert(key, ()).is_none());
            }
        }
        for &[a, b] in edges.keys() {
            assert!(edges.contains_key(&[b, a]));
        }
    }

    #[test]
    fn kitchen_reuses_geometry_for_each_shutter_sample() {
        let set = Kitchen::new(Viewpoint::Close);
        let mut scene = Scene::default();
        let mut lighting = Lighting::default();
        set.add_to(&mut scene, &mut lighting);
        let mut next = Scene::default();
        set.add_to(&mut next, &mut Lighting::default());
        assert_eq!(scene.draws().len(), set.parts.len());
        assert_eq!(next.meshes().len(), set.parts.len());
        let count = |name| set.parts.iter().filter(|part| part.name == name).count();
        assert_eq!(count("oak plank"), 6);
        assert_eq!(count("sash"), 1);
        assert_eq!(count("muntin"), 2);
        assert!(count("foliage") > 0);
        assert!(count("shutter") > 0);
        for part in &set.parts {
            if matches!(part.name, "foliage" | "shutter" | "roof" | "geranium") {
                for vertex in part.mesh.vertices() {
                    let p = part.pose.transform_point3(Vec3::from(vertex.position).as_dvec3());
                    assert!(p.x < -10.08 && p.x > -33.);
                }
            }
        }
        let mut triangles = 0;
        for (a, b) in scene.meshes().iter().zip(next.meshes()) {
            assert!(std::ptr::eq(a.vertices(), b.vertices()));
            triangles += a.vertices().len() / 3;
            for vertex in a.vertices() {
                assert!(Vec3::from(vertex.position).is_finite());
                assert!(Vec3::from(vertex.normal).is_finite());
            }
        }
        println!("Kitchen has {} parts and {triangles} triangles", set.parts.len());
    }
}
