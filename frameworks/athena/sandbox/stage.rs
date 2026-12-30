//! Prism owns the mesh buffers. Only instance state changes during playback.
use crate::drop_scene::{CAPACITY, DropScene};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::animation::ease;
use athena_prism::{AntiAliasing, Camera, Material, NodeId, Scene, View, geometry::solids};
use athena_prism::{Mesh, Vertex, geometry::Surface};
use std::f64::consts::FRAC_PI_2;

pub struct Stage {
    pub scene: Scene,
    pub view: View,
    bodies: Vec<NodeId>,
    contacts: Vec<NodeId>,
    particles: Vec<NodeId>,
}

// Approximate the solid angle blocked by a sphere above a flat receiver.
// Radius here is horizontal distance in units of center height. The projected
// fraction is (r/h)^2 * (1 + distance^2)^(-3/2). Fade the outer edge to zero.
fn contact_vertex(ring: usize, segment: usize) -> Vertex {
    let distance = ring as f32 / 8.0;
    let angle = std::f32::consts::TAU * segment as f32 / 48.0;
    let position = Vec3::new(angle.cos(), angle.sin(), 0.0) * distance;
    let mut vertex = Vertex::new(position, Vec3::Z);
    let fade = (3.0 - distance).clamp(0.0, 1.0);
    vertex.color[3] = (255.0 * fade / (1.0 + distance * distance).powf(1.5)).round() as u8;
    vertex
}

fn contact_disk() -> Mesh {
    let mut surface = Surface::default();
    for ring in 0..24 {
        for i in 0..48 {
            let a = contact_vertex(ring, i);
            let b = contact_vertex(ring + 1, i);
            let c = contact_vertex(ring + 1, i + 1);
            let d = contact_vertex(ring, i + 1);
            surface.triangle([a, b, c], [false; 3]);
            if ring > 0 {
                surface.triangle([a, c, d], [false; 3]);
            }
        }
    }
    surface.finish()
}

fn platform(scene: &mut Scene) {
    let floor = scene.add_mesh(solids::extrude(&solids::circle(9.0, 128), &[], 0.1, true));
    let slate = Material {
        roughness: 0.76,
        ..Material::paint([20, 32, 46])
    };
    scene.add("Slate", Some(floor), None, DMat4::from_translation(-0.05 * DVec3::Z), slate);
    for (r, width, color) in [
        (0.77, 0.011, [191, 153, 100]),
        (0.81, 0.004, [191, 153, 100]),
        (1.65, 0.006, [85, 111, 134]),
        (2.47, 0.008, [85, 111, 134]),
        (2.50, 0.022, [191, 153, 100]),
        (3.45, 0.006, [85, 111, 134]),
    ] {
        let band = scene.add_mesh(solids::ring(r - width, r, 0.002));
        scene.add("Inlay", Some(band), None, DMat4::IDENTITY, Material::metal(color));
    }
}

impl Stage {
    pub fn new(simulation: &DropScene) -> Self {
        let mut scene = Scene::default();
        platform(&mut scene);
        let sphere = scene.add_mesh(solids::sphere(1.0));
        let mut bodies = Vec::new();
        for i in 0..simulation.world.bodies().len() {
            let finish = if i == 0 {
                Material::metal([240, 126, 60])
            } else if i % 2 == 0 {
                Material::paint([37, 177, 178])
            } else {
                Material::paint([236, 231, 209])
            };
            let id = scene.add(format!("Orb {i}"), Some(sphere), None, DMat4::IDENTITY, finish);
            bodies.push(id);
        }
        // A narrow equatorial band makes the striker's rotation legible.
        let stripe = scene.add_mesh(solids::ring(0.998, 1.003, 0.045));
        scene.add(
            "Brass",
            Some(stripe),
            Some(bodies[0]),
            DMat4::from_rotation_x(FRAC_PI_2),
            Material::metal([255, 214, 129]),
        );

        let disk = scene.add_mesh(contact_disk());
        let mut contacts = Vec::new();
        for _ in &bodies {
            contacts.push(scene.add(
                "Floor occlusion",
                Some(disk),
                None,
                DMat4::IDENTITY,
                Material::paint([0, 0, 0]),
            ));
        }

        let chip = scene.add_mesh(solids::lathe(&[(0.0, -1.0), (1.0, 0.0), (0.0, 1.0)], 5));
        let mut particles = Vec::new();
        for _ in 0..CAPACITY {
            let material = Material {
                unlit: true,
                ..Material::paint([255, 197, 93])
            };
            let id = scene.add("Chip", Some(chip), None, DMat4::IDENTITY, material);
            scene.node_mut(id).visible = false;
            particles.push(id);
        }
        let mut view = View::new(Camera {
            target: DVec3::new(0.0, 0.0, 0.85),
            radius: 1.85,
            azimuth: -1.23,
            elevation: 0.47,
            zoom: 1.0,
            perspective: true,
        });
        view.aa = AntiAliasing::Ssaa4;
        view.shadows = true;
        // Screen-space samples leave repeated silhouettes on this large, flat floor.
        view.ao = false;
        view.exposure = 0.83;
        view.key = [-0.65, -0.35, 0.8];
        view.background = [23, 32, 42];
        Self {
            scene,
            view,
            bodies,
            contacts,
            particles,
        }
    }

    #[cfg(feature = "rt")]
    pub fn use_ray_occlusion(&mut self) {
        self.view.ao = true;
        for &id in &self.contacts {
            self.scene.node_mut(id).visible = false;
        }
    }

    pub fn update(&mut self, simulation: &DropScene) {
        // Follow the descent, then open the frame as the ring expands.
        let tick = simulation.world.tick() as f64;
        let descent = ease(((tick - 22.0) / 128.0).clamp(0.0, 1.0));
        let spread = ease(((tick - 140.0) / 175.0).clamp(0.0, 1.0));
        let camera = &mut self.view.camera;
        camera.target.z = 1.34 - 0.87 * descent - 0.18 * spread;
        camera.radius = 1.94 - 0.61 * descent + 0.92 * spread;
        camera.elevation = 0.41 + 0.07 * descent + 0.35 * spread;
        camera.azimuth = -1.23 + 0.26 * spread;

        for (&id, body) in self.bodies.iter().zip(simulation.world.bodies()) {
            self.scene.node_mut(id).local = DMat4::from_scale_rotation_translation(
                DVec3::splat(body.radius()),
                body.rotation,
                body.center,
            );
        }
        for (&id, body) in self.contacts.iter().zip(simulation.world.bodies()) {
            let height = body.center.z.max(body.radius());
            let disk = self.scene.node_mut(id);
            disk.material.opacity = (0.94 * (body.radius() / height).powi(2)) as f32;
            // Clear the 1 mm inlays without casting any extra directional shadow.
            let center = body.center.truncate().extend(0.0015);
            disk.local = DMat4::from_translation(center) * DMat4::from_scale(DVec3::splat(height));
        }
        for (i, &id) in self.particles.iter().enumerate() {
            if let Some(particle) = simulation.dust.live().get(i) {
                let node = self.scene.node_mut(id);
                node.visible = true;
                // A particle keeps its color even as earlier particles expire.
                node.material.color = if particle.radius > 0.017 {
                    [255, 230, 165]
                } else if particle.radius > 0.012 {
                    [255, 163, 58]
                } else {
                    [255, 205, 82]
                };
                let size = particle.radius * (particle.remaining * 8.0).min(1.0);
                node.local =
                    DMat4::from_translation(particle.center) * DMat4::from_scale(DVec3::splat(size));
            } else if self.scene.node(id).visible {
                self.scene.node_mut(id).visible = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a native wgpu adapter and writes diagnostic images"]
    fn inspect_floor_shadows() -> anyhow::Result<()> {
        use athena_prism::{Renderer, Viewport, capture::Headless};

        let gpu = pollster::block_on(Headless::open())?;
        let renderer = Renderer::new(&gpu.device, &gpu.queue);
        let mut port = Viewport::default();
        let mut simulation = DropScene::new();
        simulation.advance_to(178);
        let mut stage = Stage::new(&simulation);
        stage.update(&simulation);
        let output = std::path::Path::new("target/shadow-check");
        std::fs::create_dir_all(output)?;
        for (name, ao, shadows, contacts) in [
            ("demo", false, true, true),
            ("both", true, true, false),
            ("shadow", false, true, false),
            ("ao", true, false, false),
            ("neither", false, false, false),
        ] {
            stage.view.ao = ao;
            stage.view.shadows = shadows;
            for &id in &stage.contacts {
                stage.scene.node_mut(id).visible = contacts;
            }
            renderer.render(&stage.scene, &stage.view, [1280, 720], &mut port)?;
            gpu.read(&port)?.save(output.join(format!("{name}.png")))?;
        }
        Ok(())
    }
}
