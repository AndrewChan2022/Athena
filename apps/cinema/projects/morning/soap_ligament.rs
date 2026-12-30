//! Follow one detached rim parcel in its center-of-mass frame.
use anyhow::Result;
use glam::{DMat4, DVec3};
use athena_impulse::film::Ligament;
use athena_prism::raytracing::path::{Bsdf, Lighting};
use athena_prism::{Material, Mesh, Scene, Vertex};

pub(super) struct Detail {
    volume: f64,
    jet: Ligament,
    prior: Vec<f64>,
    tick: u32,
}

impl Detail {
    pub fn new(volume: f64) -> Self {
        let jet = Ligament::new(volume, 1000., 0.032, 0.001, 8);
        Self {
            volume,
            jet,
            prior: Vec::new(),
            tick: 0,
        }
    }

    pub fn publish(&mut self, seconds: f64, scene: &mut Scene, lighting: &mut Lighting) -> Result<()> {
        let transform =
            DMat4::from_translation(DVec3::Z * 1.25) * DMat4::from_scale(DVec3::splat(0.215));
        let clock = seconds.clamp(0., 4.) * 10.;
        let next = clock.floor() as u32 + 1;
        if self.tick > next {
            *self = Self::new(self.volume);
        }
        while self.tick < next {
            self.prior = self.jet.snapshot();
            self.tick += 1;
            self.jet.advance_to(self.jet.time_scale() * f64::from(self.tick) / 8.);
        }
        let (mesh, normals) = self.jet.interpolate(&self.prior, clock.fract());
        let mut vertices = Vec::with_capacity(mesh.triangles.len() * 3);
        for tri in mesh.triangles {
            for i in tri {
                let p = mesh.vertices[i as usize] * self.jet.length_scale().recip();
                let n = normals[i as usize];
                vertices.push(Vertex::new(p.as_vec3(), n.as_vec3()));
            }
        }
        let surface = scene.add_mesh(Mesh::new(vertices)?);
        let node =
            scene.add("liquid ligament", Some(surface), None, transform, Material::paint([255; 3]));
        lighting.materials.insert(
            node,
            Bsdf::Glass {
                ior: 1.333,
            },
        );
        Ok(())
    }
}
