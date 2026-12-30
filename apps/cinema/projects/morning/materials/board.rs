//! Fixed geometry for controlled comparisons of five production surfaces.
use super::Finish;
use crate::offline::still_life;
use anyhow::{Context, Result};
use glam::{DMat4, DVec3, Vec3};
use athena_prism::{
    Camera, Material, Mesh, NodeId, Scene, View,
    geometry::solids,
    raytracing::path::{Environment, Lens, Lighting, Rectangle, ResidentSample, SceneSample, UvMesh},
};
use std::{collections::BTreeMap, path::Path};

pub(crate) struct Board {
    scene: Scene,
    pub(super) finishes: BTreeMap<NodeId, Finish>,
    pub(super) coordinates: BTreeMap<NodeId, Vec<[f32; 2]>>,
}

impl Board {
    fn add(
        &mut self,
        name: &str,
        mesh: Mesh,
        transform: DMat4,
        tint: [u8; 3],
        finish: Finish,
    ) -> NodeId {
        let mesh = self.scene.add_mesh(mesh);
        let paint = if finish == Finish::Metal {
            Material::metal(tint)
        } else {
            Material {
                metallic: 0.,
                ..Material::paint(tint)
            }
        };
        let node = self.scene.add(name, Some(mesh), None, transform, paint);
        self.finishes.insert(node, finish);
        node
    }

    pub(crate) fn new(root: &Path) -> Result<Self> {
        let mut board = Self {
            scene: Scene::default(),
            finishes: BTreeMap::new(),
            coordinates: BTreeMap::new(),
        };
        let file = root.join("board.obj");
        let asset = UvMesh::load_obj(&file).with_context(|| {
            format!("loading {}", file.display())
        })?;
        let wood = board.add(
            "serving board",
            asset.mesh,
            DMat4::from_rotation_z(-0.095),
            [159, 112, 77],
            Finish::Wood,
        );
        board.coordinates.insert(wood, asset.uv);
        let cup = DMat4::from_translation(DVec3::new(-0.85, 0.21, 0.)) * DMat4::from_rotation_z(0.20);
        board.add("stoneware", still_life::cup(), cup, [54, 109, 114], Finish::Ceramic);
        board.add("handle", still_life::handle(), cup, [54, 109, 114], Finish::Ceramic);
        let egg = DMat4::from_translation(DVec3::new(0.095, -0.499, 0.297))
            * DMat4::from_rotation_z(-0.48)
            * DMat4::from_scale(DVec3::splat(0.846));
        board.add("egg", still_life::egg(), egg, [240, 195, 159], Finish::Egg);
        let base = DMat4::from_translation(DVec3::new(0.94, 0.14, 0.));
        let brass = solids::lathe(
            &[
                (0., 0.),
                (0.37, 0.),
                (0.4, 0.018),
                (0.4, 0.049),
                (0.372, 0.064),
                (0.36, 0.083),
                (0.36, 0.118),
                (0.41, 0.146),
                (0.424, 0.17),
                (0.425, 0.21),
                (0.41, 0.229),
                (0.394, 0.229),
                (0.38, 0.178),
                (0.333, 0.153),
                (0., 0.153),
            ],
            192,
        );
        board.add("spun brass", brass, base, [212, 164, 111], Finish::Metal);
        let wax = solids::lathe(
            &[
                (0., 0.1531),
                (0.296, 0.1531),
                (0.308, 0.18),
                (0.308, 1.16),
                (0.305, 1.191),
                (0.295, 1.202),
                (0.276, 1.209),
                (0.23, 1.202),
                (0.155, 1.165),
                (0.11, 1.156),
                (0., 1.15),
            ],
            160,
        );
        let mut corners = wax.vertices().to_vec();
        // Give the rim a continuous, uneven melt line. The same angular
        // displacement is applied to both sides of each lathe seam.
        for v in &mut corners {
            let p = Vec3::from(v.position);
            if p.z > 1. && p.truncate().length() > 0.14 {
                let a = p.y.atan2(p.x);
                let w = ((p.truncate().length() - 0.14) / 0.14).clamp(0., 1.);
                v.position[2] += w * (0.024 * (3. * a).sin() + 0.011 * (7. * a + 1.2).cos());
                let slope = w * (0.072 * (3. * a).cos() - 0.077 * (7. * a + 1.2).sin());
                let tangent = Vec3::new(-a.sin(), a.cos(), 0.);
                let n = Vec3::from(v.normal);
                v.normal = (n - n.z * slope * tangent / p.truncate().length()).normalize().to_array();
            }
        }
        board.add("beeswax", Mesh::new(corners)?, base, [250, 214, 144], Finish::Wax);
        let wick = board
            .scene
            .add_mesh(solids::lathe(&[(0., 1.145), (0.012, 1.145), (0.008, 1.25), (0., 1.25)], 24));
        board.scene.add("wick", Some(wick), None, base, Material::paint([45, 28, 21]));
        let floor = board.scene.add_mesh(solids::extrude(&solids::circle(32., 64), &[], 0.2, false));
        let matte = Material {
            metallic: 0.,
            roughness: 0.86,
            ..Material::paint([50, 48, 48])
        };
        board.scene.add("linen", Some(floor), None, DMat4::from_translation(-0.2161 * DVec3::Z), matte);
        Ok(board)
    }

    pub(crate) fn sample(&self, f_number: f32, focus: Option<f32>) -> Result<ResidentSample> {
        let distance = 5.9;
        let view = View::new(Camera {
            target: DVec3::new(0., 0., 0.47),
            radius: distance / 3.6,
            azimuth: -std::f64::consts::FRAC_PI_2,
            elevation: 0.32,
            zoom: 1.46,
            perspective: true,
        });
        let lighting = Lighting {
            environment: Environment::new([1, 1], vec![[0.08, 0.09, 0.11]])?,
            lights: vec![
                Rectangle {
                    center: DVec3::new(-3.6, -1.8, 3.6),
                    u: Vec3::Y * 1.9,
                    v: Vec3::new(1.85, 0., 2.2),
                    radiance: Vec3::new(27., 23., 18.),
                },
                Rectangle {
                    center: DVec3::new(2.1, 2.8, 3.35),
                    u: Vec3::X * 2.7,
                    v: Vec3::new(0., -0.64, 0.85),
                    radiance: Vec3::new(31., 24., 19.),
                },
                Rectangle {
                    center: DVec3::new(2.7, -2.6, 2.),
                    u: Vec3::Z * 2.,
                    v: Vec3::new(1., 1., 0.),
                    radiance: Vec3::new(3.6, 4.1, 5.),
                },
            ],
            ..Default::default()
        };
        Ok(ResidentSample {
            meshes: Vec::new(),
            volume: None,
            sample: SceneSample {
                scene: self.scene.clone(),
                lighting,
                volume: None,
                view,
                lens: Some(Lens {
                    focal_mm: 63.1,
                    sensor_height_mm: 24.,
                    f_number,
                    focus_m: focus.unwrap_or(5.72),
                }),
            },
        })
    }
}
