//! Convert cached primitives to reusable Prism meshes and Impulse poses.
use super::{cache::Sample, materials::{self, Finish}, strand::Strand};
use crate::scene::{EGG, FILM, GLOW, METAL, WOOD};
use anyhow::{Result, ensure};
use glam::{DMat4, DQuat, DVec3, Vec3, Vec4};
use athena_impulse::core::snapshot::{Pose, Skin, Snapshot};
use athena_prism::{
    Camera, Material, Mesh, NodeId, Scene, Vertex, View,
    geometry::{Surface, solids},
};
use athena::Bridge;
use std::collections::BTreeMap;

/// A continuous studio sweep keeps the horizon out of the moving camera's view.
fn backdrop() -> Mesh {
    let mut surface = Surface::default();
    let mut last = [
        Vertex::new(Vec3::new(-30., -25., -0.001), Vec3::Z),
        Vertex::new(Vec3::new(30., -25., -0.001), Vec3::Z),
    ];
    for i in 0..=33 {
        let angle = std::f32::consts::FRAC_PI_2 * i.min(32) as f32 / 32.;
        let normal = Vec3::new(0., -angle.sin(), angle.cos());
        let mut center = Vec3::new(0., 4., 2.999) - normal * 3.;
        if i == 33 {
            center.z = 15.;
        }
        let row =
            [Vertex::new(center - Vec3::X * 30., normal), Vertex::new(center + Vec3::X * 30., normal)];
        surface.quad([last[0], last[1], row[1], row[0]]);
        last = row;
    }
    surface.finish()
}

#[derive(Clone, Copy)]
pub enum Role {
    Ordinary,
    Lacquer,
    Sun(f32),
    Oak,
    Finish(Finish),
    Water,
    Crown,
    Droplet,
    Yolk,
    Spark,
    Bubble,
}

pub struct Stage {
    pub fine: bool,
    roles: Vec<Role>,
    coatings: Vec<Vec4>,
    shot: u32,
    closed_wax: bool,
    pub(super) coupled_wick: bool,
    fracture: Option<super::fracture::Study>,
    pub(super) twilight: bool,
    pub(super) morning: bool,
    pub bindings: BTreeMap<NodeId, Role>,
    pub backdrop: NodeId,
    bridge: Bridge,
    groups: BTreeMap<[u32; 6], usize>,
}

fn material(paint: Vec4) -> Material {
    let rgb = paint.truncate().clamp(Vec3::ZERO, Vec3::ONE).powf(1. / 2.2) * 255.;
    let color = [rgb.x as u8, rgb.y as u8, rgb.z as u8];
    if paint.w == METAL {
        return Material::metal(color);
    }
    Material {
        metallic: 0.,
        roughness: 0.45,
        ..Material::paint(color)
    }
}

fn maple() -> Material {
    Material {
        metallic: 0.,
        roughness: 0.226,
        ..Material::paint([164, 102, 58])
    }
}

impl Stage {
    pub fn studio(shot: u32, fine: bool) -> Self {
        let water = shot == 4;
        let mut backdrop_color = [40, 57, 70];
        if shot == 5 {
            backdrop_color = [13, 23, 36];
        }
        let mut transform = DMat4::IDENTITY;
        if water {
            transform = DMat4::from_translation(-DVec3::Z * 1.6);
        }
        let mut bridge = Bridge::default();
        let backdrop = bridge.add_static(
            "floor",
            backdrop(),
            transform,
            Material {
                metallic: 0.,
                roughness: 0.8,
                ..Material::paint(backdrop_color)
            },
        );
        let mut bindings = BTreeMap::new();
        if water {
            let water_node = bridge.add_surface(
                "water",
                if fine {
                    maple()
                } else {
                    Material {
                        roughness: 0.32,
                        metallic: 0.,
                        ..Material::paint([170, 100, 53])
                    }
                },
            );
            bindings.insert(water_node, Role::Water);
        } else {
            let mut surface = Material::metal([190, 205, 218]);
            if shot == 7 {
                surface = Material {
                    metallic: 0.,
                    roughness: 0.6,
                    ..Material::paint([224, 173, 119])
                };
            }
            let node = bridge.add_surface("fracture", surface);
            if shot == 2 {
                bindings.insert(node, Role::Finish(Finish::Metal));
            } else if shot == 7 {
                bindings.insert(node, Role::Finish(Finish::Egg));
            }
        }
        Self {
            backdrop,
            bridge,
            fine,
            roles: Vec::new(),
            coatings: Vec::new(),
            shot,
            closed_wax: false,
            coupled_wick: false,
            fracture: None,
            twilight: false,
            morning: false,
            bindings,
            groups: BTreeMap::new(),
        }
    }

    pub fn install_fracture(&mut self) {
        assert!(self.fracture.is_none() && self.groups.is_empty());
        self.fracture =
            Some(super::fracture::Study::new(self.shot, &mut self.bridge, &mut self.bindings));
    }

    pub(super) fn install_morning(&mut self) {
        self.morning = true;
        if self.shot == 3 {
            super::morning::pencils(&mut self.bridge, &mut self.bindings);
        }
    }

    pub(super) fn install_dawn(&mut self) -> Result<()> {
        ensure!(
            matches!(self.fracture, Some(super::fracture::Study::Dawn(_))),
            "twilight requires PRISM_FRACTURE=advanced"
        );
        self.twilight = true;
        let (table, cup) = super::dawn::furnish(&mut self.bridge);
        if self.morning {
            super::morning::sun(&mut self.bridge, &mut self.bindings);
            self.bindings.insert(table, Role::Oak);
            self.bindings.insert(cup, Role::Finish(Finish::Ceramic));
        }
        Ok(())
    }

    pub fn install_candle(&mut self) {
        self.install_wax(super::materials::candle());
    }

    pub fn install_wax(&mut self, mesh: Mesh) -> NodeId {
        assert!(self.shot == 6 && !self.closed_wax && self.groups.is_empty());
        let node = self.bridge.add_static(
            "beeswax",
            mesh,
            DMat4::IDENTITY,
            Material {
                metallic: 0.,
                roughness: 0.29,
                ..Material::paint([255, 231, 184])
            },
        );
        self.bindings.insert(node, Role::Finish(Finish::Wax));
        self.closed_wax = true;
        node
    }

    pub fn install_runoff(&mut self, wick: Mesh) -> [NodeId; 2] {
        self.coupled_wick = true;
        let ember = self.bridge.add_static(
            "wick",
            wick,
            DMat4::IDENTITY,
            Material {
                unlit: true,
                ..Material::paint([255; 3])
            },
        );
        let drops = self.bridge.add_static(
            "wax runoff",
            solids::sphere_mesh(1., 20),
            DMat4::IDENTITY,
            Material::paint([255, 231, 184]),
        );
        self.bindings.insert(drops, Role::Finish(Finish::Wax));
        [ember, drops]
    }

    pub fn water_node(&self) -> NodeId {
        for (&node, role) in &self.bindings {
            if matches!(role, Role::Water) {
                return node;
            }
        }
        unreachable!("only the splash studio uses a water stream")
    }

    pub fn add_crown(&mut self) -> NodeId {
        let node = self.bridge.add_static("crown", solids::sphere(1.), DMat4::IDENTITY, maple());
        self.bindings.insert(node, Role::Crown);
        node
    }

    pub fn add_spray(&mut self) -> NodeId {
        let paint = if self.fine {
            maple()
        } else {
            material(Vec4::new(0.258, 0.108, 0.038, WOOD))
        };
        let node = self.bridge.add_static("spray", solids::sphere(1.), DMat4::IDENTITY, paint);
        if self.fine {
            self.bindings.insert(node, Role::Droplet);
        }
        node
    }

    #[cfg(test)]
    pub fn publish(&mut self, sample: &Sample) -> Result<(Scene, View)> {
        self.publish_surface(sample, Skin::default())
    }

    pub fn publish_surface(&mut self, sample: &Sample, surface: Skin) -> Result<(Scene, View)> {
        let camera = sample.camera;
        let mut snapshot = Snapshot {
            seconds: f64::from(camera.seconds),
            surfaces: vec![surface],
            instances: vec![Vec::new(); self.groups.len()],
        };
        let mut strands: Vec<Strand> = Vec::new();
        let mut shell_vertices = BTreeMap::new();
        let mut ember = None;
        let mut sun = None;
        let mut ids = vec![Vec::new(); self.groups.len()];
        for (primitive, &[a, b, c, paint]) in sample.geometry.iter().enumerate() {
            if self.morning && self.twilight && paint.w == GLOW && paint.x > 3. {
                sun = Some(DMat4::from_translation(a.truncate().as_dvec3())
                    * DMat4::from_scale(b.truncate().as_dvec3()));
                continue;
            }
            // The cached dish consists of five wide coaxial frusta.
            if self.morning && self.shot == 3 && c.w == 2. && a.w > 0.7 && b.w > 0.7 {
                continue;
            }
            if self.fracture.is_some()
                && (c.w == 3. || (self.shot == 2 && c.w == 2. && paint.w == METAL && a.w > 0.2))
            {
                continue;
            }
            if self.coupled_wick && (paint.w == GLOW || (paint.w == crate::scene::PAINT && c.w == 2.))
            {
                continue;
            }
            if self.closed_wax && paint.w == crate::scene::WAX {
                continue;
            }
            let mut start = a.truncate().as_dvec3();
            if self.closed_wax && paint.w == crate::scene::PAINT && c.w == 2. {
                // Embed the wick below the deepest possible pool surface.
                start.z = start.z.min(1.28);
            }
            let end = b.truncate().as_dvec3();
            if self.shot == 3 && c.w != 3. && c.x == 1. {
                if c.w == 1. {
                    continue;
                }
                if c.y == 1. {
                    strands.push(Strand {
                        paint,
                        radius: f64::from(a.w),
                        knots: vec![start],
                    });
                }
                let run = strands.last_mut().ok_or_else(|| anyhow::anyhow!("missing strand start"))?;
                ensure!(
                    run.knots.last() == Some(&start)
                        && run.paint == paint
                        && a.w == b.w
                        && f64::from(a.w) == run.radius,
                    "disconnected strand"
                );
                run.knots.push(end);
                continue;
            }
            if c.w == 3. {
                let skin = &mut snapshot.surfaces[0];
                let mut face = [0; 3];
                let points = [start, start + end, start + c.truncate().as_dvec3()];
                for (index, point) in points.into_iter().enumerate() {
                    if paint.w == EGG {
                        // Share adjacent shell corners for smooth normals. Keep
                        // fracture faces split so cut steel retains sharp edges.
                        let key = (point * 1e5).round().as_ivec3().to_array();
                        face[index] = *shell_vertices.entry(key).or_insert_with(|| {
                            skin.points.push(point);
                            skin.points.len() - 1
                        });
                    } else {
                        face[index] = skin.points.len();
                        skin.points.push(point);
                    }
                }
                skin.faces.push(face);
                continue;
            }
            let (pose, ratio) = if c.w == 1. {
                (
                    Pose {
                        scale: end,
                        ..Pose::at(start)
                    },
                    1.,
                )
            } else {
                let axis = end - start;
                let r = f64::from(a.w);
                ensure!(r > 0. && b.w >= 0. && axis.length() > 0., "invalid frustum");
                (
                    Pose {
                        center: (start + end) * 0.5,
                        rotation: DQuat::from_rotation_arc(DVec3::Z, axis.normalize()),
                        scale: DVec3::new(r, r, axis.length()),
                    },
                    b.w / a.w,
                )
            };
            // The candle wick changes colour during extinction. Its prototype
            // and compositing ID stay fixed while its shading fingerprint changes.
            let dynamic_ember = self.shot == 6 && paint.w == GLOW;
            let identity = if dynamic_ember {
                Vec4::ZERO
            } else {
                paint
            };
            let key = [
                c.w.to_bits(),
                ratio.to_bits(),
                identity.x.to_bits(),
                identity.y.to_bits(),
                identity.z.to_bits(),
                paint.w.to_bits(),
            ];
            let row = self.groups.entry(key).or_insert_with(|| {
                let mesh = if paint.w == FILM {
                    solids::sphere_mesh(1., 256)
                } else if c.w == 1. {
                    solids::sphere(1.)
                } else {
                    solids::lathe(&[(0., -0.5), (1., -0.5), (ratio, 0.5), (0., 0.5)], 48)
                };
                let (name, role) = match paint.w {
                    GLOW if paint.x > 3. => ("yolk", Role::Yolk),
                    GLOW => ("spark", Role::Spark),
                    FILM => ("film", Role::Bubble),
                    WOOD => ("wood", Role::Ordinary),
                    _ => ("cinema", Role::Ordinary),
                };
                let role = match materials::primitive(paint, self.shot) {
                    Some(finish) => Role::Finish(finish),
                    None => role,
                };
                self.bridge.add_group(name, mesh, material(paint));
                self.roles.push(role);
                ids.push(Vec::new());
                snapshot.instances.push(Vec::new());
                snapshot.instances.len() - 1
            });
            let key = match sample.tracks.get(&primitive) {
                Some(&id) => id | (1u64 << 63),
                None => ids[*row].len() as u64,
            };
            if dynamic_ember {
                ember = Some((*row, key, material(paint)));
            }
            ids[*row].push(key);
            snapshot.instances[*row].push(pose);
        }
        // The water grid and directed triangle lists preserve corner order.
        // An absent surface or changed connectivity cuts correspondence.
        for run in &strands {
            snapshot.surfaces.push(run.sweep()?);
        }
        if self.coatings.is_empty() {
            for run in &strands {
                let node = self.bridge.add_surface(
                    "lacquer",
                    Material {
                        metallic: 0.,
                        roughness: 0.28,
                        ..material(run.paint)
                    },
                );
                let finish = if self.morning {
                    Role::Lacquer
                } else {
                    Role::Finish(Finish::Wood)
                };
                self.bindings.insert(node, finish);
                self.coatings.push(run.paint);
            }
        }
        ensure!(
            self.coatings.iter().copied().eq(strands.iter().map(|s| { s.paint })),
            "strand layout changed"
        );
        let epochs = vec![Some(0); snapshot.surfaces.len()];
        self.bridge.publish_tracked(&snapshot, &ids, &epochs)?;
        if let Some((row, key, color)) = ember {
            let label = std::num::NonZeroU32::new(0x5749434b).unwrap();
            self.bridge.set_instance_material(row, key, color, label)?;
        }
        for (row, keys) in ids.iter().enumerate() {
            if matches!(self.roles[row], Role::Ordinary) {
                continue;
            }
            for &key in keys {
                let node = self.bridge.instance_node(row, key).expect("published instance");
                self.bindings.insert(node, self.roles[row]);
            }
        }
        let target = Vec3::from(camera.target).as_dvec3();
        let delta = Vec3::from(camera.eye).as_dvec3() - target;
        let distance = delta.length();
        ensure!(distance > 0., "invalid camera direction");
        let radius = distance / 3.6;
        let view = View::new(Camera {
            target,
            radius,
            azimuth: delta.y.atan2(delta.x),
            elevation: (delta.z / distance).asin(),
            zoom: 2. * radius / f64::from(camera.height),
            perspective: true,
        });
        let mut scene = self.bridge.scene().clone();
        if self.twilight && self.morning {
            let pose = sun.ok_or_else(|| anyhow::anyhow!("missing Dawn emitter"))?;
            for (&id, role) in &self.bindings {
                if matches!(role, Role::Sun(_)) {
                    scene.node_mut(id).local = pose;
                }
            }
        }
        if let Some(study) = &self.fracture {
            let mut floor = 0.;
            if self.twilight {
                scene.node_mut(self.backdrop).visible = false;
                floor = super::dawn::TABLE_Z;
            }
            study.pose(&mut scene, sample, floor)?;
        }
        Ok((scene, view))
    }
}
