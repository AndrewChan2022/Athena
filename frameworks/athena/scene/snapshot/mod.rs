//! Bind Impulse snapshots to a persistent Prism scene. Applications provide
//! materials and instance prototypes once, in the same order as snapshot slots.
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3};
use athena_impulse::core::snapshot::{Skin, Snapshot};
use athena_prism::{Material, Mesh, NodeId, Scene, Vertex, scene::MeshId};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub struct Bridge {
    scene: Scene,
    surfaces: Vec<(NodeId, MeshId, Option<u64>)>,
    groups: Vec<Group>,
}

struct Group {
    mesh: MeshId,
    name: String,
    material: Material,
    nodes: BTreeMap<u64, NodeId>,
}

pub(crate) fn triangles(skin: &Skin) -> Result<Vec<Vertex>> {
    ensure!(
        skin.values.is_empty() || skin.values.len() == skin.points.len(),
        "scalar count differs from point count"
    );
    ensure!(
        skin.points.iter().all(|p| {
            p.as_vec3().is_finite()
        }) && skin.values.iter().all(|v| {
            v.is_finite()
        }),
        "invalid point data"
    );
    ensure!(
        skin.points.len() < u32::MAX as usize && skin.faces.len() <= u32::MAX as usize / 3,
        "surface is too large"
    );
    let mut normals = vec![DVec3::ZERO; skin.points.len()];
    for &indices in &skin.faces {
        ensure!(indices.iter().all(|&i| {
            i < skin.points.len()
        }), "face index outside point array");
        let [a, b, c] = indices.map(|i| {
            skin.points[i]
        });
        // Weight by corner angle so skinny marching tetrahedra do not
        // bias smooth highlights toward their largest adjacent facets.
        let normal = (b - a).cross(c - a).normalize_or_zero();
        for (k, &i) in indices.iter().enumerate() {
            let u = skin.points[indices[(k + 1) % 3]] - skin.points[i];
            let v = skin.points[indices[(k + 2) % 3]] - skin.points[i];
            let angle = u.cross(v).length().atan2(u.dot(v));
            normals[i] += normal * angle;
        }
    }
    let mut vertices = Vec::with_capacity(3 * skin.faces.len());
    for (element, face) in skin.faces.iter().enumerate() {
        for (corner, &i) in face.iter().enumerate() {
            let n = normals[i].try_normalize().unwrap_or(DVec3::Z);
            let mut v = Vertex::new(skin.points[i].as_vec3(), n.as_vec3());
            v.point = i as u32 + 1;
            v.element = element as u32 + 1;
            v.value = skin.values.get(i).copied().unwrap_or_default();
            v.edge = [0.0; 3];
            v.edge[corner] = 1.0;
            vertices.push(v);
        }
    }
    Ok(vertices)
}

impl Bridge {
    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub fn add_static(
        &mut self,
        name: &str,
        mesh: Mesh,
        transform: DMat4,
        material: Material,
    ) -> NodeId {
        let id = self.scene.add_mesh(mesh);
        self.scene.add(name, Some(id), None, transform, material)
    }

    pub fn add_surface(&mut self, name: &str, material: Material) -> NodeId {
        // Keep the slot hidden until its first nonempty sample.
        let seed = Vertex::new(glam::Vec3::ZERO, glam::Vec3::Z);
        let mesh = self.scene.add_mesh(Mesh::new(vec![seed; 3]).expect("finite vertex"));
        let node = self.scene.add(name, Some(mesh), None, DMat4::IDENTITY, material);
        self.scene.node_mut(node).visible = false;
        self.surfaces.push((node, mesh, None));
        node
    }

    pub fn add_group(&mut self, name: &str, mesh: Mesh, material: Material) {
        self.groups.push(Group {
            mesh: self.scene.add_mesh(mesh),
            name: name.to_owned(),
            material,
            nodes: BTreeMap::new(),
        });
    }

    /// Compatibility path for fixed instance slots and untracked surfaces.
    pub fn publish(&mut self, sample: &Snapshot) -> Result<()> {
        let mut ids = Vec::new();
        for group in &sample.instances {
            ids.push((0..group.len() as u64).collect());
        }
        self.publish_tracked(sample, &ids, &vec![None; sample.surfaces.len()])
    }

    pub fn instance_node(&self, group: usize, key: u64) -> Option<NodeId> {
        self.groups.get(group)?.nodes.get(&key).copied()
    }

    /// Update a changing look without replacing the node or prototype.
    pub fn set_instance_material(
        &mut self,
        group: usize,
        key: u64,
        material: Material,
        label: std::num::NonZeroU32,
    ) -> Result<()> {
        let Some(id) = self.instance_node(group, key) else {
            anyhow::bail!("unknown instance");
        };
        let node = self.scene.node_mut(id);
        node.material = material;
        node.material_id = Some(label);
        Ok(())
    }

    /// Keys identify logical instances within each prototype group. A surface
    /// epoch promises stable indexed corners until remeshing. None always cuts
    /// correspondence. All slots are validated before modifying the scene.
    pub fn publish_tracked(
        &mut self,
        sample: &Snapshot,
        ids: &[Vec<u64>],
        epochs: &[Option<u64>],
    ) -> Result<()> {
        ensure!(sample.seconds.is_finite() && sample.seconds >= 0.0, "invalid simulation time");
        ensure!(
            sample.surfaces.len() == self.surfaces.len()
                && sample.instances.len() == self.groups.len()
                && epochs.len() == self.surfaces.len()
                && ids.len() == self.groups.len(),
            "snapshot layout differs from scene"
        );
        for (poses, keys) in sample.instances.iter().zip(ids) {
            ensure!(poses.len() == keys.len(), "missing instance identity");
            let mut seen = BTreeSet::new();
            for (pose, key) in poses.iter().zip(keys) {
                ensure!(seen.insert(key), "duplicate instance identity");
                ensure!(
                    pose.center.as_vec3().is_finite()
                        && pose.scale.as_vec3().is_finite()
                        && pose.scale.as_vec3().min_element() > 0.0
                        && pose.rotation.is_normalized(),
                    "invalid instance transform"
                );
            }
        }

        let mut staged = Vec::new();
        for (i, skin) in sample.surfaces.iter().enumerate() {
            let data = triangles(skin)?;
            let (_, mesh, old) = self.surfaces[i];
            if data.is_empty() {
                staged.push(None);
                continue;
            }
            let prior = &self.scene.meshes()[mesh.index()];
            let same = old.is_some()
                && old == epochs[i]
                && prior.vertices().len() == data.len()
                && prior
                    .vertices()
                    .iter()
                    .zip(&data)
                    .all(|(a, b)| {
                        a.point == b.point && a.element == b.element
                    });
            let next = if same {
                let mut updated = prior.clone();
                updated.deform(data)?;
                updated
            } else {
                Mesh::new(data)?
            };
            staged.push(Some(next));
        }
        for (i, data) in staged.into_iter().enumerate() {
            let (node, mesh, epoch) = &mut self.surfaces[i];
            self.scene.node_mut(*node).visible = data.is_some();
            *epoch = None;
            if let Some(next) = data {
                *self.scene.mesh_mut(*mesh) = next;
                *epoch = epochs[i];
            }
        }
        for ((group, poses), keys) in self.groups.iter_mut().zip(&sample.instances).zip(ids) {
            for &id in group.nodes.values() {
                self.scene.node_mut(id).visible = false;
            }
            for (&key, pose) in keys.iter().zip(poses) {
                let id = *group.nodes.entry(key).or_insert_with(|| {
                    self.scene.add(
                        format!("{} {key}", group.name),
                        Some(group.mesh),
                        None,
                        DMat4::IDENTITY,
                        group.material,
                    )
                });
                let node = self.scene.node_mut(id);
                node.visible = true;
                node.local =
                    DMat4::from_scale_rotation_translation(pose.scale, pose.rotation, pose.center);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
