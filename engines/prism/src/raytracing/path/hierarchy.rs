//! Spatial median tree over visible mesh emitters. Append 64-byte records
//! after the rectangles so baseline RT still needs only eight storage slots.
use super::*;
use glam::Vec3;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Node {
    center: Vec3,
    radius: f32,
    flux: f32,
    parent: u32,
    children: [u32; 2],
    object: u32,
    // First N records also contain the ordered reverse lookup (object, leaf).
    lookup: [u32; 2],
    padding: [u32; 5],
}

fn build(leaves: &mut [Node], tree: &mut Vec<Node>, parent: u32, ids: &mut Vec<(u32, u32)>) -> u32 {
    let index = tree.len() as u32;
    if leaves.len() == 1 {
        let mut node = leaves[0];
        node.parent = parent;
        ids.push((node.object, index));
        tree.push(node);
        return index;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = -lo;
    let mut flux = 0.;
    for leaf in leaves.iter() {
        lo = lo.min(leaf.center - leaf.radius);
        hi = hi.max(leaf.center + leaf.radius);
        flux += leaf.flux;
    }
    let span = hi - lo;
    let axis = span.max_position();
    let mid = leaves.len() / 2;
    leaves.select_nth_unstable_by(mid, |a, b| {
        a.center[axis].total_cmp(&b.center[axis]).then(a.object.cmp(&b.object))
    });
    tree.push(Node {
        center: (hi + lo) * 0.5,
        radius: span.length() * 0.5,
        flux,
        parent,
        ..Node::zeroed()
    });
    let (left, right) = leaves.split_at_mut(mid);
    let a = build(left, tree, index, ids);
    let b = build(right, tree, index, ids);
    tree[index as usize].children = [a, b];
    index
}

impl PathTracer {
    pub(super) fn sources(
        &self,
        scene: &Scene,
        camera: Camera,
        prior: Option<&direct_reuse::DirectFrame>,
    ) -> Result<(Buffer, u32)> {
        let mut panels = Vec::new();
        for &light in &self.lights {
            panels.push(light.pack(camera.target)?);
        }
        if self.power_panels() {
            lights::panel_distribution(&mut panels);
        }
        let mut leaves = Vec::new();
        if !self.emitters.is_empty() {
            for draw in scene.draws() {
                let Some(&power) = self.emitters.get(&draw.id) else {
                    continue;
                };
                let bounds = scene.meshes()[draw.mesh.index()].bounds();
                let center = draw.transform.transform_point3(bounds.center());
                let mut radius = 0.0_f32;
                for corner in bounds.corners() {
                    radius = radius.max(center.distance(draw.transform.transform_point3(corner)) as f32);
                }
                let flux = power * radius * radius;
                if flux > 0. {
                    leaves.push(Node {
                        center: (center - camera.target).as_vec3(),
                        radius: radius * 1.001,
                        flux,
                        object: draw.id.0 + 1,
                        ..Node::zeroed()
                    });
                }
            }
        }
        let limit = self.device.limits().max_storage_buffer_binding_size as usize;
        let nodes = (2 * leaves.len()).saturating_sub(1);
        ensure!(
            panels.len() + nodes <= limit / size_of::<Node>(),
            "light hierarchy exceeds storage limit"
        );
        if !leaves.is_empty() {
            let mut tree = Vec::with_capacity(nodes);
            let mut ids = Vec::with_capacity(leaves.len());
            build(&mut leaves, &mut tree, 0, &mut ids);
            ensure!(tree[0].flux.is_finite() && tree[0].radius.is_finite(), "invalid emitter bounds");
            ids.sort_unstable();
            for (node, (id, index)) in tree.iter_mut().zip(ids) {
                node.lookup = [id, index];
            }
            panels.extend_from_slice(bytemuck::cast_slice(&tree));
        }
        if let Some(old) = prior {
            old.append_transforms(scene, &self.cache, &mut panels)?;
            ensure!(panels.len() <= limit / size_of::<Node>(), "reprojection table too large");
        }
        // Keep mesh and reprojection indices intact. This trailing record
        // is excluded from the emitter count and visibility intersection.
        if let Some(portal) = self.portal {
            ensure!(panels.len() < limit / size_of::<Node>(), "portal exceeds storage limit");
            panels.push(portal.pack(camera.target)?);
        }
        if panels.is_empty() {
            panels.push(lights::Panel::zeroed());
        }
        Ok((upload(&self.device, &panels), leaves.len() as u32))
    }
}
