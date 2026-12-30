//! Append-only scene IDs, copy-on-write geometry and mutation tracking.
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{DMat4, DVec3, Vec3};
use std::ops::Range;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

static TICK: AtomicUsize = AtomicUsize::new(1);

fn ticket() -> usize {
    TICK.fetch_add(1, Ordering::Relaxed)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Barycentric distance to each edge. A constant one hides a diagonal.
    pub edge: [f32; 3],
    pub value: f32,
    pub color: [u8; 4],
    pub element: u32,
    pub point: u32,
}

impl Vertex {
    pub fn new(position: Vec3, normal: Vec3) -> Self {
        Self {
            position: position.to_array(),
            normal: normal.to_array(),
            edge: [1.; 3],
            value: 0.,
            color: [255; 4],
            element: 0,
            point: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub min: DVec3,
    pub max: DVec3,
}

impl Default for Bounds {
    fn default() -> Self {
        Self {
            min: DVec3::splat(f64::INFINITY),
            max: DVec3::splat(f64::NEG_INFINITY),
        }
    }
}

impl Bounds {
    pub fn include(&mut self, p: DVec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn center(self) -> DVec3 {
        (self.min + self.max) * 0.5
    }

    pub fn radius(self) -> f64 {
        (self.max - self.min).length() * 0.5
    }

    pub fn corners(self) -> [DVec3; 8] {
        std::array::from_fn(|i| {
            let select = glam::BVec3::new(i & 1 != 0, i & 2 != 0, i & 4 != 0);
            DVec3::select(select, self.max, self.min)
        })
    }
}

#[derive(Clone)]
pub struct Mesh {
    pub(crate) curve: Option<crate::geometry::detail::Curve>,
    vertices: Arc<Vec<Vertex>>,
    bounds: Bounds,
    pub(crate) revision: usize,
    pub(crate) topology: usize,
    pub(crate) previous: usize,
    pub(crate) dirty: Vec<Range<usize>>,
}

impl Mesh {
    pub fn new(vertices: Vec<Vertex>) -> Result<Self> {
        ensure!(!vertices.is_empty() && vertices.len().is_multiple_of(3), "expected triangle list");
        ensure!(vertices.len() <= u32::MAX as usize, "too many vertices");
        let mut bounds = Bounds::default();
        for v in &vertices {
            Self::validate(v)?;
            bounds.include(Vec3::from(v.position).as_dvec3());
        }
        Ok(Self {
            bounds,
            curve: None,
            revision: ticket(),
            topology: ticket(),
            previous: 0,
            dirty: Vec::new(),
            vertices: Arc::new(vertices),
        })
    }

    fn validate(v: &Vertex) -> Result<()> {
        ensure!(
            Vec3::from(v.position).is_finite()
                && Vec3::from(v.normal).is_finite()
                && Vec3::from(v.edge).is_finite()
                && v.value.is_finite(),
            "non-finite vertex"
        );
        Ok(())
    }

    pub fn vertices(&self) -> &[Vertex] {
        &self.vertices
    }

    pub fn bounds(&self) -> Bounds {
        self.bounds
    }

    /// Replace all vertex attributes while preserving ordered triangle corners.
    /// The caller guarantees each corner tracks the same physical point.
    /// Remeshing, fracture or reordering must use a new Mesh instead.
    pub fn deform(&mut self, vertices: Vec<Vertex>) -> Result<()> {
        ensure!(vertices.len() == self.vertices.len(), "deformation changed vertex count");
        for (old, new) in self.vertices.iter().zip(&vertices) {
            ensure!(old.point == new.point && old.element == new.element,
                "deformation changed corner identity");
        }
        let mut next = Self::new(vertices)?;
        next.topology = self.topology;
        *self = next;
        Ok(())
    }

    /// Update one region. Bounds expand conservatively.
    pub fn patch(&mut self, start: usize, data: &[Vertex]) -> Result<()> {
        self.patch_many(&[(start, data)])
    }

    /// Publish several edits under one revision. Validate before changing any data.
    /// Later entries win when regions overlap.
    pub fn patch_many(&mut self, edits: &[(usize, &[Vertex])]) -> Result<()> {
        let mut spans = Vec::with_capacity(edits.len());
        let mut bounds = self.bounds;
        for &(start, data) in edits {
            ensure!(
                start <= self.vertices.len() && data.len() <= self.vertices.len() - start,
                "patch out of bounds"
            );
            for v in data {
                Self::validate(v)?;
                bounds.include(Vec3::from(v.position).as_dvec3());
            }
            if !data.is_empty() {
                spans.push(start..start + data.len());
            }
        }
        if spans.is_empty() {
            return Ok(());
        }
        spans.sort_unstable_by_key(|span| {
            span.start
        });
        self.dirty.clear();
        for span in spans {
            if let Some(prev) = self.dirty.last_mut()
                && span.start <= prev.end
            {
                prev.end = prev.end.max(span.end);
            } else {
                self.dirty.push(span);
            }
        }
        let vertices = Arc::make_mut(&mut self.vertices);
        for &(start, data) in edits {
            vertices[start..start + data.len()].copy_from_slice(data);
        }
        self.bounds = bounds;
        // Edited vertices now own the shape. Never overwrite them on zoom.
        self.curve = None;
        // Arbitrary patches do not promise stable triangle correspondence.
        self.topology = ticket();
        self.previous = self.revision;
        self.revision = ticket();
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    /// Display sRGB, opacity is linear.
    pub color: [u8; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub opacity: f32,
    pub unlit: bool,
}

impl Material {
    pub fn paint(color: [u8; 3]) -> Self {
        Self {
            color,
            roughness: 0.43,
            metallic: 0.15,
            opacity: 1.,
            unlit: false,
        }
    }

    pub fn metal(color: [u8; 3]) -> Self {
        Self {
            metallic: 0.84,
            roughness: 0.27,
            ..Self::paint(color)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Ord, PartialOrd)]
pub struct NodeId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MeshId(usize);

impl MeshId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone)]
pub struct Node {
    pub name: String,
    pub local: DMat4,
    pub material: Material,
    /// Optional stable look identifier for compositing animated materials.
    /// Zero is reserved for the background.
    pub material_id: Option<std::num::NonZeroU32>,
    pub visible: bool,
    parent: Option<NodeId>,
    mesh: Option<MeshId>,
}

#[derive(Clone, Copy)]
pub struct Draw {
    pub id: NodeId,
    pub mesh: MeshId,
    pub transform: DMat4,
    pub material: Material,
}

#[derive(Clone)]
pub struct Scene {
    pub(crate) identity: usize,
    revision: usize,
    meshes: Vec<Mesh>,
    nodes: Vec<Node>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            identity: ticket(),
            revision: ticket(),
            meshes: Vec::new(),
            nodes: Vec::new(),
        }
    }
}

impl Scene {
    /// An unchanged revision lets interactive hosts reuse the previous image.
    /// Mutable access invalidates it even when the edit ultimately changes nothing.
    pub fn revision(&self) -> usize {
        self.revision
    }

    pub fn add_mesh(&mut self, mesh: Mesh) -> MeshId {
        self.revision = ticket();
        let id = MeshId(self.meshes.len());
        self.meshes.push(mesh);
        id
    }

    pub fn meshes(&self) -> &[Mesh] {
        &self.meshes
    }

    pub(crate) fn replace_mesh(&mut self, index: usize, mesh: Mesh) {
        *self.mesh_mut(MeshId(index)) = mesh;
    }

    pub fn mesh_mut(&mut self, id: MeshId) -> &mut Mesh {
        self.revision = ticket();
        &mut self.meshes[id.0]
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        mesh: Option<MeshId>,
        parent: Option<NodeId>,
        local: DMat4,
        material: Material,
    ) -> NodeId {
        if let Some(p) = parent {
            assert!((p.0 as usize) < self.nodes.len(), "parent must precede child");
        }
        if let Some(m) = mesh {
            assert!(m.0 < self.meshes.len(), "foreign mesh");
        }
        let id = NodeId(self.nodes.len().try_into().expect("node id overflow"));
        self.revision = ticket();
        self.nodes.push(Node {
            name: name.into(),
            parent,
            mesh,
            local,
            material,
            material_id: None,
            visible: true,
        });
        id
    }

    pub fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0 as usize]
    }

    pub fn node_mut(&mut self, id: NodeId) -> &mut Node {
        self.revision = ticket();
        &mut self.nodes[id.0 as usize]
    }

    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.node(id).parent
    }

    /// Count opaque instances without allocating another list of draw transforms.
    pub(crate) fn has_opaque_triangles(&self, mut remaining: u64) -> bool {
        for node in &self.nodes {
            let Some(mesh) = node.mesh else {
                continue;
            };
            if node.material.opacity < 1. || !node.visible {
                continue;
            }
            let mut parent = node.parent;
            let mut visible = true;
            while let Some(id) = parent {
                let ancestor = self.node(id);
                if !ancestor.visible {
                    visible = false;
                    break;
                }
                parent = ancestor.parent;
            }
            if visible {
                let triangles = (self.meshes[mesh.index()].vertices().len() / 3) as u64;
                remaining = remaining.saturating_sub(triangles);
                if remaining == 0 {
                    return true;
                }
            }
        }
        false
    }

    pub fn draws(&self) -> Vec<Draw> {
        let mut world: Vec<(DMat4, bool)> = Vec::with_capacity(self.nodes.len());
        let mut draws = Vec::new();
        for (i, n) in self.nodes.iter().enumerate() {
            let (parent, vis) = n
                .parent
                .map(|id| {
                    world[id.0 as usize]
                })
                .unwrap_or((DMat4::IDENTITY, true));
            let transform = parent * n.local;
            let visible = vis && n.visible;
            world.push((transform, visible));
            if let Some(mesh) = n.mesh
                && visible
                && n.material.opacity > 0.
            {
                draws.push(Draw {
                    id: NodeId(i as u32),
                    mesh,
                    transform,
                    material: n.material,
                });
            }
        }
        draws
    }

    pub fn bounds(&self) -> Bounds {
        self.draw_bounds(&self.draws())
    }

    pub(crate) fn draw_bounds(&self, draws: &[Draw]) -> Bounds {
        let mut bounds = Bounds::default();
        for d in draws {
            for p in self.meshes[d.mesh.0].bounds.corners() {
                bounds.include(d.transform.transform_point3(p));
            }
        }
        if !bounds.min.is_finite() {
            return Bounds {
                min: -DVec3::ONE,
                max: DVec3::ONE,
            };
        }
        bounds
    }
}
