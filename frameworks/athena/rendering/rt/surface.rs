use super::*;
use athena_impulse::core::snapshot::Skin;

/// Upload connectivity once. Subsequent point positions stay in device storage.
/// The source for encode_points is a float4 array in the original point order.
pub struct SurfaceStream {
    adjacency: Buffer,
    indices: Buffer,
    normals: Buffer,
    points: u32,
    vertices: u32,
    smooth: Kernel,
    expand: Kernel,
    deformation: Option<Deformation>,
}

struct Deformation {
    is_water: bool,
    rest: Buffer,
    positions: Buffer,
    convert: Kernel,
}

impl SurfaceStream {
    pub fn new(device: &Device, skin: &Skin) -> Result<Self> {
        let points = u32::try_from(skin.points.len())?;
        let vertices = u32::try_from(skin.faces.len() * 3)?;
        let limit = u64::from(device.limits().max_storage_buffer_binding_size);
        ensure!(
            points > 0
                && vertices > 0
                && u64::from(points) * 16 <= limit
                && u64::from(vertices) * 32 <= limit
                && (u64::from(points) + 1 + 2 * u64::from(vertices)) * 4 <= limit,
            "invalid resident surface size"
        );
        let mut lists = vec![Vec::new(); points as usize];
        let mut indices = Vec::with_capacity(vertices as usize);
        for face in &skin.faces {
            for k in 0..3 {
                let i = face[k];
                ensure!(i < points as usize, "surface point out of range");
                indices.push(i as u32);
                lists[i].push(face[(k + 1) % 3] as u32);
                lists[i].push(face[(k + 2) % 3] as u32);
            }
        }
        let mut table = vec![0; points as usize + 1];
        for (i, neighbours) in lists.into_iter().enumerate() {
            table[i] = table.len() as u32;
            table.extend(neighbours);
        }
        table[points as usize] = table.len() as u32;
        Ok(Self {
            adjacency: upload(device, &table),
            indices: upload(device, &indices),
            normals: storage(device, u64::from(points) * 16, BufferUsages::empty())?,
            points,
            vertices,
            smooth: Kernel::new(device, "normals"),
            expand: Kernel::new(device, "triangles"),
            deformation: None,
        })
    }

    pub fn water(device: &Device, size: [usize; 2], step: f64, bed: f64) -> Result<Self> {
        let n = size[0].checked_mul(size[1]).ok_or_else(|| {
            anyhow::anyhow!("grid size overflow")
        })?;
        ensure!(
            n <= device.limits().max_storage_buffer_binding_size as usize / 96,
            "water grid too large"
        );
        let skin = crate::geometry::meshing::height_surface(size, &vec![(bed + 1.) as f32; n], step, bed)?;
        Self::deformed(device, &skin, true)
    }

    /// Rest points use the solver's global node order, including interior
    /// points. Only the supplied exterior faces enter the acceleration structure.
    pub fn fem(device: &Device, boundary: &Skin) -> Result<Self> {
        Self::deformed(device, boundary, false)
    }

    fn deformed(device: &Device, skin: &Skin, is_water: bool) -> Result<Self> {
        let mut stream = Self::new(device, skin)?;
        let mut rest = Vec::with_capacity(skin.points.len());
        for p in &skin.points {
            ensure!(p.as_vec3().is_finite(), "invalid rest point");
            rest.push(p.as_vec3().extend(0.).to_array());
        }
        let kernel = if is_water {
            "heights"
        } else {
            "displace"
        };
        stream.deformation = Some(Deformation {
            is_water,
            rest: upload(device, &rest),
            positions: storage(device, u64::from(stream.points) * 16, BufferUsages::empty())?,
            convert: Kernel::new(device, kernel),
        });
        Ok(stream)
    }

    /// Supply one float4 per FEM displacement, or one per top-layer height
    /// for water. The constructor determines the input contract.
    pub fn encode_deformation(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        field: &Buffer,
        node: NodeId,
        epoch: u64,
    ) -> Result<ResidentMesh> {
        let deform = self
            .deformation
            .as_ref()
            .ok_or_else(|| {
                anyhow::anyhow!("expected water or FEM topology")
            })?;
        let bytes = if deform.is_water {
            8
        } else {
            16
        };
        validate(field, u64::from(self.points) * bytes)?;
        deform.convert.run(
            device,
            encoder,
            self.points,
            &[(0, field), (1, &deform.rest), (3, &deform.positions)],
        )?;
        self.encode_points(device, encoder, &deform.positions, node, epoch)
    }

    pub fn encode_points(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        positions: &Buffer,
        node: NodeId,
        epoch: u64,
    ) -> Result<ResidentMesh> {
        validate(positions, u64::from(self.points) * 16)?;
        let vertices = corners(device, self.vertices)?;
        self.smooth.run(
            device,
            encoder,
            self.points,
            &[(0, positions), (2, &self.adjacency), (3, &self.normals)],
        )?;
        self.expand.run(
            device,
            encoder,
            self.vertices,
            &[(0, positions), (1, &self.normals), (2, &self.indices), (4, &vertices)],
        )?;
        Ok(ResidentMesh {
            node,
            epoch,
            vertices,
            instanced: false,
        })
    }
}

/// A closed sheet swept from the submerged root around the moving rim and
/// back inside. Both seams wrap so adjacent faces share their shading normals.
pub struct Crown {
    stream: SurfaceStream,
    positions: Buffer,
    sweep: Kernel,
}

impl Crown {
    pub fn new(device: &Device) -> Result<Self> {
        const SECTION: usize = 80;
        let rows = impulse_fields::RIM_POINTS as usize;
        let count = rows * SECTION;
        let mut skin = Skin {
            points: vec![DVec3::ZERO; count],
            faces: Vec::with_capacity(2 * count),
            ..Default::default()
        };
        for i in 0..rows {
            let row = i * SECTION;
            let next = (i + 1) % rows * SECTION;
            for j in 0..SECTION {
                let k = (j + 1) % SECTION;
                skin.faces.push([row + j, next + j, next + k]);
                skin.faces.push([row + j, next + k, row + k]);
            }
        }
        Ok(Self {
            stream: SurfaceStream::new(device, &skin)?,
            positions: storage(device, count as u64 * 16, BufferUsages::empty())?,
            sweep: Kernel::new(device, "ejecta"),
        })
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        field: &Buffer,
        node: NodeId,
    ) -> Result<ResidentMesh> {
        let records = impulse_fields::FINE_SIDE.pow(2) + impulse_fields::RIM_POINTS;
        validate(field, u64::from(records) * 16)?;
        self.sweep.run(device, encoder, self.stream.points, &[(0, field), (3, &self.positions)])?;
        self.stream.encode_points(device, encoder, &self.positions, node, 1)
    }
}
