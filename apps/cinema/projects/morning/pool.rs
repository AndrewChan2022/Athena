//! Immutable Prism RT geometry for one shutter sample of the Impulse candle.
use super::{bridge::Stage, materials};
use athena_prism::{Mesh, NodeId, geometry::solids, raytracing::path::ResidentMesh};
use impulse_fields::{
    combustion::candle::{Candle, DROPS, PITCH, SIDE},
    compute::{Kernel, upload},
};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, util::DeviceExt};

pub(super) struct Surface {
    node: NodeId,
    rest: Buffer,
    deform: Kernel,
}

impl Surface {
    fn new(device: &Device, node: NodeId, mesh: &Mesh, entry: &str) -> Self {
        let mut rows = Vec::with_capacity(mesh.vertices().len());
        for v in mesh.vertices() {
            let [x, y, z] = v.position.map(f32::to_bits);
            let [a, b, c] = v.normal.map(f32::to_bits);
            rows.push([x, y, z, u32::from_le_bytes(v.color), a, b, c, 0]);
        }
        Self {
            node,
            rest: upload(device, &rows),
            deform: Kernel::new(device, include_str!("pool.wgsl"), entry),
        }
    }

    pub(super) fn ember(device: &Device, node: NodeId, mesh: &Mesh) -> Self {
        Self::new(device, node, mesh, "ember")
    }

    pub(super) fn incandesce(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        temperatures: &Buffer,
        fraction: f32,
    ) -> ResidentMesh {
        let vertices = stream(device, self.rest.size());
        let settings = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Incandescence shutter time"),
            contents: bytemuck::cast_slice(&[fraction, 0., 0., 0.]),
            usage: BufferUsages::UNIFORM,
        });
        self.deform.dispatch(
            device,
            encoder,
            (vertices.size() / 32) as u32,
            &[(0, &self.rest), (1, temperatures), (3, &vertices), (4, &settings)],
        );
        ResidentMesh {
            node: self.node,
            vertices,
            epoch: 1,
            instanced: false,
        }
    }

    pub(super) fn tea_pool(device: &Device, node: NodeId, mesh: &Mesh) -> Self {
        Self::new(device, node, mesh, "tea_pool")
    }

    pub(super) fn melt(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        candle: &Candle,
        fraction: f32,
    ) -> ResidentMesh {
        let settings = wax_settings(device, candle, fraction);
        self.sample(device, encoder, candle.wax(), &settings, None)
    }

    fn sample(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        layer: (&Buffer, &Buffer),
        settings: &Buffer,
        wall: Option<(&Buffer, &Buffer)>,
    ) -> ResidentMesh {
        let vertices = stream(device, self.rest.size());
        let mut bindings =
            vec![(0, &self.rest), (1, layer.0), (2, layer.1), (3, &vertices), (4, settings)];
        if let Some((old, new)) = wall {
            bindings.extend([(5, old), (6, new)]);
        }
        self.deform.dispatch(device, encoder, (vertices.size() / 32) as u32, &bindings);
        ResidentMesh {
            node: self.node,
            vertices,
            epoch: 1,
            instanced: false,
        }
    }
}

fn wax_settings(device: &Device, candle: &Candle, fraction: f32) -> Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Wax interpolation"),
        contents: bytemuck::cast_slice(&[fraction, PITCH, SIDE as f32, candle.column_mass()]),
        usage: BufferUsages::UNIFORM,
    })
}

fn stream(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("Candle shutter sample"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::BLAS_INPUT,
        mapped_at_creation: false,
    })
}

pub(super) struct Pool {
    wax: Surface,
    wick: Surface,
    drops: NodeId,
    instances: Kernel,
}

impl Pool {
    pub fn new(device: &Device, stage: &mut Stage) -> Self {
        let skin = materials::pool();
        let body = stage.install_wax(skin.clone());
        let mut profile = vec![(0., 1.25), (0.024, 1.25)];
        for k in 0..=80 {
            let t = k as f32 / 80.;
            profile.push((0.019 - 0.006 * t, 1.32 + 0.178 * t));
        }
        profile.extend([(0.016, 1.51), (0.015, 1.519), (0.01, 1.524), (0., 1.528)]);
        let filament = solids::lathe(&profile, 48);
        let [tip, drops] = stage.install_runoff(filament.clone());
        Self {
            wax: Surface::new(device, body, &skin, "deform"),
            wick: Surface::new(device, tip, &filament, "filament"),
            drops,
            instances: Kernel::new(device, include_str!("pool.wgsl"), "instances"),
        }
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        candle: &Candle,
        fraction: f32,
    ) -> Vec<ResidentMesh> {
        let settings = wax_settings(device, candle, fraction);
        let vertices = stream(device, u64::from(DROPS) * 32);
        let (old, new) = candle.drops();
        self.instances.dispatch(
            device,
            encoder,
            DROPS,
            &[(1, old), (2, new), (3, &vertices), (4, &settings)],
        );
        vec![
            self.wax.sample(device, encoder, candle.wax(), &settings, Some(candle.coating())),
            self.wick.sample(device, encoder, candle.wick_samples(), &settings, None),
            ResidentMesh {
                node: self.drops,
                vertices,
                epoch: 1,
                instanced: true,
            },
        ]
    }
}
