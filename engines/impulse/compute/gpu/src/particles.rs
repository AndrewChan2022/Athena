//! A bounded, GPU-resident particle pool. Emission and compaction preserve insertion order.
use crate::compute::{Kernel, Scan, uniform, upload};
use crate::storage;
use bytemuck::{Pod, Zeroable};
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, util::DeviceExt};

#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
#[repr(C)]
pub struct Particle {
    pub position: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub lifetime: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub dt: f32,
    pub acceleration: [f32; 3],
    pub drag: f32,
    pub floor: Option<f32>,
    pub restitution: f32,
    pub tangential_retention: f32,
}

impl Default for Step {
    fn default() -> Self {
        Self {
            dt: 1.0 / 240.0,
            acceleration: [0.0, 0.0, -9.81],
            drag: 0.0,
            floor: Some(0.0),
            restitution: 0.35,
            tangential_retention: 0.75,
        }
    }
}

pub struct ParticlePool {
    capacity: u32,
    state: Buffer,
    draw: Buffer,
    scratch: Buffer,
    slots: Buffer,
    old_slots: Buffer,
    alive: Buffer,
    offsets: Buffer,
    scan: Scan,
    integrate: Kernel,
    scatter: Kernel,
    spawn: Kernel,
    finish_spawn: Kernel,
}

impl ParticlePool {
    pub fn new(device: &Device, capacity: u32) -> Self {
        assert!(
            capacity > 0
                && u64::from(capacity) * 32
                    <= u64::from(device.limits().max_storage_buffer_binding_size)
        );
        let bytes = u64::from(capacity) * 32;
        let draw = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Impulse indirect draw"),
            contents: bytemuck::cast_slice(&[6u32, 0, 0, 0]),
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_SRC,
        });
        let mut slots = Vec::with_capacity(capacity as usize);
        for i in 0..capacity {
            slots.push([i, 0u32]);
        }
        let source = include_str!("particles.wgsl");
        Self {
            capacity,
            state: storage(device, bytes),
            draw,
            scratch: storage(device, bytes),
            slots: upload(device, &slots),
            old_slots: storage(device, bytes / 4),
            alive: storage(device, bytes / 8),
            offsets: storage(device, bytes / 8),
            scan: Scan::new(device, capacity),
            integrate: Kernel::new(device, source, "integrate"),
            scatter: Kernel::new(device, source, "scatter"),
            spawn: Kernel::new(device, source, "spawn"),
            finish_spawn: Kernel::new(device, source, "finish_spawn"),
        }
    }

    /// Packed live prefix, suitable for storage-buffer instancing.
    pub fn state(&self) -> &Buffer {
        &self.state
    }

    /// Packed index to (persistent slot, birth generation). The suffix holds
    /// available slots. Surviving particles retain both words through scans.
    pub fn slots(&self) -> &Buffer {
        &self.slots
    }

    /// Non-indexed draw arguments [6, live_count, 0, 0].
    pub fn indirect(&self) -> &Buffer {
        &self.draw
    }

    /// Append as many particles as fit, discarding excess input deterministically.
    pub fn emit(&self, device: &Device, encoder: &mut CommandEncoder, particles: &[Particle]) {
        let count = particles.len().min(self.capacity as usize);
        if count == 0 {
            return;
        }
        for p in &particles[..count] {
            assert!(
                p.lifetime.is_finite() && p.lifetime > 0.0 && p.radius.is_finite() && p.radius >= 0.0
            );
            assert!(p.velocity.iter().chain(&p.position).all(|v| {
                v.is_finite()
            }));
        }
        let incoming = upload(device, &particles[..count]);
        let args = [(0, &self.state), (1, &self.draw), (2, &incoming)];
        self.spawn.dispatch(
            device,
            encoder,
            count as u32,
            &[args[0], args[1], args[2], (6, &self.slots)],
        );
        self.finish_spawn.dispatch(device, encoder, 1, &args);
    }

    /// Encode an entire tick without a host-side live count or per-step readback.
    pub fn step(&self, device: &Device, encoder: &mut CommandEncoder, step: Step) {
        assert!(step.dt.is_finite() && step.dt > 0.0 && step.acceleration.iter().all(|a| {
            a.is_finite()
        }));
        assert!(step.drag >= 0.0 && step.drag.is_finite() && step.floor.is_none_or(f32::is_finite));
        assert!(
            (0.0..=1.0).contains(&step.restitution) && (0.0..=1.0).contains(&step.tangential_retention)
        );
        let [x, y, z] = step.acceleration;
        let params = uniform(
            device,
            &[
                x,
                y,
                z,
                step.dt,
                step.drag,
                step.floor.unwrap_or(f32::MIN),
                step.restitution,
                step.tangential_retention,
            ],
        );
        self.integrate.dispatch(
            device,
            encoder,
            self.capacity,
            &[
                (0, &self.state),
                (1, &self.draw),
                (2, &self.scratch),
                (3, &self.alive),
                (5, &params),
                (6, &self.slots),
                (7, &self.old_slots),
            ],
        );
        self.scan.encode(device, encoder, &self.alive, &self.offsets);
        self.scatter.dispatch(
            device,
            encoder,
            self.capacity,
            &[
                (0, &self.state),
                (1, &self.draw),
                (2, &self.scratch),
                (3, &self.alive),
                (4, &self.offsets),
                (6, &self.slots),
                (7, &self.old_slots),
            ],
        );
    }
}
