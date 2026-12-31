//! One-way nested diffusion flame. The parent MAC solve supplies momentum
//! and the wick supplies vapor. The fine fields replace the hot optical
//! source only, so no mass or heat is added to the parent a second time.
use super::{Domain, Kernel, storage};
use wgpu::{Buffer, CommandEncoder, Device, util::DeviceExt};

pub const SIZE: [u32; 3] = [160, 128, 256];
const COUNT: u32 = SIZE[0] * SIZE[1] * SIZE[2];
const STEP: f32 = 0.005;
const SHADER: &str = include_str!("../../../../gas/patch.wgsl");

pub struct Patch {
    advect: Kernel,
    react: Kernel,
    params: Buffer,
    transported: Buffer,
    fields: [Buffer; 2],
    soot: [Buffer; 2],
    transported_soot: Buffer,
    current: usize,
    excitation: [f32; 2],
    quenched_steps: u32,
    origin: [f32; 3],
}

impl Patch {
    pub(super) fn new(device: &Device, domain: Domain, tip: [f32; 3]) -> Self {
        assert_eq!(domain.size, [128; 3]);
        // Leave 108 cells downwind of the wick for the bending flame.
        let origin = [tip[0] - 0.54, tip[1] - 0.32, tip[2] - 0.18];
        for axis in 0..3 {
            let high = origin[axis] + STEP * SIZE[axis] as f32;
            assert!(origin[axis] >= 0. && high <= domain.spacing[axis] * domain.size[axis] as f32);
        }
        // Six positive diffusion weights and a nonnegative centre.
        let weight = 0.019 * domain.dt / (5. * STEP).powi(2);
        assert!((0.0..=1. / 6.).contains(&weight));
        let [x, y, z] = origin;
        let [dx, dy, dz] = domain.spacing;
        let [a, b, c] = tip;
        let bytes = u64::from(COUNT) * 16;
        assert!(bytes <= u64::from(device.limits().max_storage_buffer_binding_size));
        Self {
            advect: Kernel::new(device, SHADER, "advect"),
            react: Kernel::new(device, SHADER, "react"),
            params: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Nested diffusion flame"),
                contents: bytemuck::cast_slice(&[
                    x,
                    y,
                    z,
                    STEP,
                    dx,
                    dy,
                    dz,
                    domain.dt,
                    a,
                    b,
                    c,
                    weight,
                    super::candle::VENT_RADIUS,
                    0.,
                    0.,
                    0.,
                ]),
                usage: wgpu::BufferUsages::UNIFORM,
            }),
            transported: storage(device, bytes),
            fields: [storage(device, bytes), storage(device, bytes)],
            soot: [storage(device, bytes / 4), storage(device, bytes / 4)],
            transported_soot: storage(device, bytes / 4),
            current: 0,
            excitation: [0.; 2],
            quenched_steps: 0,
            origin,
        }
    }

    pub fn origin(&self) -> [f32; 3] {
        self.origin
    }

    pub fn extent(&self) -> [f32; 3] {
        SIZE.map(|n| {
            n as f32 * STEP
        })
    }

    /// Consecutive states in x-fastest order. Each cell stores fuel in
    /// oxygen equivalents, oxygen deficit, heat and reaction rate.
    pub fn pair(&self) -> (&Buffer, &Buffer) {
        (&self.fields[1 - self.current], &self.fields[self.current])
    }

    /// Soot volume fraction in parts per million, aligned with pair().
    pub fn soot_pair(&self) -> (&Buffer, &Buffer) {
        (&self.soot[1 - self.current], &self.soot[self.current])
    }

    /// Surviving fraction of molecular excitation under strain. The
    /// chemical source already falls with stretch. The excited population
    /// also loses its radiative yield as residence time drops.
    pub fn excitation(&self, fraction: f32) -> f32 {
        let previous = self.excitation[1 - self.current];
        previous + (self.excitation[self.current] - previous) * fraction
    }

    /// Both ends of the shutter interval have zero chemical source.
    pub fn quenched(&self) -> bool {
        self.quenched_steps >= 2
    }

    pub fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        candle: &super::candle::Candle,
        wick_speed: f32,
        crosswind: [f32; 3],
    ) {
        let [x, y, z] = crosswind;
        let strain = wick_speed / super::candle::VENT_RADIUS;
        let f = ((strain - 2.4) / 7.2).clamp(0., 1.);
        let stretch = 1. - f * f * (3. - 2. * f);
        if stretch == 0. {
            self.quenched_steps = self.quenched_steps.saturating_add(1);
        } else {
            self.quenched_steps = 0;
        }
        let wind = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Draft above the sheltered wick"),
            contents: bytemuck::cast_slice(&[x, y, z, stretch]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let next = 1 - self.current;
        // Competition between radiative decay and removal by the local
        // transverse jet. Effective residence scale fitted to the puff.
        let residence = 1. / (1. + 0.19 * (x * x + y * y));
        self.excitation[next] = stretch * stretch * residence;
        self.advect.dispatch(
            device,
            encoder,
            COUNT,
            &[
                (0, &self.params),
                (1, candle.gas()),
                (2, &self.fields[self.current]),
                (3, &self.transported),
                (5, &self.soot[self.current]),
                (7, &self.transported_soot),
                (6, &wind),
            ],
        );
        self.react.dispatch(
            device,
            encoder,
            COUNT,
            &[
                (0, &self.params),
                (2, &self.transported),
                (3, &self.fields[next]),
                (4, candle.wick()),
                (5, &self.transported_soot),
                (7, &self.soot[next]),
                (6, &wind),
            ],
        );
        self.current = next;
    }
}
