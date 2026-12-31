//! GPU gas advection, combustion, vorticity confinement and pressure projection.
//! One step per submission. Positions and length scales are in domain units.
pub mod candle;
pub mod patch;
pub mod wake;
mod wake_pressure;
use crate::{compute::Kernel, storage};
use wgpu::{Buffer, BufferDescriptor, BufferUsages, Device, Queue};

#[derive(Clone, Copy)]
pub struct Domain {
    pub size: [u32; 3],
    pub spacing: [f32; 3],
    pub dt: f32,
    pub confinement: f32,
    pub iterations: u32,
}

#[derive(Clone, Copy)]
pub struct Burner {
    pub center: [f32; 3],
    pub radius: f32,
    pub wind: [f32; 3],
    pub fuel_rate: f32,
    pub reaction_rate: f32,
    pub smoke_rate: f32,
    pub thermal_lift: f32,
    pub smoke_lift: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Parameters {
    size: [u32; 3],
    dt: f32,
    spacing: [f32; 3],
    confinement: f32,
    center: [f32; 3],
    radius: f32,
    wind: [f32; 3],
    fuel: f32,
    forcing: [f32; 4],
    jet: [f32; 4],
    kinetics: [f32; 4],
    wake: [f32; 4],
}

pub struct Combustion {
    domain: Domain,
    count: u32,
    cells: Buffer,
    temporary: Buffer,
    pressures: [Buffer; 2],
    params: Buffer,
    curls: Buffer,
    predicted: Buffer,
    predicted_velocity: Buffer,
    unconnected: Buffer,
    exhaust: Buffer,
    reaction: Buffer,
    predict: Kernel,
    curl: Kernel,
    transport: Kernel,
    rhs: Kernel,
    relax: Kernel,
    project: Kernel,
}

impl Combustion {
    pub fn new(device: &Device, domain: Domain) -> Self {
        let mut count = 1_u32;
        for n in domain.size {
            assert!(n >= 4);
            count = count.checked_mul(n).expect("gas domain overflow");
        }
        assert!(u64::from(count) * 32 <= u64::from(device.limits().max_storage_buffer_binding_size));
        for value in domain.spacing {
            assert!(value.is_finite() && value > 0.);
        }
        assert!(domain.dt.is_finite() && domain.dt > 0.);
        assert!(domain.confinement.is_finite() && domain.confinement >= 0.);
        assert!(domain.iterations > 0);
        let shader = include_str!("../../../gas/combustion.wgsl");
        let length = u64::from(count);
        Self {
            domain,
            count,
            cells: storage(device, length * 32),
            temporary: storage(device, length * 32),
            pressures: [storage(device, length * 8), storage(device, length * 8)],
            params: device.create_buffer(&BufferDescriptor {
                size: size_of::<Parameters>() as u64,
                label: Some("gas forcing"),
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            curls: storage(device, length * 16),
            predicted: storage(device, length * 16),
            predicted_velocity: storage(device, length * 16),
            unconnected: storage(device, size_of::<candle::Wick>() as u64),
            exhaust: storage(device, 16),
            reaction: storage(device, length * 8),
            predict: Kernel::new(device, shader, "predict"),
            curl: Kernel::new(device, shader, "curl"),
            transport: Kernel::new(device, shader, "transport"),
            rhs: Kernel::new(device, shader, "rhs"),
            relax: Kernel::new(device, shader, "relax"),
            project: Kernel::new(device, shader, "project"),
        }
    }

    /// Two float4s per cell, X fastest. Positive-face XYZ velocity and
    /// pre-projection divergence followed by smoke, heat, fuel and oxygen deficit.
    pub fn current(&self) -> &Buffer {
        &self.cells
    }

    pub fn step(&self, device: &Device, queue: &Queue, burner: Burner) {
        self.advance(device, queue, burner, None, None);
    }

    fn advance(
        &self,
        device: &Device,
        queue: &Queue,
        burner: Burner,
        wick: Option<&candle::Candle>,
        jet: Option<candle::Jet>,
    ) {
        assert!(burner.radius.is_finite() && burner.radius > 0.);
        for value in burner.wind.into_iter().chain(burner.center) {
            assert!(value.is_finite());
        }
        for value in [burner.reaction_rate, burner.smoke_rate, burner.fuel_rate] {
            assert!(value.is_finite() && value >= 0.);
        }
        assert!(burner.thermal_lift.is_finite() && burner.smoke_lift.is_finite());
        let mut wind = burner.wind;
        let mut profile = [0.; 4];
        if let Some(jet) = jet {
            assert!(jet.radius.is_finite() && jet.radius > 0.);
            for (component, speed) in wind.iter_mut().zip(jet.velocity) {
                *component += speed;
                assert!(component.is_finite());
            }
            profile[..3].copy_from_slice(&jet.velocity);
            profile[3] = jet.radius;
        }
        let values = Parameters {
            size: self.domain.size,
            spacing: self.domain.spacing,
            dt: self.domain.dt,
            confinement: self.domain.confinement,
            center: burner.center,
            radius: burner.radius,
            wind,
            jet: profile,
            wake: wick.map_or([0.; 4], |candle| {
                candle.wake
            }),
            kinetics: wick.map_or([26., 1., 0., 0.], |candle| {
                [candle.oxidation, candle.soot_yield, candle.mixing_length, candle.vent_scale]
            }),
            fuel: burner.fuel_rate,
            forcing: [burner.reaction_rate, burner.smoke_rate, burner.thermal_lift, burner.smoke_lift],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&values));
        let mut encoder = device.create_command_encoder(&Default::default());
        let u = (0, &self.params);
        let field = (1, &self.cells);
        let (feed, exhaust) = match wick {
            Some(candle) => (candle.exchange(device, &mut encoder), &candle.products),
            None => (&self.unconnected, &self.exhaust),
        };
        let curl = (5, &self.curls);
        self.curl.dispatch(device, &mut encoder, self.count, &[u, field, curl]);
        let predicted = (6, &self.predicted);
        let velocity = (10, &self.predicted_velocity);
        self.predict.dispatch(device, &mut encoder, self.count, &[u, field, predicted, velocity]);
        self.transport.dispatch(
            device,
            &mut encoder,
            self.count,
            &[
                u,
                field,
                (2, &self.temporary),
                curl,
                predicted,
                (7, feed),
                (8, exhaust),
                (9, &self.reaction),
                velocity,
            ],
        );
        let p = &self.pressures;
        let last = self.domain.iterations as usize % 2;
        let temp = (1, &self.temporary);
        if last == 0 {
            encoder.copy_buffer_to_buffer(&p[0], 0, &p[1], 0, p[0].size());
        }
        self.rhs.dispatch(device, &mut encoder, self.count, &[u, temp, (3, &p[1]), (4, &p[0])]);
        let groups = [0, 1].map(|i| self.relax.bind(device, &[u, (3, &p[i]), (4, &p[1 - i])]));
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for i in 0..self.domain.iterations {
                self.relax.run(&mut pass, &groups[i as usize % 2], self.count);
            }
        }
        self.project.dispatch(
            device,
            &mut encoder,
            self.count,
            &[u, temp, (2, &self.cells), (3, &p[last])],
        );
        queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{download, headless};

    #[test]
    #[ignore = "requires compute adapter"]
    fn projected_burner_cools_and_divergence_decreases() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [24, 24, 32],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 1.5,
            iterations: 21,
        };
        let gas = Combustion::new(&device, domain);
        let mut source = Burner {
            center: [0.3, 0.3, 0.11],
            radius: 0.06,
            wind: [0., 0., 0.1],
            fuel_rate: 15.,
            reaction_rate: 27.,
            smoke_rate: 0.,
            thermal_lift: 24.,
            smoke_lift: 6.,
        };
        let snapshot = || download::<[f32; 8]>(&device, &queue, gas.current(), 24 * 24 * 32);
        for _ in 0..48 {
            gas.step(&device, &queue, source);
        }
        let lit = snapshot();
        let mut before = 0.;
        let mut after = 0.;
        let mut peak = 0.0_f32;
        for z in 1..31 {
            for y in 1..23 {
                for x in 1..23 {
                    let i = x + 24 * (y + 24 * z);
                    let c = lit[i];
                    let div = (c[0] - lit[i - 1][0]) / 0.025
                        + (c[1] - lit[i - 24][1]) / 0.025
                        + (c[2] - lit[i - 576][2]) / 0.05;
                    before += c[3].powi(2);
                    after += div.powi(2);
                    peak = peak.max(c[5]);
                }
            }
        }
        println!("divergence L2 ratio {}, heat {peak}", (after / before).sqrt());
        assert!(after < before * 0.3 && peak > 0.2);
        source.fuel_rate = 0.;
        source.smoke_rate = 2.;
        for _ in 0..96 {
            gas.step(&device, &queue, source);
        }
        let mut heat = 0.0_f32;
        let mut smoke = 0.0_f32;
        for c in snapshot() {
            for value in c {
                assert!(value.is_finite());
            }
            heat = heat.max(c[5]);
            smoke = smoke.max(c[4]);
        }
        println!("cooled heat {heat}, smoke {smoke}");
        assert!(heat < peak * 0.15 && smoke > 0.05);
    }
}
