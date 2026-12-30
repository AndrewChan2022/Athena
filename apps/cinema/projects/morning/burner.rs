//! Fixed-step candle with a legacy control and a GPU-coupled wax solver.
use super::{bridge::Stage, pool::Pool};
use anyhow::Result;
use athena_prism::{
    capture::Headless,
    raytracing::path::{ResidentMesh, ResidentVolume},
};
use athena::rt::Flame;
use impulse_fields::combustion::candle::{Candle as Coupled, Drive, Jet, Material};
use impulse_fields::{
    STEPS,
    combustion::{Burner, Combustion, Domain},
};
use wgpu::{Buffer, BufferDescriptor, BufferUsages};

pub(super) struct Candle {
    gas: Simulation,
    previous: Buffer,
    flame: Flame,
    mist: Option<athena::rt::volume::Mist>,
    tick: u32,
}

enum Simulation {
    Burner(Box<Combustion>),
    Wax(Box<Coupled>, Option<Pool>),
}

const COUPLED_STEPS: u32 = 2 * STEPS;

fn coupled_domain() -> Domain {
    Domain {
        size: [128; 3],
        spacing: [0.0125, 0.0125, 0.025],
        dt: 1. / COUPLED_STEPS as f32,
        confinement: 3.2,
        iterations: 31,
    }
}

const SOURCE: [f32; 3] = [0.827, 0.791, 0.133];

fn coupled_gas(device: &wgpu::Device) -> Box<Coupled> {
    Box::new(Coupled::new(
        device,
        coupled_domain(),
        // Match the curved tip in pool.wgsl in gas-local coordinates.
        SOURCE,
        Material {
            rim_fill: 1.,
            ..Default::default()
        },
    ))
}

impl Simulation {
    fn current(&self) -> &Buffer {
        match self {
            Self::Burner(gas) => gas.current(),
            Self::Wax(candle, _) => candle.gas(),
        }
    }
}

fn domain() -> Domain {
    Domain {
        size: [64; 3],
        spacing: [0.025, 0.025, 0.05],
        dt: 1. / STEPS as f32,
        confinement: 3.2,
        iterations: 15,
    }
}

fn wind(t: f32) -> [f32; 3] {
    let gust = (-((t - 1.62) / 0.135).powi(2)).exp();
    [0.24 * (t * 5.).sin() + 1.4 * gust, 0.18 * (t * 9.).cos(), 0.57]
}

// A short, oblique puff crosses the wick from the right. Its leading
// edge is sharper than the wake. The ambient draft returns gradually.
fn coupled_wind(t: f32) -> (Drive, Jet) {
    let width = if t < 1.58 {
        0.118
    } else {
        0.135
    };
    let gust = (-((t - 1.58) / width).powi(2)).exp();
    let recovery = 1. - (-6. * (t - 1.72).max(0.)).exp();
    let x = 0.14 * (t * 5.).sin();
    let y = 0.18 * (t * 9.).cos();
    // Keep a gentle updraft after extinction so the two shear layers
    // roll through the upper plume without being pulled apart too early.
    let air = Drive {
        wind: [x, y, 0.57 + 0.015 * recovery],
        oxygen: 1.,
    };
    let jet = Jet {
        velocity: [-1.16 * gust, 1.82 * gust, 0.],
        radius: 0.089,
    };
    (air, jet)
}

fn source(t: f32) -> Burner {
    let burning = ((1.68 - t) / 0.16).clamp(0., 1.);
    let pulse = 1. + 0.09 * (t * 15.).sin() + 0.05 * (t * 33.).cos();
    Burner {
        center: [0.8, 0.8, 0.133],
        radius: 0.044 + burning * 0.044,
        wind: wind(t),
        fuel_rate: 18. * burning * pulse,
        reaction_rate: 29.,
        smoke_rate: 6.8 * (1. - burning) * (-0.72 * (t - 1.68).max(0.)).exp(),
        thermal_lift: 16.,
        smoke_lift: 17.,
    }
}

impl Candle {
    pub(super) fn new(gpu: &Headless) -> Result<Self> {
        Self::build(gpu, Simulation::Burner(Box::new(Combustion::new(&gpu.device, domain()))))
    }

    pub(super) fn coupled(gpu: &Headless, stage: &mut Stage) -> Result<Self> {
        let pool = Pool::new(&gpu.device, stage);
        Self::build(gpu, Simulation::Wax(coupled_gas(&gpu.device), Some(pool)))
    }

    pub(super) fn tea_light(gpu: &Headless) -> Result<Self> {
        let gas = super::tealight::gas(&gpu.device, coupled_domain());
        let mut candle = Self::build(gpu, Simulation::Wax(gas, None))?;
        super::tealight::calibrate(&mut candle.flame)?;
        Ok(candle)
    }

    fn build(gpu: &Headless, gas: Simulation) -> Result<Self> {
        let flame = match &gas {
            Simulation::Burner(_) => Flame::new(&gpu.device)?,
            Simulation::Wax(..) => Flame::resolved(&gpu.device)?,
        };
        Ok(Self {
            previous: gpu.device.create_buffer(&BufferDescriptor {
                size: gas.current().size(),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                label: Some("previous gas state"),
                mapped_at_creation: false,
            }),
            gas,
            flame,
            mist: None,
            tick: 0,
        })
    }

    pub(super) fn sample(
        &mut self,
        gpu: &Headless,
        seconds: f32,
    ) -> Result<(ResidentVolume, Vec<ResidentMesh>)> {
        let (hz, warmup) = match self.gas {
            Simulation::Wax(_, None) => (COUPLED_STEPS as f32, 144.),
            Simulation::Wax(_, Some(_)) => (COUPLED_STEPS as f32, 24.),
            Simulation::Burner(_) => (STEPS as f32, 80.),
        };
        let time = seconds.max(0.) * hz + warmup;
        let end = time.floor() as u32 + 1;
        let device = &gpu.device;
        if end < self.tick {
            match &mut self.gas {
                Simulation::Burner(gas) => {
                    **gas = Combustion::new(device, domain());
                }
                Simulation::Wax(candle, pool) => {
                    *candle = if pool.is_none() {
                        super::tealight::gas(device, coupled_domain())
                    } else {
                        coupled_gas(device)
                    };
                }
            }
            self.tick = 0;
            self.mist = None;
        }
        if matches!(self.gas, Simulation::Wax(_, None)) && self.mist.is_none() {
            self.mist = Some(super::tealight::mist(device, 1. / hz)?);
        }
        while self.tick < end {
            if self.tick + 1 == end {
                let mut copy = device.create_command_encoder(&Default::default());
                copy.copy_buffer_to_buffer(
                    self.gas.current(),
                    0,
                    &self.previous,
                    0,
                    self.previous.size(),
                );
                gpu.queue.submit([copy.finish()]);
            }
            let t = (self.tick as f32 - warmup) / hz;
            match &mut self.gas {
                Simulation::Burner(gas) => {
                    gas.step(device, &gpu.queue, source(t));
                }
                Simulation::Wax(candle, pool) => {
                    let (mut air, mut jet) = coupled_wind(t);
                    if pool.is_none() {
                        (air, jet) = super::tealight::draught(t, air, jet);
                        candle.set_vent_scale(super::tealight::permeability(air, jet));
                    }
                    candle.step_with_jet(device, &gpu.queue, air, Some(jet));
                    // Begin tracking before the gust can release any aerosol.
                    // Keep the marker clock on fixed steps, including seeks.
                    if pool.is_none() && t >= super::tealight::PRE_ROLL {
                        if let Some(mist) = &mut self.mist {
                            let start = (warmup + hz * super::tealight::PRE_ROLL) as u32;
                            let mut cmd = device.create_command_encoder(&Default::default());
                            mist.advance(device, &mut cmd, candle.gas(), candle.wick(), self.tick - start)?;
                            gpu.queue.submit([cmd.finish()]);
                        }
                    }
                }
            }
            self.tick += 1;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        let reaction = match &self.gas {
            Simulation::Wax(candle, _) => Some(candle.reaction()),
            Simulation::Burner(_) => None,
        };
        let result = self.flame.encode_with_reaction(
            device,
            &mut encoder,
            &self.previous,
            self.gas.current(),
            time.fract(),
            reaction,
        )?;
        let result = match &self.mist {
            Some(mist) => mist.reconstruct(
                device,
                &mut encoder,
                result,
                time.fract(),
                super::tealight::EXTINCTION,
            )?,
            None => result,
        };
        let mesh = match &self.gas {
            Simulation::Burner(_) => Vec::new(),
            Simulation::Wax(_, None) => Vec::new(),
            Simulation::Wax(candle, Some(pool)) => pool.encode(device, &mut encoder, candle, time.fract()),
        };
        gpu.queue.submit([encoder.finish()]);
        Ok((result, mesh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use impulse_fields::compute::download;

    // Compare raw, line-integrated smoke without any light sampling,
    // spatial reconstruction or frame history. Use one view along Y.
    #[test]
    #[ignore = "requires compute adapter"]
    fn plume_density_continuity_before_rendering() -> Result<()> {
        let (device, queue, _) =
            pollster::block_on(impulse_fields::compute::headless()).map_err(anyhow::Error::msg)?;
        let mut baseline = [0.; 2];
        for (trial, localized, previous) in
            [("uniform", false, false), ("previous jet", true, true), ("current jet", true, false)]
        {
            let candle = coupled_gas(&device);
            let mut samples = Vec::new();
            for step in -24..=79 * 8 {
                if step >= 48 * 8 && step % 8 == 0 {
                    let gas = download::<[f32; 8]>(&device, &queue, candle.gas(), 128 * 128 * 48);
                    let mut column = vec![0_f64; 128 * 48];
                    for (i, cell) in gas.iter().enumerate() {
                        assert!(cell[4].is_finite() && cell[4] >= 0.);
                        let z = i / (128 * 128);
                        if z >= 12 {
                            column[i % 128 + z * 128] += f64::from(cell[4]) * 0.0125;
                        }
                    }
                    samples.push(column);
                }
                let time = step as f32 / COUPLED_STEPS as f32;
                let (mut air, mut jet) = coupled_wind(time);
                let recovery = 1. - (-6. * (time - 1.72).max(0.)).exp();
                if localized {
                    if previous {
                        air.wind[2] = 0.57 + 0.065 * recovery;
                        jet.radius = 0.096;
                    }
                    candle.step_with_jet(&device, &queue, air, Some(jet));
                } else {
                    for (wind, speed) in air.wind.iter_mut().zip(jet.velocity) {
                        *wind += speed;
                    }
                    // Retain the pre-jet room current for the archived control.
                    air.wind[2] = 0.57 + 0.16 * recovery;
                    candle.step(&device, &queue, air);
                }
            }
            let mut energy = 0.;
            let mut change = 0.;
            let mut curvature = 0.;
            for frames in samples.windows(3) {
                for i in 0..frames[1].len() {
                    energy += frames[1][i].powi(2);
                    change += (frames[2][i] - frames[1][i]).powi(2);
                    curvature += (frames[0][i] - 2. * frames[1][i] + frames[2][i]).powi(2);
                }
            }
            assert!(energy > 0. && change > 0. && curvature.is_finite());
            let first = (change / energy).sqrt();
            let second = (curvature / energy).sqrt();
            println!("{trial} relative change {first} second difference {second}");
            if localized {
                assert!(first < baseline[0] && second < baseline[1]);
            }
            baseline = [first, second];
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn candle_flame_and_smoke_fields() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Stage::studio(6, false);
        let mut candle = Candle::coupled(&gpu, &mut stage)?;
        let domain = coupled_domain();
        let count = domain.size.into_iter().product::<u32>() as usize;
        assert_eq!(count, 128_usize.pow(3));
        assert_eq!(candle.gas.current().size(), count as u64 * 32);
        assert_eq!(candle.previous.size(), count as u64 * 32);
        for frame in [9, 32, 47, 78] {
            let (volume, _) = candle.sample(&gpu, frame as f32 / 24.)?;
            let gas = download::<[f32; 8]>(&gpu.device, &gpu.queue, candle.gas.current(), count);
            assert_eq!(volume.size, domain.size);
            if frame == 32 {
                // Positive faces store projected velocity, W stores input divergence.
                let [dx, dy, dz] = domain.spacing;
                let mut before = 0_f64;
                let mut after = 0_f64;
                for z in 1..127 {
                    for y in 1..127 {
                        for x in 1..127 {
                            let i = x + 128 * (y + 128 * z);
                            let v = gas[i];
                            let div = (v[0] - gas[i - 1][0]) / dx
                                + (v[1] - gas[i - 128][1]) / dy
                                + (v[2] - gas[i - 16384][2]) / dz;
                            before += f64::from(v[3]).powi(2);
                            after += f64::from(div).powi(2);
                        }
                    }
                }
                println!("128 gas relative divergence {}", (after / before).sqrt());
                assert!(after < before * 0.3);
            }
            let cells = download::<[f32; 4]>(&gpu.device, &gpu.queue, &volume.buffer, count);
            let mut peak = [0_f32; 4];
            let mut emitted = [0_f64; 3];
            let mut extinction = 0.;
            let cell_volume = 1.6 * 1.6 * 3.2 / count as f64;
            for fluid in gas {
                for value in fluid {
                    assert!(value.is_finite());
                }
                for k in 0..4 {
                    peak[k] = peak[k].max(fluid[4 + k]);
                }
            }
            for cell in cells {
                for value in cell {
                    assert!(value.is_finite() && value >= 0.);
                }
                for k in 0..3 {
                    emitted[k] += f64::from(cell[k]) * cell_volume;
                }
                extinction += f64::from(cell[3]) * cell_volume;
            }
            println!("frame {frame} peak {peak:?} integral {emitted:?} extinction {extinction}");
            assert!(extinction > 0.);
            if frame <= 32 {
                assert!(emitted[0] > 0. && emitted[0] > emitted[2]);
            }
            if frame >= 47 {
                assert_eq!(emitted, [0.; 3]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn wax_wick_and_drops_follow_simulation() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Stage::studio(6, false);
        let mut candle = Candle::coupled(&gpu, &mut stage)?;
        let mut sample = |t: f32| -> Result<_> {
            let (_, streams) = candle.sample(&gpu, t)?;
            assert_eq!(streams.len(), 3);
            assert!(streams[2].instanced);
            let read = |buffer: &Buffer| {
                download::<[u32; 8]>(&gpu.device, &gpu.queue, buffer, (buffer.size() / 32) as usize)
            };
            let wick = read(&streams[1].vertices);
            let drops = read(&streams[2].vertices);
            let mut top = 0_f32;
            let mut red = 0;
            for v in wick {
                top = top.max(f32::from_bits(v[2]));
                red = red.max(v[3] & 255);
            }
            let mut bottom = f32::INFINITY;
            for (index, d) in drops.iter().enumerate() {
                assert_eq!(d[7], 0x9000_0000 + index as u32);
                if f32::from_bits(d[3]) > 0. {
                    bottom = bottom.min(f32::from_bits(d[2]));
                }
            }
            Ok((top, red, bottom))
        };
        let lit = sample(0.2)?;
        let cold = sample(3.8)?;
        assert!(lit.0 - cold.0 > 0.004);
        assert!(lit.1 > cold.1 + 50);
        assert!(lit.2.is_finite() && lit.2 > cold.2 + 0.4);
        assert_eq!(lit, sample(0.2)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn extinction_and_smoke_replay_at_fractional_shutter_times() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Stage::studio(6, false);
        let mut candle = Candle::coupled(&gpu, &mut stage)?;
        // Sample all optical cells in the lower half of the gas volume.
        let mut sample = |frame: f32| -> Result<Vec<[f32; 4]>> {
            let (volume, _) = candle.sample(&gpu, frame / 24.)?;
            let count = volume.size.iter().product::<u32>() / 2;
            Ok(download(&gpu.device, &gpu.queue, &volume.buffer, count as usize))
        };
        let lit = sample(32.)?;
        assert!(lit.iter().any(|c| { c[0] > 0. }));
        let residual = sample(48.0625)?;
        let mut near_wick = 0.;
        for (i, cell) in residual.iter().enumerate() {
            assert_eq!(&cell[..3], &[0.; 3]);
            let x = i % 128;
            let y = i / 128 % 128;
            let z = i / (128 * 128);
            if x.abs_diff(66) < 5 && y.abs_diff(63) < 5 && z < 12 {
                near_wick += cell[3];
            }
        }
        assert!(near_wick > 0.);
        let late = sample(78.)?;
        assert!(late.iter().all(|c| { c[0] == 0. && c[1] == 0. && c[2] == 0. }));
        // Rewind through extinction with a different shutter history.
        drop(sample(37.28125)?);
        drop(sample(38.71875)?);
        let replay = sample(48.0625)?;
        assert!(residual == replay, "smoke changed with shutter history");
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn tealight_extinction_and_replay() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut candle = Candle::tea_light(&gpu)?;
        let mut sample = |frame: f32| -> Result<Vec<[f32; 4]>> {
            let (volume, meshes) = candle.sample(&gpu, frame / 24.)?;
            assert!(meshes.is_empty());
            assert_eq!(volume.size, [320, 64, 192]);
            let n = volume.size.iter().product::<u32>() as usize;
            let mut field = download::<[f32; 4]>(
                &gpu.device,
                &gpu.queue,
                &volume.buffer,
                n + 1 + n / 512,
            );
            let majorant = field[n][0];
            assert!(majorant.is_finite() && majorant > 0.);
            for (i, cell) in field[..n].iter().enumerate() {
                let bx = i % 320 / 8;
                let by = i / 320 % 64 / 8;
                let bz = i / (320 * 64 * 8);
                let bound = field[n + 1 + bx + 40 * (by + 8 * bz)][1];
                assert!(cell[3] >= 0. && cell[3] <= bound && bound <= majorant);
            }
            field.truncate(n);
            Ok(field)
        };
        let lit = sample(0.)?;
        let mut peak = 0.0_f32;
        for cell in &lit {
            peak = peak.max(cell[0]);
        }
        assert!(peak > 1.);
        drop(lit);
        let ash = sample(92.125)?;
        let mut smoke = 0.0;
        for (i, cell) in ash.iter().enumerate() {
            assert_eq!(&cell[..3], &[0.; 3]);
            assert!(cell[3].is_finite() && cell[3] >= 0.);
            // The wick is near column 277. The plume must travel left.
            if i % 320 < 200 {
                smoke += cell[3];
            }
        }
        assert!(smoke > 0.);
        // Same solver tick, different shutter position.
        assert!(ash != sample(92.1875)?);
        drop(sample(66.25)?);
        let replay = sample(92.125)?;
        assert!(ash == replay, "tea light changed after seeking");
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn wax_geometry_interpolates_and_replays_after_seek() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Stage::studio(6, false);
        let mut candle = Candle::coupled(&gpu, &mut stage)?;
        let mut positions = |tick: f32| -> Result<Vec<[u32; 8]>> {
            let (_, surface) = candle.sample(&gpu, tick / COUPLED_STEPS as f32)?;
            let buffer = surface.into_iter().next().unwrap().vertices;
            Ok(download(&gpu.device, &gpu.queue, &buffer, (buffer.size() / 32) as usize))
        };
        let start = positions(0.)?;
        let mid = positions(0.5)?;
        let end = positions(1.)?;
        let cooled = positions(720.)?;
        assert_eq!(mid, positions(0.5)?);
        assert_eq!(start.len(), cooled.len());
        let mut change = 0_f32;
        let mut displacement = 0_f32;
        for i in 0..start.len() {
            let z = f32::from_bits(start[i][2]);
            let next = f32::from_bits(end[i][2]);
            let halfway = f32::from_bits(mid[i][2]);
            let cold = f32::from_bits(cooled[i][2]);
            assert!((halfway - 0.5 * (z + next)).abs() < 1e-6);
            let normal = glam::Vec3::new(
                f32::from_bits(mid[i][4]),
                f32::from_bits(mid[i][5]),
                f32::from_bits(mid[i][6]),
            );
            assert!(normal.is_normalized());
            let radius = f32::from_bits(start[i][0]).hypot(f32::from_bits(start[i][1]));
            if radius < 0.409 {
                assert_eq!(&start[i][..2], &cooled[i][..2]);
            }
            if z < 0.16 {
                assert_eq!(start[i], cooled[i]);
            }
            change = change.max((z - next).abs());
            displacement = displacement.max((z - cold).abs());
        }
        println!("wax one-tick change {change} cooled displacement {displacement}");
        assert!(change > 1e-6 && displacement > 0.001);
        Ok(())
    }
}
