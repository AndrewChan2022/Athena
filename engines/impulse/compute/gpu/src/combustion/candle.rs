//! A 3D enthalpy grid feeding a finite wick on the same GPU as the gas.
//! Layer records are [wax mg, energy mJ above ambient, liquid mg, surface offset].
use super::{Burner, Combustion, Domain};
use crate::{
    compute::{Kernel, upload},
    storage,
};
use wgpu::{Buffer, CommandEncoder, Device, Queue};

pub(super) const VENT_RADIUS: f32 = 0.088;
pub const SIDE: u32 = 47;
pub const PITCH: f32 = 0.018;
pub const DEPTH: u32 = 8;
pub const DROPS: u32 = 256;
pub const WALL: u32 = 192 * 124;
pub const CELLS: u32 = SIDE * SIDE;

#[derive(Clone, Copy)]
pub struct Material {
    pub prime_mg: f32,
    pub wick_temperature_k: f32,
    pub capillary_mg_s: f32,
    /// Effective fraction of local flame heating delivered to the layer.
    pub heat_transfer: f32,
    pub column_mg: f32,
    /// Optional preheated overflow on the negative Y rim, in column equivalents.
    pub rim_fill: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            prime_mg: 2.1,
            wick_temperature_k: 740.,
            capillary_mg_s: 2.4,
            heat_transfer: 1.,
            column_mg: 1.4,
            rim_fill: 0.,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Jet {
    /// Added velocity along the jet axis through the wick tip.
    pub velocity: [f32; 3],
    /// Distance from the axis where the excess speed falls to 1/e.
    pub radius: f32,
}

#[derive(Clone, Copy)]
pub struct Drive {
    pub wind: [f32; 3],
    /// Available oxygen relative to ordinary air.
    pub oxygen: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Wick {
    pub injection: f32,
    pub ignition: f32,
    pub oxygen: f32,
    pub connected: f32,
    pub stored_mg: f32,
    pub temperature_k: f32,
    pub absorbed_mg: f32,
    pub vaporized_mg: f32,
    pub heat: f32,
    pub draw_fraction: f32,
    pub fiber_mg: f32,
    pub smoke_rate: f32,
    pub tip_offset: f32,
    pub incident_scale: f32,
    pub ambient_mj: f32,
    pub exported_mj: f32,
    pub recovered_mj: f32,
    pub wick_mj: f32,
    pub pool_mj: f32,
    pub char_mg: f32,
    /// Optical tracer, independent of the thermal and wax mass budgets.
    pub retained_smoke: f32,
    pub released_smoke: f32,
    pub oxidized_smoke: f32,
    pub ember: f32,
}

pub struct Candle {
    gas: Combustion,
    center: [f32; 3],
    pub(super) vent_scale: f32,
    pub(super) mixing_length: f32,
    reaction_rate: f32,
    pub(super) oxidation: f32,
    pub(super) soot_yield: f32,
    material: Material,
    stripping_rate: f32,
    pub(super) wake: [f32; 4],
    evaporation_limit_mg_s: f32,
    net_heat_mj_mg: f32,
    control: Buffer,
    state: Buffer,
    layer: Buffer,
    prior: Buffer,
    volume: Buffer,
    scratch: Buffer,
    pub(super) products: Buffer,
    prior_state: Buffer,
    drops: Buffer,
    previous_drops: Buffer,
    coating: Buffer,
    prior_coating: Buffer,
    deposit: Kernel,
    meniscus: Kernel,
    outlets: Buffer,
    weight_sum: f32,
    spill: Kernel,
    runoff: Kernel,
    reconstruct: Kernel,
    feed: Kernel,
    heat: Kernel,
    flow: Kernel,
}

impl Candle {
    pub fn new(device: &Device, domain: Domain, center: [f32; 3], material: Material) -> Self {
        assert!(domain.dt <= 1. / 48.);
        for (i, coordinate) in center.iter().enumerate() {
            assert!((0. ..domain.size[i] as f32 * domain.spacing[i]).contains(coordinate));
        }
        assert!((0. ..=3.).contains(&material.prime_mg));
        assert!((293. ..=1300.).contains(&material.wick_temperature_k));
        assert!((0. ..=10.).contains(&material.capillary_mg_s));
        assert!((0. ..=1.).contains(&material.heat_transfer));
        assert!((0.1..=5.).contains(&material.column_mg));
        let state = Wick {
            stored_mg: material.prime_mg,
            temperature_k: material.wick_temperature_k,
            fiber_mg: 0.8,
            ..bytemuck::Zeroable::zeroed()
        };
        assert!((0. ..=1.).contains(&material.rim_fill));
        let mut volume = vec![[0_f32; 4]; (CELLS * DEPTH) as usize];
        let mut outlets = Vec::new();
        let mut weight_sum = 0_f64;
        let mut layer = vec![[0_f32; 4]; CELLS as usize];
        for i in 0..CELLS {
            let x = (i % SIDE) as i32 - (SIDE / 2) as i32;
            let y = (i / SIDE) as i32 - (SIDE / 2) as i32;
            if x * x + y * y <= (SIDE as i32 / 2).pow(2) {
                let r2 = x * x + y * y;
                weight_sum += (-f64::from(r2) * f64::from(PITCH).powi(2) / 0.0042).exp();
                if r2 + 2 * x.abs().max(y.abs()) + 1 > (SIDE as i32 / 2).pow(2) {
                    outlets.push(i);
                }
                // A previously used candle can begin with molten overflow.
                // This is initial inventory. No further wax is injected.
                let distance = ((x - 6).pow(2) + (y + 21).pow(2)) as f32;
                let excess = material.rim_fill * (-distance / 12.).exp();
                let extra = excess * material.column_mg;
                layer[i as usize] =
                    [material.column_mg + extra, 390. * extra, extra, 0.075 * 1.105 * excess];
                for z in 0..DEPTH {
                    let c = &mut volume[(i + CELLS * z) as usize];
                    if z < 4 {
                        c[0] = material.column_mg * 0.25;
                    } else {
                        c[0] = (4. * excess - (z - 4) as f32).clamp(0., 1.) * material.column_mg * 0.25;
                        c[1] = 390. * c[0];
                    }
                }
            }
        }
        outlets.sort_by_key(|&i| {
            let x = (i % SIDE) as f32 - (SIDE / 2) as f32;
            let y = (i / SIDE) as f32 - (SIDE / 2) as f32;
            (y.atan2(x) * 10000.) as i32
        });
        let shader = include_str!("../../../../gas/wax.wgsl");
        Self {
            gas: Combustion::new(device, domain),
            center,
            vent_scale: 1.,
            mixing_length: 0.,
            reaction_rate: 31.,
            oxidation: 26.,
            soot_yield: 1.,
            material,
            stripping_rate: 0.,
            wake: [0.; 4],
            evaporation_limit_mg_s: 2.1,
            net_heat_mj_mg: 40000.,
            control: storage(device, 44),
            state: upload(device, &[state]),
            layer: upload(device, &layer),
            prior: upload(device, &layer),
            volume: upload(device, &volume),
            scratch: storage(device, u64::from(CELLS * DEPTH) * 16),
            products: storage(device, u64::from(domain.size.into_iter().product::<u32>()) * 16),
            prior_state: upload(device, &[state]),
            drops: storage(device, u64::from(DROPS) * 48),
            previous_drops: storage(device, u64::from(DROPS) * 48),
            coating: storage(device, u64::from(WALL) * 16),
            prior_coating: storage(device, u64::from(WALL) * 16),
            deposit: Kernel::new(device, shader, "deposit"),
            meniscus: Kernel::new(device, shader, "meniscus"),
            outlets: upload(device, &outlets),
            weight_sum: weight_sum as f32,
            spill: Kernel::new(device, shader, "spill"),
            runoff: Kernel::new(device, shader, "runoff"),
            reconstruct: Kernel::new(device, shader, "reconstruct"),
            feed: Kernel::new(device, shader, "wick"),
            heat: Kernel::new(device, shader, "heat_volume"),
            flow: Kernel::new(device, shader, "flow_volume"),
        }
    }

    pub fn gas(&self) -> &Buffer {
        self.gas.current()
    }

    /// Two consecutive emissive fuel consumption rates per cell, in gas units
    /// per second. Both samples are resident on the simulation device.
    pub fn reaction(&self) -> &Buffer {
        &self.gas.reaction
    }

    /// Create the one-way combustion window for a 128³ candle domain.
    pub fn flame_patch(&self, device: &Device) -> super::patch::Patch {
        super::patch::Patch::new(device, self.gas.domain, self.center)
    }

    pub fn wick(&self) -> &Buffer {
        &self.state
    }

    pub fn column_mass(&self) -> f32 {
        self.material.column_mg
    }

    pub fn wick_samples(&self) -> (&Buffer, &Buffer) {
        (&self.prior_state, &self.state)
    }

    pub fn coating(&self) -> (&Buffer, &Buffer) {
        (&self.prior_coating, &self.coating)
    }

    pub fn drops(&self) -> (&Buffer, &Buffer) {
        (&self.previous_drops, &self.drops)
    }

    pub fn wax(&self) -> (&Buffer, &Buffer) {
        (&self.prior, &self.layer)
    }

    /// Maximum hot-wick throughput and net chemical energy of the wax.
    /// Finite inventory, temperature and wick erosion can reduce the actual rate.
    pub fn set_fuel_properties(&mut self, limit_mg_s: f32, net_heat_kj_g: f32) {
        assert!(limit_mg_s.is_finite() && limit_mg_s > 0.);
        assert!((1000. * net_heat_kj_g).is_finite() && net_heat_kj_g > 0.);
        self.evaporation_limit_mg_s = limit_mg_s;
        self.net_heat_mj_mg = 1000. * net_heat_kj_g;
    }

    /// Draft-driven removal of condensate from hot pores, in inverse
    /// seconds. Draws from the same finite reservoir as the cool plume.
    pub fn set_stripping_rate(&mut self, rate: f32) {
        assert!(rate.is_finite() && rate >= 0.);
        self.stripping_rate = rate;
    }

    /// Permeability of the wick to residual condensate relative to
    /// the standard wick. Slower venting retains tracer in the pore budget.
    pub fn set_vent_scale(&mut self, scale: f32) {
        assert!(scale.is_finite() && scale >= 0.);
        self.vent_scale = scale;
    }

    /// Effective mixing length of a diffusion flame above the wick.
    /// A zero length disables the subgrid dilution model.
    pub fn set_mixing_length(&mut self, length: f32) {
        assert!(length.is_finite() && length >= 0.);
        self.mixing_length = length;
    }

    /// First-order consumption rate of vapor in ambient oxygen, in 1/s.
    pub fn set_reaction_rate(&mut self, rate: f32) {
        assert!(rate.is_finite() && rate > 0.);
        self.reaction_rate = rate;
    }

    /// Rate of soot oxidation per second at unit heat and oxygen.
    /// Yield scales newly formed combustion soot independently of cold
    /// wax aerosol vented by an extinguished wick.
    pub fn set_soot_kinetics(&mut self, rate: f32, yield_scale: f32) {
        assert!(rate.is_finite() && rate >= 0.);
        assert!(yield_scale.is_finite() && yield_scale >= 0.);
        self.oxidation = rate;
        self.soot_yield = yield_scale;
    }

    pub fn step(&self, device: &Device, queue: &Queue, drive: Drive) {
        self.step_with_jet(device, queue, drive, None);
    }

    /// Enable strain-dependent momentum diffusion and a spreading round
    /// jet. Response is in inverse seconds, spread is radial growth per
    /// axial distance and lift moves the axis above the moving wick tip.
    /// A zero Smagorinsky coefficient restores the original inlet.
    pub fn set_wake(&mut self, coefficient: f32, response: f32, spread: f32, lift: f32) {
        assert!((0. ..=1.).contains(&coefficient));
        assert!(response.is_finite() && response >= 0.);
        assert!(spread.is_finite() && spread >= 0.);
        assert!(lift.is_finite());
        self.wake = [coefficient, response, spread, lift];
    }

    /// Drive supplies the ambient flow. The wick and gas see the same
    /// peak speed on axis, with radial shear resolved on the gas grid.
    pub fn step_with_jet(&self, device: &Device, queue: &Queue, drive: Drive, jet: Option<Jet>) {
        assert!((0. ..=1.).contains(&drive.oxygen));
        let control = [
            self.material.capillary_mg_s,
            self.material.heat_transfer,
            drive.oxygen,
            self.material.column_mg,
            PITCH,
            SIDE as f32,
            self.weight_sum,
            DEPTH as f32,
            self.evaporation_limit_mg_s,
            self.net_heat_mj_mg,
            self.stripping_rate,
        ];
        queue.write_buffer(&self.control, 0, bytemuck::cast_slice(&control));
        let burner = Burner {
            center: self.center,
            radius: VENT_RADIUS,
            wind: drive.wind,
            fuel_rate: 0.,
            reaction_rate: self.reaction_rate,
            smoke_rate: 0.,
            thermal_lift: 18.,
            smoke_lift: 1.2,
        };
        self.gas.advance(device, queue, burner, Some(self), jet);
    }

    pub(super) fn exchange(&self, device: &Device, encoder: &mut CommandEncoder) -> &Buffer {
        let params = (0, &self.gas.params);
        let gas = (1, &self.products);
        let wick = (4, &self.state);
        let control = (5, &self.control);
        encoder.copy_buffer_to_buffer(&self.layer, 0, &self.prior, 0, self.layer.size());
        encoder.copy_buffer_to_buffer(&self.state, 0, &self.prior_state, 0, self.state.size());
        encoder.copy_buffer_to_buffer(&self.drops, 0, &self.previous_drops, 0, self.drops.size());
        self.feed.dispatch(device, encoder, 1, &[params, gas, (2, &self.volume), wick, control]);
        self.heat.dispatch(
            device,
            encoder,
            CELLS,
            &[params, (2, &self.volume), (3, &self.scratch), wick, control],
        );
        self.flow.dispatch(
            device,
            encoder,
            CELLS * DEPTH,
            &[params, (2, &self.scratch), (3, &self.volume), control],
        );
        self.runoff.dispatch(
            device,
            encoder,
            DROPS,
            &[params, control, (7, &self.drops), (8, &self.previous_drops)],
        );
        encoder.copy_buffer_to_buffer(&self.coating, 0, &self.prior_coating, 0, self.coating.size());
        self.deposit.dispatch(
            device,
            encoder,
            1,
            &[params, control, (7, &self.drops), (10, &self.coating)],
        );
        self.spill.dispatch(
            device,
            encoder,
            1,
            &[(3, &self.volume), control, (7, &self.drops), (9, &self.outlets)],
        );
        self.meniscus.dispatch(device, encoder, WALL, &[control, (7, &self.drops), (10, &self.coating)]);
        self.reconstruct.dispatch(
            device,
            encoder,
            CELLS,
            &[(2, &self.volume), control, (6, &self.layer)],
        );
        &self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{download, headless};

    #[test]
    #[ignore = "requires compute adapter"]
    fn spreading_jet_rolls_up_and_projects() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [48, 32, 32],
            spacing: [0.025; 3],
            dt: 1. / 192.,
            confinement: 3.,
            iterations: 31,
        };
        // Cold wick isolates momentum exchange from buoyancy.
        let cold = Material {
            wick_temperature_k: 293.,
            ..Material::default()
        };
        let mut candle = Candle::new(&device, domain, [0.92, 0.4, 0.32], cold);
        candle.set_wake(0.14, 27., 0.18, 0.08);
        let air = Drive {
            wind: [0.; 3],
            oxygen: 1.,
        };
        for tick in 0..44 {
            let mut jet = Jet {
                velocity: [-3., 0., 0.],
                radius: 0.08,
            };
            if tick >= 32 {
                jet.velocity = [0.; 3];
            }
            candle.step_with_jet(&device, &queue, air, Some(jet));
        }
        let gas = download::<[f32; 8]>(&device, &queue, candle.gas(), 48 * 32 * 32);
        let mut div = 0.;
        let mut residual = 0.;
        let mut positive = 0.0_f32;
        let mut negative = 0.0_f32;
        let mut inward = 0.0_f32;
        let row = 48;
        let plane = row * 32;
        for z in 3..29 {
            for y in 3..29 {
                for x in 3..45 {
                    let i = x + row * y + plane * z;
                    let cell = gas[i];
                    for value in cell {
                        assert!(value.is_finite());
                    }
                    div += cell[3].powi(2);
                    let flux = cell[0] - gas[i - 1][0] + cell[1] - gas[i - row][1]
                        + cell[2] - gas[i - plane][2];
                    residual += (flux / domain.spacing[0]).powi(2);
                    if x < 34 && y == 16 {
                        let curl = (gas[i + plane][0] - gas[i - plane][0]
                            - gas[i + 1][2] + gas[i - 1][2]) / (2. * domain.spacing[0]);
                        positive = positive.max(curl);
                        negative = negative.min(curl);
                        if z > 20 {
                            inward = inward.max(-cell[2]);
                        }
                    }
                }
            }
        }
        println!("wake curl {negative}..{positive}, inward {inward}, divergence ratio {}", (residual / div).sqrt());
        assert!(positive > 1. && negative < -1.);
        assert!(inward > 0.01);
        assert!(residual < div);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn wax_exchange_integrates_concentrations_over_cell_volume() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let air = Drive {
            wind: [0.1, 0., 0.57],
            oxygen: 1.,
        };
        for scale in [1_u32, 2] {
            let n = 16 * scale;
            let dx = 0.025 / scale as f32;
            let domain = Domain {
                size: [n; 3],
                spacing: [dx, dx, 2. * dx],
                dt: 1. / 192.,
                confinement: 3.2,
                iterations: 15,
            };
            let candle = Candle::new(&device, domain, [0.2, 0.2, 0.133], Material::default());
            for _ in 0..12 {
                candle.step(&device, &queue, air);
            }
            let count = n.pow(3) as usize;
            let gas = download::<[f32; 8]>(&device, &queue, candle.gas(), count);
            let products = download::<[f32; 4]>(&device, &queue, &candle.products, count);
            let wick = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
            let units = 1452. * f64::from(scale.pow(3));
            let mut vapor = 0.;
            let mut released = 0.;
            let mut heat = f64::from(wick.recovered_mj);
            for (cell, ledger) in gas.iter().zip(products) {
                vapor += f64::from(cell[6] + ledger[2] + ledger[3]) / units;
                released += f64::from(ledger[3]) * 40000. / units;
                heat += f64::from(cell[5] + ledger[0] + ledger[1]) * 40000. / (1.72 * units);
            }
            assert!(released > 1. && wick.recovered_mj > 0.);
            assert!((vapor - f64::from(wick.vaporized_mg)).abs() < 1e-6);
            assert!((heat - released).abs() < 0.000002 * released);
        }
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn coupled_candle_mass_and_cooling() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [32, 32, 40],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 3.2,
            iterations: 15,
        };
        let material = Material::default();
        let candle = Candle::new(&device, domain, [0.4, 0.4, 0.133], material);
        let mut initial = f64::from(material.prime_mg);
        for cell in download::<[f32; 4]>(&device, &queue, candle.wax().1, CELLS as usize) {
            initial += f64::from(cell[0]);
        }
        let mut peak_melt = 0_f32;
        let mut peak_flow = 0_f32;
        let mut last_melt = 0.;
        for step in 1..=672 {
            let wind = if (241..=265).contains(&step) {
                [1.6, 0., 0.57]
            } else {
                [0.1, 0., 0.57]
            };
            candle.step(
                &device,
                &queue,
                Drive {
                    wind,
                    oxygen: 1.,
                },
            );
            if step % 48 != 0 && step != 265 {
                continue;
            }
            let state = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
            let cells = download::<[f32; 4]>(&device, &queue, candle.wax().1, CELLS as usize);
            let mut mass = 0.;
            let mut melt = 0.;
            let mut moved = 0.;
            let mut max_specific = 0_f32;
            for c in &cells {
                mass += f64::from(c[0]);
                for value in c {
                    assert!(value.is_finite());
                }
                assert!(c[0] >= 0. && c[1] >= 0. && c[2] >= 0. && c[2] <= c[0]);
                max_specific = max_specific.max(c[1] / c[0].max(1e-8));
                melt += c[2];
                moved += (c[0] - material.column_mg).max(0.);
            }
            let drift = mass + f64::from(state.stored_mg + state.vaporized_mg) - initial;
            println!(
                "tick {step} melt {melt} flow {moved} drift {drift} max_specific {max_specific} {state:?}"
            );
            assert!(max_specific < 630.);
            assert!(drift.abs() < 0.001);
            let inventory = material.prime_mg + state.absorbed_mg - state.vaporized_mg;
            assert!((state.stored_mg - inventory).abs() < 0.001);
            if step == 240 {
                assert!(state.heat > 0.3 && state.injection > 0.);
                assert!(state.vaporized_mg > material.prime_mg && state.absorbed_mg > 0.);
                assert!(state.fiber_mg < 0.8);
                let plume = download::<[f32; 8]>(&device, &queue, candle.gas(), 32 * 32 * 40);
                assert!(plume.iter().any(|c| { c[2] > 0.57 && c[4] > 0. && c[5] > 0.35 && c[7] > 0. }));
            }
            if step >= 288 {
                assert_eq!(state.injection, 0.);
                assert!(state.temperature_k < 400.);
            }
            last_melt = melt;
            peak_flow = peak_flow.max(moved);
            peak_melt = peak_melt.max(melt);
        }
        assert!(peak_melt > 1. && last_melt < peak_melt * 0.3);
        assert!(peak_flow > 0.001);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn wax_energy_recession_and_runoff() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [32, 32, 40],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 3.2,
            iterations: 15,
        };
        let material = Material {
            rim_fill: 1.,
            ..Default::default()
        };
        let candle = Candle::new(&device, domain, [0.4, 0.4, 0.133], material);
        let mut initial = [0.; 2];
        let mut lowest = 2_f32;
        let mut airborne = false;
        let mut frozen = false;
        let mut recessed = false;
        let mut vertical = false;
        for step in 0..=672 {
            if step > 0 {
                let wind = if (220..=245).contains(&step) {
                    [1.6, 0., 0.57]
                } else {
                    [0.1, 0., 0.57]
                };
                candle.step(
                    &device,
                    &queue,
                    Drive {
                        wind,
                        oxygen: 1.,
                    },
                );
            }
            if step % 48 != 0 && step != 12 {
                continue;
            }
            let w = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
            let grid = download::<[f32; 4]>(&device, &queue, &candle.volume, (CELLS * DEPTH) as usize);
            let parcels = download::<[f32; 12]>(&device, &queue, candle.drops().1, DROPS as usize);
            let count = domain.size.into_iter().product::<u32>() as usize;
            let gas = download::<[f32; 8]>(&device, &queue, candle.gas(), count);
            let exhaust = download::<[f32; 4]>(&device, &queue, &candle.products, count);
            let mut mass = f64::from(w.stored_mg);
            let mut thermal = f64::from(
                (1.75 * w.fiber_mg + 2. * w.stored_mg) * (w.temperature_k - 293.)
                    + 180. * w.stored_mg
                    + w.ambient_mj
                    + w.exported_mj,
            );
            for c in &grid {
                for value in c {
                    assert!(value.is_finite() && *value >= 0.);
                }
                mass += f64::from(c[0]);
                thermal += f64::from(c[1]) + f64::from(c[2]);
                vertical |= c[3] > 0.001;
            }
            let film = download::<[f32; 4]>(&device, &queue, candle.coating().1, WALL as usize);
            let mut deposits = 0.;
            for c in film {
                deposits += f64::from(c[0]);
                thermal += f64::from(c[1]);
            }
            if step >= 240 {
                assert!(deposits > 0.1);
            }
            mass += deposits;
            let mut spill = 0.;
            for d in parcels {
                if d[3] == 0. {
                    continue;
                }
                for value in d {
                    assert!(value.is_finite());
                }
                assert!(d[2] >= 0. && d[7] >= 0.);
                if d[0].hypot(d[1]) < 0.99 {
                    assert!(d[2] >= 0.135);
                }
                spill += d[3];
                mass += f64::from(d[3]);
                thermal += f64::from(d[7]) + f64::from(d[8]);
                lowest = lowest.min(d[2]);
                airborne |= d[0].hypot(d[1]) > 0.49 && d[2] > 0.3;
                frozen |= d[7] <= 80. * d[3];
            }
            let mut reacted = 0.;
            for (cell, e) in gas.iter().zip(exhaust) {
                mass += (f64::from(cell[6]) + f64::from(e[2])) / 1452.;
                reacted += f64::from(e[3]) / 1452.;
                thermal +=
                    (f64::from(cell[5]) + f64::from(e[0]) + f64::from(e[1])) * (40000. / (1452. * 1.72));
            }
            mass += reacted;
            if step == 0 {
                initial = [mass, thermal];
            }
            let released = 40000. * reacted;
            let error = thermal - initial[1] - released;
            let drift = mass - initial[0];
            let surface = download::<[f32; 4]>(&device, &queue, candle.wax().1, CELLS as usize);
            let center = surface[CELLS as usize / 2];
            recessed |= center[0] - center[2] < material.column_mg * 0.85 && center[3] < -0.001;
            println!(
                "balance {step} spill {spill} min_z {lowest} drift {drift} released {released} error {error} tip {} center {center:?} deposits {deposits}",
                w.tip_offset
            );
            assert!(error.abs() < 0.003 + 0.000002 * released);
            assert!(drift.abs() < 0.001);
            assert!((w.char_mg + w.fiber_mg - 0.8).abs() < 0.0001);
            if step >= 240 {
                assert!(w.tip_offset < -0.005);
            }
        }
        assert!(vertical && recessed);
        assert!(lowest < 0.5 && airborne && frozen, "z={lowest} airborne={airborne} frozen={frozen}");
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn extinction_vents_a_finite_tracer_without_reignition() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [32, 32, 40],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 3.2,
            iterations: 15,
        };
        let candle = Candle::new(&device, domain, [0.4, 0.4, 0.133], Material::default());
        let mut samples = Vec::new();
        for tick in 1..=480 {
            let wind = if (193..=217).contains(&tick) {
                [1.6, 0., 0.57]
            } else {
                [0.1, 0., 0.57]
            };
            candle.step(
                &device,
                &queue,
                Drive {
                    wind,
                    oxygen: 1.,
                },
            );
            if [192, 217, 240, 288, 384, 480].contains(&tick) {
                let w = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
                let total = w.retained_smoke + w.released_smoke + w.oxidized_smoke;
                let generated = 1.8 * w.vaporized_mg + 9. * w.char_mg;
                assert!((total - generated).abs() < 0.0001);
                assert!(w.retained_smoke >= 0. && (0. ..=1.).contains(&w.ember));
                println!("tick {tick} pilot {} vent {} ember {}", w.ignition, w.smoke_rate, w.ember);
                samples.push(w);
            }
        }
        assert!(samples[0].ignition > 0.9 && samples[0].injection > 0.);
        assert!(samples[1].ember > 0. && samples[1].smoke_rate > 0.);
        for state in &samples[2..] {
            assert_eq!(state.ignition, 0.);
            assert_eq!(state.injection, 0.);
        }
        for pair in samples[2..].windows(2) {
            assert!(pair[0].smoke_rate > pair[1].smoke_rate);
            assert!(pair[0].ember > pair[1].ember);
        }
        assert!(samples[5].smoke_rate < 0.03 * samples[2].smoke_rate);
        // With a longer optical response the glowing tip should still
        // be fading after the wet reservoir is cold.
        assert!(samples[3].ember > 0.1);
        assert!(samples[5].ember < 0.001);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn spent_wick_cannot_feed_or_reignite() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [16, 16, 20],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 3.2,
            iterations: 8,
        };
        let candle = Candle::new(&device, domain, [0.2, 0.2, 0.133], Material::default());
        let mut wick = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
        wick.fiber_mg = 0.0001;
        queue.write_buffer(candle.wick(), 0, bytemuck::bytes_of(&wick));
        let air = Drive {
            wind: [0., 0., 0.57],
            oxygen: 1.,
        };
        candle.step(&device, &queue, air);
        let spent = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
        assert_eq!(spent.fiber_mg, 0.);
        assert_eq!(spent.ignition, 0.);
        assert_eq!(spent.char_mg, wick.fiber_mg);
        candle.step(&device, &queue, air);
        let next = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
        assert_eq!(next.injection, 0.);
        assert_eq!(next.stored_mg, spent.stored_mg);
        assert!(next.temperature_k.is_finite());
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn vapor_requires_heat_oxygen_and_resupply() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let domain = Domain {
            size: [24, 24, 32],
            spacing: [0.025, 0.025, 0.05],
            dt: 1. / 96.,
            confinement: 3.2,
            iterations: 15,
        };
        for (temp, oxygen, transfer, capillary) in
            [(293., 1., 1., 2.4), (740., 0., 1., 2.4), (740., 1., 0., 2.4), (740., 1., 1., 0.)]
        {
            let material = Material {
                prime_mg: 0.45,
                wick_temperature_k: temp,
                heat_transfer: transfer,
                capillary_mg_s: capillary,
                ..Default::default()
            };
            let candle = Candle::new(&device, domain, [0.3, 0.3, 0.133], material);
            let mut melted = false;
            for i in 1..=144 {
                candle.step(
                    &device,
                    &queue,
                    Drive {
                        wind: [0., 0., 0.57],
                        oxygen,
                    },
                );
                if i == 24 {
                    let gas = download::<[f32; 8]>(&device, &queue, candle.gas(), 24 * 24 * 32);
                    let hot = gas.iter().any(|c| c[5] > 0.1);
                    assert_eq!(hot, temp > 293. && oxygen > 0.);
                    let wax = download::<[f32; 4]>(&device, &queue, candle.wax().1, CELLS as usize);
                    melted = wax.iter().any(|c| c[2] > 0.);
                }
            }
            assert_eq!(melted, capillary == 0.);
            let state = download::<Wick>(&device, &queue, candle.wick(), 1)[0];
            println!(
                "temperature {temp} oxygen {oxygen} heating {transfer} capillary {capillary} {state:?}"
            );
            assert_eq!(state.absorbed_mg, 0.);
            assert!(state.vaporized_mg <= material.prime_mg + 1e-5);
            assert_eq!(state.injection, 0.);
            if temp == 293. {
                assert_eq!(state.vaporized_mg, 0.);
                assert_eq!(state.released_smoke, 0.);
                assert_eq!(state.ember, 0.);
            }
        }
    }
}
