//! Passive wax aerosol. The gas and wick remain the sources of momentum
//! and released mass. Markers preserve stretched filaments between steps.
use super::*;
#[path = "diagnostics.rs"]
mod diagnostics;
pub use diagnostics::MistSnapshot;
use impulse_fields::combustion::wake::refinement::{Refinement, RefinementSettings};

const SLOTS: u32 = 256 * 4096;
const SHAPE: [u32; 3] = [320, 64, 192];
const CELLS_OUT: u32 = SHAPE[0] * SHAPE[1] * SHAPE[2];
const BRICKS: u32 = CELLS_OUT / 512;
const SHADER: &str = include_str!("mist.wgsl");

struct AdaptiveMist {
    level: Refinement,
    concentration: Buffer,
    measure: Kernel,
}

// Only these reference markers can influence adaptive block selection
// during a frozen-velocity replay. The observed bank remains passive.
struct ReplayDriver {
    markers: Buffer,
    branches: Buffer,
    dispersion: f32,
    anisotropy: f32,
}

pub struct Mist {
    driver: Option<ReplayDriver>,
    started: bool,
    adaptive: Option<AdaptiveMist>,
    empty_map: Buffer,
    empty_field: Buffer,
    condensation: [f32; 2],
    dispersion: f32,
    anisotropy: f32,
    wake: impulse_fields::combustion::wake::Wake,
    walls: Buffer,
    markers: Buffer,
    branches: Buffer,
    density: Buffer,
    population: Buffer,
    integrate: Kernel,
    deposit: Kernel,
    pack: Kernel,
    bound: Kernel,
    extent: [f32; 3],
    tip: [f32; 3],
    dt: f32,
    tick: u32,
    crossflow: f32,
    vent_lift: f32,
    aerosol_yield: f32,
    sheet: [f32; 4],
    gather_mass: Kernel,
    saturation: Kernel,
}

impl Mist {
    /// The input is 128³, with cell velocities stored at positive faces.
    /// Tip position and grid extent use Impulse units.
    pub fn new(device: &Device, extent: [f32; 3], tip: [f32; 3], dt: f32) -> Result<Self> {
        ensure!(dt.is_finite() && dt > 0.);
        for (span, center) in extent.into_iter().zip(tip) {
            ensure!(span.is_finite() && (0.0..span).contains(&center));
        }
        Ok(Self {
            driver: None,
            started: false,
            adaptive: None,
            empty_map: upload(device, &[0_u32]),
            empty_field: upload(device, &[[0_f32; 4]]),
            condensation: [0.19, 28.],
            dispersion: 0.,
            anisotropy: 0.,
            wake: impulse_fields::combustion::wake::Wake::new(device, extent, dt),
            walls: upload(device, &[[0_f32; 4]; 2]),
            markers: storage(device, u64::from(SLOTS) * 112, BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?,
            branches: storage(device, u64::from(SLOTS) * 64, BufferUsages::COPY_DST)?,
            density: storage(device, u64::from(CELLS_OUT) * 20, BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?,
            population: upload(device, &super::wax_optics::table()),
            integrate: Kernel::from_source(device, "integrate", SHADER),
            deposit: Kernel::from_source(device, "deposit", SHADER),
            pack: Kernel::from_source(device, "pack", SHADER),
            bound: Kernel::from_source(device, "bound", SHADER),
            extent,
            tip,
            dt,
            tick: 0,
            crossflow: 0.,
            vent_lift: 0.,
            aerosol_yield: 1.,
            sheet: [0.; 4],
            gather_mass: Kernel::from_source(device, "gather_mass", SHADER),
            saturation: Kernel::from_source(device, "saturation", SHADER),
        })
    }

    fn constants(&self, device: &Device, fraction: f32, extinction: f32) -> Buffer {
        self.constants_for(device, fraction, extinction, self.dispersion, self.anisotropy)
    }

    fn constants_for(
        &self,
        device: &Device,
        fraction: f32,
        extinction: f32,
        dispersion: f32,
        anisotropy: f32,
    ) -> Buffer {
        let [x, y, z] = self.tip;
        let [sx, sy, sz] = self.extent;
        device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Mist grid and time"),
            contents: bytemuck::cast_slice(&[
                x,
                y,
                z,
                self.dt,
                sx,
                sy,
                sz,
                self.tick as f32,
                fraction,
                extinction,
                self.crossflow,
                self.vent_lift,
                self.wake.vertical_range()[0],
                self.wake.vertical_range()[1],
                self.wake.vertical_range()[2],
                self.aerosol_yield,
                self.condensation[0],
                self.condensation[1],
                dispersion,
                anisotropy,
                self.sheet[0],
                self.sheet[1],
                self.sheet[2],
                self.sheet[3],
            ]),
            usage: BufferUsages::UNIFORM,
        })
    }

    /// Configure optional jet sources and a fixed cut-cell boundary before the first tick.
    pub fn configure_airflow(
        &mut self,
        device: &Device,
        sources: &athena_impulse::airflow::Airflow,
        wall: &athena_impulse::airflow::Boundary,
        bottom: f32,
    ) {
        self.adaptive = None;
        self.wake.configure(device, sources, wall, bottom);
        let mut geometry = Vec::new();
        for obstacle in &wall.solids {
            geometry.extend(obstacle.packed());
        }
        if geometry.is_empty() {
            geometry.resize(2, [0.; 4]);
        }
        self.walls = upload(device, &geometry);
    }

    /// Configure after the flow geometry and before the first tick.
    pub fn set_refinement(&mut self, device: &Device, settings: Option<RefinementSettings>) -> Result<()> {
        self.adaptive = if let Some(cfg) = settings {
            let bytes = self.wake.field().size() / 4;
            Some(AdaptiveMist {
                level: Refinement::new(device, &self.wake, cfg),
                concentration: storage(device, bytes, BufferUsages::COPY_DST)?,
                measure: Kernel::from_source(device, "measure_mist", SHADER),
            })
        } else {
            None
        };
        Ok(())
    }

    /// Run fine transport before pressure and return its face fluxes to the wake.
    pub fn enable_coupling(&mut self, device: &Device) -> Result<()> {
        let Some(active) = &mut self.adaptive else {
            anyhow::bail!("Coupling requires a configured refinement level");
        };
        active.level.enable_coupling(device);
        Ok(())
    }

    pub fn refinement_counts(&self, device: &Device, queue: &wgpu::Queue) -> Option<[u32; 4]> {
        self.adaptive.as_ref().map(|active| {
            active.level.requested(device, queue)
        })
    }

    /// Dimensionless strength of unresolved shear-driven marker dispersion.
    pub fn set_dispersion(&mut self, coefficient: f32) -> Result<()> {
        ensure!((0.0..=1.0).contains(&coefficient));
        self.dispersion = coefficient;
        Ok(())
    }

    /// Fraction of the source in thin layers, signed tilt and the
    /// strength of curvature transport and saturation concentration in
    /// tracer units per gas volume. Does not change released mass.
    pub fn set_sheet(&mut self, sheet: [f32; 4]) -> Result<()> {
        ensure!((0.0..=1.0).contains(&sheet[0]));
        ensure!((-1.0..=1.0).contains(&sheet[1]));
        ensure!((0.0..=2.0).contains(&sheet[2]));
        ensure!(sheet[3].is_finite() && sheet[3] >= 0.);
        self.sheet = sheet;
        Ok(())
    }

    /// Bias unresolved velocity innovations along the stretching sheet.
    /// Replay snapshots this coefficient when the driver is configured.
    pub fn set_anisotropy(&mut self, amount: f32) -> Result<()> {
        ensure!((0.0..=1.0).contains(&amount), "Invalid dispersion anisotropy");
        self.anisotropy = amount;
        Ok(())
    }

    /// Initial condensate fraction and low-liquid growth rate in inverse seconds.
    pub fn set_condensation(&mut self, fraction: f32, growth: f32) -> Result<()> {
        ensure!((0.0..=1.0).contains(&fraction) && growth.is_finite() && growth > 0.);
        self.condensation = [fraction, growth];
        Ok(())
    }

    /// Relative optical aerosol mass at birth. The wick's fuel budget is unchanged.
    pub fn set_aerosol_yield(&mut self, scale: f32) -> Result<()> {
        ensure!((0.0..=2.0).contains(&scale), "aerosol yield must be in [0, 2]");
        self.aerosol_yield = scale;
        Ok(())
    }

    /// Access the refined gas solver for optional particle and probe settings.
    pub fn wake_mut(&mut self) -> &mut impulse_fields::combustion::wake::Wake {
        &mut self.wake
    }

    /// Configure subgrid stress independently of the parent flame.
    pub fn set_turbulence(&mut self, model: impulse_fields::combustion::wake::Turbulence) {
        self.wake.set_turbulence(model);
    }

    /// Update the optional local forcing of the refined gas velocity.
    pub fn set_wake_rolls(&mut self, rolls: impulse_fields::combustion::wake::WakeRolls) {
        self.wake.set_rolls(rolls);
    }

    /// Additional crossflow felt by the exposed vapor and the height
    /// of the emitting fibers above the vapor inlet, in gas units.
    pub fn set_vent(&mut self, crossflow: f32, lift: f32) -> Result<()> {
        ensure!(crossflow.is_finite() && lift.is_finite());
        ensure!((0.0..self.extent[2]).contains(&(self.tip[2] + lift)));
        self.crossflow = crossflow;
        self.vent_lift = lift;
        Ok(())
    }

    /// Set before the first advance. Replay the gas history in lockstep,
    /// including its adaptive grid, using the original dispersion for feedback.
    /// The public snapshots and rendered volume use the observed dispersion.
    pub fn set_replay_driver(&mut self, device: &Device, dispersion: f32) -> Result<()> {
        ensure!((0.0..=1.0).contains(&dispersion), "Invalid reference dispersion");
        ensure!(!self.started && self.driver.is_none(), "Configure replay before stepping");
        self.driver = Some(ReplayDriver {
            markers: storage(device, self.markers.size(), BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?,
            branches: storage(device, self.branches.size(), BufferUsages::COPY_DST)?,
            dispersion,
            anisotropy: self.anisotropy,
        });
        Ok(())
    }

    /// Advance only at solver ticks. Reset history on rewind.
    pub fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        gas: &Buffer,
        wick: &Buffer,
        tick: u32,
    ) -> Result<()> {
        validate(gas, 128_u64.pow(3) * 32)?;
        validate(wick, 96)?;
        if tick == 0 {
            encoder.clear_buffer(&self.markers, 0, None);
            encoder.clear_buffer(&self.branches, 0, None);
            if let Some(driver) = &self.driver {
                encoder.clear_buffer(&driver.markers, 0, None);
                encoder.clear_buffer(&driver.branches, 0, None);
            }
        } else {
            ensure!(tick == self.tick + 1, "non-consecutive mist step");
        }
        self.started = true;
        self.tick = tick;
        let inputs = self.constants(device, 0., 0.);
        self.wake.set_time(tick as f32 * self.dt);
        let control = self.driver.as_ref().map(|driver| {
            let constants = self.constants_for(device, 0., 0., driver.dispersion, driver.anisotropy);
            (driver, constants)
        });
        let (map, fine) = if let Some(active) = &mut self.adaptive {
            encoder.clear_buffer(&active.concentration, 0, None);
            let reference = self.driver.as_ref().map_or(&self.markers, |driver| {
                &driver.markers
            });
            active.measure.run(
                device,
                encoder,
                SLOTS,
                &[(0, &inputs), (3, reference), (12, &active.concentration)],
            )?;
            if active.level.coupled() {
                self.wake.advance_coupled(
                    device, encoder, gas, tick == 0, &mut active.level, &active.concentration,
                );
            } else {
                self.wake.advance(device, encoder, gas, tick == 0);
                active.level.advance(device, encoder, &self.wake, &active.concentration, tick == 0);
            }
            active.level.buffers()
        } else {
            self.wake.advance(device, encoder, gas, tick == 0);
            (&self.empty_map, &self.empty_field)
        };
        // Both dispatches read the same projected faces, adaptive atlas,
        // parent gas and wick for this tick. Only marker storage is distinct.
        let advance_bank = |encoder: &mut CommandEncoder,
                            constants: &Buffer,
                            markers: &Buffer,
                            branches: &Buffer| {
            if self.sheet[3] > 0. {
                // Deposition clears this scratch again before each optical
                // sample. Rebuild per marker bank to isolate replay drivers.
                encoder.clear_buffer(&self.density, 0, Some(80 * 32 * 48 * 4));
                let resources = [(0, constants), (3, markers), (4, &self.density)];
                self.gather_mass.run(device, encoder, SLOTS, &resources)?;
                self.saturation.run(device, encoder, SLOTS, &resources)?;
            }
            self.integrate.run(
                device,
                encoder,
                SLOTS,
                &[
                    (0, constants),
                    (1, gas),
                    (2, wick),
                    (3, markers),
                    (8, self.wake.field()),
                    (10, branches),
                    (11, &self.walls),
                    (13, map),
                    (14, fine),
                ],
            )
        };
        if let Some((driver, reference)) = control {
            advance_bank(encoder, &reference, &driver.markers, &driver.branches)?;
        }
        advance_bank(encoder, &inputs, &self.markers, &self.branches)
    }

    fn deposit_at(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        constants: &Buffer,
    ) -> Result<()> {
        encoder.clear_buffer(&self.density, 0, None);
        self.deposit.run(
            device,
            encoder,
            SLOTS,
            &[(0, constants), (3, &self.markers), (4, &self.density), (9, &self.population), (10, &self.branches)],
        )?;
        Ok(())
    }

    /// Deposit interpolated positions, then rebuild all optical bounds. The
    /// immutable result can outlive both the marker and density buffers.
    pub fn reconstruct(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        original: ResidentVolume,
        fraction: f32,
        extinction: f32,
    ) -> Result<ResidentVolume> {
        ensure!(original.size == [128; 3]);
        ensure!(original.buffer.size() == (2 * 128_u64.pow(3) + 4098) * 16);
        ensure!((0.0..=1.).contains(&fraction) && extinction.is_finite() && extinction > 0.);
        let constants = self.constants(device, fraction, extinction);
        self.deposit_at(device, encoder, &constants)?;
        let bytes = u64::from(2 * CELLS_OUT + BRICKS + 2) * 16;
        let buffer = storage(device, bytes, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        let rate = storage(device, 4, BufferUsages::COPY_SRC | BufferUsages::COPY_DST)?;
        encoder.clear_buffer(&rate, 0, None);
        self.pack.run(
            device,
            encoder,
            CELLS_OUT,
            &[
                (0, &constants),
                (4, &self.density),
                (5, &original.buffer),
                (6, &buffer),
            ],
        )?;
        self.bound.run(device, encoder, BRICKS, &[(6, &buffer), (7, &rate)])?;
        encoder.copy_buffer_to_buffer(&rate, 0, &buffer, u64::from(CELLS_OUT) * 16, 4);
        encoder.copy_buffer_to_buffer(
            &original.buffer,
            original.buffer.size() - 16,
            &buffer,
            bytes - 16,
            16,
        );
        Ok(ResidentVolume {
            size: SHAPE,
            buffer,
            ..original
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use impulse_fields::compute::{download, headless};

    #[test]
    #[ignore = "requires compute adapter"]
    fn frozen_driver_has_private_history_and_resets_with_the_observer() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut mist = Mist::new(&device, [3.5, 1.6, 2.56], [3., 0.8, 0.5], 1. / 192.)?;
        assert!(mist.set_replay_driver(&device, f32::NAN).is_err());
        assert!(mist.set_anisotropy(f32::NAN).is_err());
        assert!(mist.set_anisotropy(1.01).is_err());
        mist.set_anisotropy(0.87)?;
        mist.set_replay_driver(&device, 0.76)?;
        mist.set_anisotropy(0.)?;
        assert_eq!(mist.driver.as_ref().unwrap().anisotropy, 0.87);
        mist.set_dispersion(0.)?;
        assert!(mist.set_replay_driver(&device, 0.5).is_err());
        let gas = storage(&device, 128_u64.pow(3) * 32, BufferUsages::empty())?;
        let mut feed = [[0_f32; 4]; 6];
        feed[2][3] = 1.;
        let wick = upload(&device, &feed);
        for round in 0..2 {
            let mut encoder = device.create_command_encoder(&Default::default());
            mist.advance(&device, &mut encoder, &gas, &wick, 0)?;
            if round == 0 {
                encoder.clear_buffer(&mist.markers, 0, None);
            }
            queue.submit([encoder.finish()]);
            let baseline = mist.driver.as_ref().unwrap();
            let observed = download::<[f32; 28]>(&device, &queue, &mist.markers, 4096);
            let reference = download::<[f32; 28]>(&device, &queue, &baseline.markers, 4096);
            assert!(reference[0][7] > 0.);
            if round == 0 {
                assert_eq!(observed[0][7], 0.);
            } else {
                assert_eq!(observed[0][7], reference[0][7]);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn fast_marker_stops_at_a_subcell_obstacle() -> Result<()> {
        use athena_impulse::airflow::{Obstacle, Point};

        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut mist = Mist::new(&device, [3.5, 1.6, 2.56], [3., 0.8, 0.5], 0.01)?;
        mist.set_vent(5., 0.)?;
        let obstacle = Obstacle::Sphere {
            center: Point::new(3.025, 0.8, 0.5),
            radius: 0.003,
        };
        let walls = upload(&device, &obstacle.packed());
        let mut rows = vec![[0_f32; 28]; 8192];
        rows[4096][3..8].copy_from_slice(&[0.25, 3., 0.8, 0.5, 1.]);
        rows[4097] = rows[4096];
        rows[4097][5] = 0.9;
        let source = impulse_fields::compute::upload(&device, &rows);
        let gas = storage(&device, 128_u64.pow(3) * 32, BufferUsages::empty())?;
        let wake = storage(&device, 256 * 80 * 112 * 16, BufferUsages::empty())?;
        let wick = upload(&device, &[[0_f32; 4]; 6]);
        let constants = mist.constants(&device, 0., 1.);
        let mut encoder = device.create_command_encoder(&Default::default());
        mist.integrate.run(
            &device,
            &mut encoder,
            8192,
            &[
                (0, &constants),
                (1, &gas),
                (2, &wick),
                (3, &source),
                (8, &wake),
                (10, &mist.branches),
                (11, &walls),
                (13, &mist.empty_map),
                (14, &mist.empty_field),
            ],
        )?;
        queue.submit([encoder.finish()]);
        let output = download::<[f32; 28]>(&device, &queue, &source, 4098);
        assert!((output[4096][4] - 3.022).abs() < 2e-6);
        assert!((output[4097][4] - 3.05).abs() < 2e-6);
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn shear_dispersion_preserves_mass_and_replays_in_pairs() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut mist = Mist::new(&device, [3.5, 1.6, 2.56], [3., 0.8, 0.5], 1. / 192.)?;
        assert!(mist.set_dispersion(f32::NAN).is_err());
        assert!(mist.set_dispersion(-1.).is_err());
        mist.set_dispersion(0.68)?;
        let mut rows = vec![[0_f32; 28]; 8192];
        for row in &mut rows[4096..] {
            row[3..8].copy_from_slice(&[0.25, 3., 0.8, 0.5, 1.]);
        }
        let mut field = vec![[0_f32;4]; 256*80*112];
        let gas = storage(&device, 128_u64.pow(3) * 32, BufferUsages::empty())?;
        let wick = storage(&device, 96, BufferUsages::empty())?;
        let run = |field: &[[f32; 4]], amount: f32| -> Result<Vec<[f32; 28]>> {
            let wake = upload(&device, field);
            let source = impulse_fields::compute::upload(&device, &rows);
            let constants = mist.constants_for(&device, 0., 1., mist.dispersion, amount);
            let mut encoder = device.create_command_encoder(&Default::default());
            mist.integrate.run(
                &device, &mut encoder, 8192,
                &[
                    (0, &constants), (1, &gas), (2, &wick), (3, &source),
                    (8, &wake), (10, &mist.branches), (11, &mist.walls),
                    (13, &mist.empty_map), (14, &mist.empty_field),
                ],
            )?;
            queue.submit([encoder.finish()]);
            Ok(download(&device, &queue, &source, 8192))
        };
        let still = run(&field, 1.)?;
        assert_eq!(still[4096][4..8], rows[4096][4..8]);
        for (i,row) in field.iter_mut().enumerate() {
            row[0] = 0.25 * ((i/256%80) as f32 - 39.5);
        }
        let isotropic = run(&field, 0.)?;
        let moving = run(&field, 1.)?;
        assert_eq!(moving, run(&field, 1.)?);
        // Positive xy shear stretches (1, 1, 0) and compresses (1, -1, 0).
        let mut along = 0.;
        let mut across = 0.;
        let mut isotropic_energy = 0.;
        for (a, b) in moving[4096..].iter().zip(&isotropic[4096..]) {
            along += (a[23] + a[27]).powi(2);
            across += (a[23] - a[27]).powi(2);
            isotropic_energy += b[23].powi(2) + b[27].powi(2) + b[15].powi(2);
        }
        assert!(along > 1.3 * across);
        let mut energy = 0.;
        for pair in moving[4096..].chunks_exact(2) {
            assert_eq!(pair[0][7], 1.);
            assert_eq!(pair[1][7], 1.);
            for j in [23,27,15] {
                assert_eq!(pair[0][j], -pair[1][j]);
                energy += pair[0][j].powi(2) + pair[1][j].powi(2);
            }
        }
        assert!(energy > 1.);
        assert!((energy / isotropic_energy - 1.).abs() < 0.03);
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn stretching_sheet_splits_without_moving_its_center_or_adding_mass() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mist = Mist::new(&device, [3.5, 1.6, 2.56], [3.03, 0.8, 0.513], 1. / 120.)?;
        let voxel = [3.5 / 320., 1.6 / 64., 2.56 / 192.];
        // Tick zero replaces only batch zero. Seed batch one with a
        // stretched marker and an isotropic, optically silent control.
        let mut rows = vec![[0_f32; 28]; 8192];
        let row = &mut rows[4096];
        for k in 0..3 {
            row[k + 4] = voxel[k] * 24.5;
        }
        row[3] = 0.25;
        row[7] = voxel[0] * voxel[1] * voxel[2];
        row[8] = 1.;
        row[9] = 1.;
        row[20] = 0.33;
        row[22] = -0.33;
        rows[4097] = rows[4096];
        rows[4097][7] = 1e-20;
        rows[4097][20] = 0.;
        rows[4097][22] = 0.;
        let source = upload(&device, &rows);
        let branches = storage(&device, 8192 * 64, BufferUsages::COPY_SRC)?;
        let gas = storage(&device, 128_u64.pow(3) * 32, BufferUsages::empty())?;
        let wake = storage(&device, 256 * 80 * 112 * 16, BufferUsages::empty())?;
        let wick = upload(&device, &[[0_f32; 4]; 6]);
        let mut encoder = device.create_command_encoder(&Default::default());
        let constants = mist.constants(&device, 0., 1.);
        mist.integrate.run(
            &device,
            &mut encoder,
            8192,
            &[
                (0, &constants),
                (1, &gas),
                (2, &wick),
                (3, &source),
                (8, &wake),
                (10, &branches),
                (11, &mist.walls),
                (13, &mist.empty_map),
                (14, &mist.empty_field),
            ],
        )?;
        queue.submit([encoder.finish()]);
        let history = download::<[f32; 16]>(&device, &queue, &branches, 4098);
        assert_eq!(history[4097], [0.; 16]);
        let split = history[4096];
        assert_eq!(split[..4], [0.; 4]);
        assert!(split[4] > 0.5 * voxel[0] && split[7] > 0.3);
        assert_eq!(split[5..7], [0.; 2]);

        let density =
            storage(&device, mist.density.size(), BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?;
        for fraction in [0., 0.5, 1.] {
            let params = mist.constants(&device, fraction, 1.);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&density, 0, None);
            mist.deposit.run(
                &device,
                &mut encoder,
                8192,
                &[(0, &params), (3, &source), (4, &density), (9, &mist.population), (10, &branches)],
            )?;
            queue.submit([encoder.finish()]);
            let mass = download::<u32>(&device, &queue, &density, CELLS_OUT as usize);
            let sum = mass.iter().sum::<u32>() as f32;
            let expected = 2097152. * (-0.51 * (0.25 + fraction * mist.dt)).exp();
            assert!((sum - expected).abs() < 2.);
            let center = 24 + 320 * (24 + 64 * 24);
            for stride in [1, 320, 320 * 64] {
                assert!(mass[center - stride].abs_diff(mass[center + stride]) < 8);
            }
            assert_eq!(mass[center + 2] > 0, fraction == 1.);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn curved_satellites_respond_to_even_velocity_and_reject_translation() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut mist = Mist::new(&device, [2.56, 1.6, 2.24], [1., 0.8, 0.5], 1. / 192.)?;
        mist.set_sheet([0.8, 0., 1., 0.])?;
        let mut rows = vec![[0_f32; 28]; 8192];
        rows[4096][3..8].copy_from_slice(&[0.1, 1.285, 0.8, 0.68, 1e-8]);
        rows[4096][20] = 0.33;
        rows[4096][22] = -0.33;
        let mut history = vec![[0_f32; 16]; 8192];
        history[4096][4] = 0.006;
        history[4096][7] = 1.;
        let gas = storage(&device, 128_u64.pow(3) * 32, BufferUsages::empty())?;
        let wick = storage(&device, 96, BufferUsages::empty())?;
        let constants = mist.constants(&device, 0., 1.);
        for curvature in [0., 0.5, -0.5] {
            let mut field = vec![[0_f32; 4]; 256 * 80 * 112];
            for (i, face) in field.iter_mut().enumerate() {
                let x = ((i % 256) as f32 - 128.).clamp(-1., 1.);
                face[2] = 0.2 + curvature * x * x;
            }
            let wake = upload(&device, &field);
            let source = upload(&device, &rows);
            let branches = upload(&device, &history);
            let mut encoder = device.create_command_encoder(&Default::default());
            mist.integrate.run(
                &device,
                &mut encoder,
                8192,
                &[
                    (0, &constants),
                    (1, &gas),
                    (2, &wick),
                    (3, &source),
                    (8, &wake),
                    (10, &branches),
                    (11, &mist.walls),
                    (13, &mist.empty_map),
                    (14, &mist.empty_field),
                ],
            )?;
            queue.submit([encoder.finish()]);
            let result = download::<[f32; 16]>(&device, &queue, &branches, 4097);
            let bow = result[4096][14];
            assert!((bow - 0.6 * curvature * mist.dt).abs() < 1e-6);
            assert_eq!(result[4096][8..11], [0.; 3]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn mixed_air_limits_condensation_and_preserves_total_tracer() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut mist = Mist::new(&device, [4., 1.6, 2.4], [3., 0.8, 0.5], 1. / 192.)?;
        assert!(mist.set_sheet([0., 0., f32::NAN, 0.]).is_err());
        assert!(mist.set_sheet([0., 0., 0., -1.]).is_err());
        mist.set_sheet([0.8, 0.2, 1., 0.001])?;
        let mut rows = vec![[0_f32; 28]; 8192];
        let mass = 0.001 * 0.05_f32.powi(3);
        // Slot zero will be recycled. Its old contents must not affect
        // concentration. At a lattice center the dense parcel retains 75%.
        for (slot, x, amount) in [(0, 1.025, 50.), (4096, 1.025, 0.5), (4097, 2.025, 4.)] {
            rows[slot][3..8].copy_from_slice(&[0.2, x, 0.825, 0.625, amount * mass]);
            rows[slot][9] = 0.8;
        }
        let source = upload(&device, &rows);
        let scratch = storage(&device, 80 * 32 * 48 * 4, BufferUsages::COPY_SRC)?;
        let constants = mist.constants(&device, 0., 1.);
        let mut encoder = device.create_command_encoder(&Default::default());
        let resources = [(0, &constants), (3, &source), (4, &scratch)];
        mist.gather_mass.run(&device, &mut encoder, 8192, &resources)?;
        mist.saturation.run(&device, &mut encoder, 8192, &resources)?;
        queue.submit([encoder.finish()]);
        let sampled = download::<[f32; 28]>(&device, &queue, &source, 4098);
        assert_eq!(sampled[4096][19], 0.);
        assert!((sampled[4097][19] - 0.75).abs() < 0.001);
        let sum = download::<u32>(&device, &queue, &scratch, 80 * 32 * 48).iter().sum::<u32>();
        assert!((sum as f32 - 4.5 * mass * 137438953472.).abs() < 1.1);
        for slot in [4096, 4097] {
            assert_eq!(sampled[slot][7], rows[slot][7]);
            assert_eq!(sampled[slot][9], rows[slot][9]);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn condensate_relaxes_without_changing_released_mass() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let dt = 1. / 192.;
        let mut mist = Mist::new(&device, [3.5, 1.6, 2.56], [3.03, 0.8, 0.513], dt)?;
        mist.markers =
            storage(&device, mist.markers.size(), BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?;
        let mut feed = [[0_f32; 4]; 6];
        feed[1][1] = 293.;
        feed[2][3] = 1.;
        let cold = upload(&device, &feed);
        feed[1][1] = 773.;
        let hot = upload(&device, &feed);
        let gas = upload(&device, &vec![[0_f32; 8]; 128_usize.pow(3)]);
        let mut released = |wick| -> Result<Vec<[f32; 28]>> {
            let mut encoder = device.create_command_encoder(&Default::default());
            mist.advance(&device, &mut encoder, &gas, wick, 0)?;
            queue.submit([encoder.finish()]);
            Ok(download(&device, &queue, &mist.markers, 4096))
        };
        let cooled = released(&cold)?;
        let heated = released(&hot)?;
        let mut inventory = 0_f64;
        for (a, b) in cooled.iter().zip(&heated) {
            assert_eq!(a[7], b[7]);
            assert!(a[9] >= a[8] && b[9] <= b[8]);
            assert!(a[9] <= 1. && b[9] >= 0.);
            assert!((a[3] + a[11] - dt).abs() < 1e-8);
            inventory += f64::from(a[7]);
        }
        let expected = f64::from(dt) * 0.000059291;
        assert!((inventory / expected - 1.).abs() < 1e-5);
        assert!(cooled[0][9] > heated[0][9]);
        assert!(mist.set_aerosol_yield(f32::NAN).is_err());
        mist.set_aerosol_yield(1.4)?;
        let mut encoder = device.create_command_encoder(&Default::default());
        mist.advance(&device, &mut encoder, &gas, &cold, 0)?;
        queue.submit([encoder.finish()]);
        let more = download::<[f32; 28]>(&device, &queue, &mist.markers, 4096);
        for (old, new) in cooled.iter().zip(&more) {
            assert!((new[7] / old[7] - 1.4).abs() < 1e-5);
            assert_eq!(&new[..7], &old[..7]);
            assert_eq!(&new[8..], &old[8..]);
        }
        assert!(mist.set_condensation(-1., 12.).is_err());
        assert!(mist.set_condensation(0.1, f32::NAN).is_err());
        mist.set_condensation(0.075, 12.)?;
        let mut encoder = device.create_command_encoder(&Default::default());
        mist.advance(&device, &mut encoder, &gas, &cold, 0)?;
        queue.submit([encoder.finish()]);
        let delayed = download::<[f32; 28]>(&device, &queue, &mist.markers, 4096);
        for (fast, slow) in more.iter().zip(&delayed) {
            assert_eq!(&fast[..8], &slow[..8]);
            assert_eq!(slow[8], 0.075);
            assert!(slow[9] >= slow[8] && slow[9] < fast[9]);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires compute adapter"]
    fn anisotropic_deposition_conserves_mass_across_the_shutter() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mist = Mist::new(&device, [3.5, 1.6, 2.56], [3.03, 0.8, 0.513], 1. / 192.)?;
        let mut markers = [[0_f32; 28]; 128];
        let row = &mut markers[0];
        let voxel = [3.5 / 320., 1.6 / 64., 2.56 / 192.];
        for k in 0..3 {
            row[k] = voxel[k] * 24.5;
            row[k + 4] = row[k];
        }
        row[3] = 0.25;
        row[7] = voxel[0] * voxel[1] * voxel[2];
        row[8] = 0.5;
        row[9] = 0.5;
        // Exchange principal axes in the middle of the shutter.
        row[12] = 0.32;
        row[14] = -0.32;
        row[20] = -0.32;
        row[22] = 0.32;
        let starting_age = row[3];
        let source = upload(&device, &markers);
        let density =
            storage(&device, mist.density.size(), BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?;
        for fraction in [0., 0.5, 1.] {
            let params = mist.constants(&device, fraction, 1.);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&density, 0, None);
            mist.deposit.run(
                &device,
                &mut encoder,
                128,
                &[(0, &params), (3, &source), (4, &density), (9, &mist.population), (10, &mist.branches)],
            )?;
            queue.submit([encoder.finish()]);
            let cells = download::<u32>(&device, &queue, &density, CELLS_OUT as usize * 5);
            let (mass, bands) = cells.split_at(CELLS_OUT as usize);
            let sum = mass.iter().sum::<u32>() as f32;
            let age = starting_age - (1. - fraction) * mist.dt;
            let expected = 2097152. * 0.5 * (-0.51 * age).exp();
            assert!((sum - expected).abs() < 2.);
            let [red, green, blue, phase] = super::super::wax_optics::table()[32];
            let coefficients = [red, green, blue, phase * (red + green + blue) / 3.];
            for (channel, response) in bands.chunks_exact(CELLS_OUT as usize).zip(coefficients) {
                let integrated = channel.iter().sum::<u32>() as f32;
                assert!((integrated - response * sum).abs() < 2.);
            }
            let center = 24 + 320 * (24 + 64 * 24);
            let x = mass[center + 1];
            let z = mass[center + 320 * 64];
            if fraction == 0.5 {
                assert!(x.abs_diff(z) < 4);
            } else {
                assert_eq!(x > z, fraction == 0.);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn overlapping_droplet_populations_add_their_own_spectra() -> Result<()> {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mist = Mist::new(&device, [3.5, 1.6, 2.56], [3.03, 0.8, 0.513], 1. / 192.)?;
        let mut markers = [[0_f32; 28]; 128];
        let lut = super::super::wax_optics::table();
        let mut expected = [0_f32; 4];
        for (marker, bin) in markers.iter_mut().zip([8, 64]) {
            let fraction = bin as f32 / 64.;
            for axis in 0..3 {
                marker[axis] = mist.extent[axis] * 0.5;
                marker[axis + 4] = marker[axis];
            }
            marker[3] = 0.25;
            let cell = 3.5 * 1.6 * 2.56 / CELLS_OUT as f32;
            marker[7] = cell / fraction;
            marker[8] = fraction;
            marker[9] = fraction;
            let [r, g, b, phase] = lut[bin];
            for (sum, value) in expected.iter_mut().zip([r, g, b, phase * (r + g + b) / 3.]) {
                *sum += value;
            }
        }
        let source = upload(&device, &markers);
        let density =
            storage(&device, mist.density.size(), BufferUsages::COPY_DST | BufferUsages::COPY_SRC)?;
        let params = mist.constants(&device, 1., 1.);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&density, 0, None);
        mist.deposit.run(
            &device,
            &mut encoder,
            128,
            &[(0, &params), (3, &source), (4, &density), (9, &mist.population), (10, &mist.branches)],
        )?;
        queue.submit([encoder.finish()]);
        let cells = download::<u32>(&device, &queue, &density, CELLS_OUT as usize * 5);
        let mut channels = cells.chunks_exact(CELLS_OUT as usize);
        let mass = channels.next().unwrap().iter().sum::<u32>() as f32;
        for (values, reference) in channels.zip(expected) {
            let observed = values.iter().sum::<u32>() as f32 / mass;
            assert!((observed - 0.5 * reference).abs() < 2e-6);
        }
        Ok(())
    }
}
