//! One-way refinement of the wake above a cooling source. The parent
//! provides the open boundaries and relaxes the interior on a finite time scale.
use super::{Kernel, storage, wake_pressure::Pressure};
pub use super::wake_pressure::PressureSettings;
use athena_impulse::airflow::{Airflow, Boundary};
use wgpu::{Buffer, CommandEncoder, Device, util::DeviceExt};

pub mod refinement;
mod vortex;
pub use vortex::VortexSettings;

// vec4 rows in the shared WGSL WakeParams uniform.
const WAKE_ROWS: usize = 28;
const CELLS: u32 = 256 * 80 * 112;
const SOURCE: &str = concat!(
    include_str!("../../../../gas/wake.wgsl"),
    "\n",
    include_str!("../../../../gas/wake_les.wgsl"),
    "\n",
    include_str!("../../../../gas/wake_vortex.wgsl"),
    "\n",
    include_str!("../../../../airflow/airflow.wgsl"),
);

/// Gaussian stream functions in the x-z plane, centered on the depth midplane.
/// Each row is [x, z, radius, signed circulation amplitude] in solver units.
pub type WakeRolls = [[f32; 4]; 6];

/// Algebraic large eddy closures. Coefficients multiply the geometric
/// mean of the cell widths. Off retains the original wake integrator.
#[derive(Clone, Copy, Debug, Default)]
pub enum Turbulence {
    #[default]
    Off,
    Smagorinsky {
        cs: f32,
    },
    Wale {
        cw: f32,
    },
}

impl Turbulence {
    fn packed(self) -> f32 {
        let coefficient = match self {
            Self::Off => {
                return 0.;
            }
            Self::Smagorinsky { cs } => cs,
            Self::Wale { cw } => cw,
        };
        assert!(coefficient.is_finite() && coefficient > 0. && coefficient <= 1.);
        match self {
            Self::Wale { .. } => -coefficient,
            _ => coefficient,
        }
    }
}

/// Axis of a spreading updraft in gas coordinates. Slope is horizontal
/// displacement per unit rise. Acceleration is a source of momentum only.
#[derive(Clone, Copy, Debug)]
pub struct Plume {
    pub origin: [f32; 3],
    pub radius: f32,
    pub slope: [f32; 2],
    pub spread: f32,
    pub acceleration: f32,
    /// Signed streamwise pair strength relative to the core acceleration.
    pub roll_ratio: f32,
}

pub struct Wake {
    plume: Option<Plume>,
    particles: Option<vortex::Vortices>,
    dye: Option<vortex::Dye>,
    viscosity: Kernel,
    diffuse: Kernel,
    closure: f32,
    confinement: f32,
    breakdown: [f32; 2],
    rolls: WakeRolls,
    span: [f32; 3],
    bottom: f32,
    layers: u32,
    time: f32,
    forcing: [[f32; 4]; 16],
    source_count: usize,
    faces: Buffer,
    curl: Kernel,
    vortices: Buffer,
    predict: Kernel,
    predicted: Buffer,
    advect: Kernel,
    divergence: Kernel,
    project: Kernel,
    velocity: Buffer,
    trial: Buffer,
    pressure: Pressure,
    spacing: [f32; 3],
    dt: f32,
}

impl Wake {
    pub fn new(device: &Device, span: [f32; 3], dt: f32) -> Self {
        let bytes = u64::from(CELLS) * 16;
        assert!(dt > 0. && dt.is_finite());
        for length in span {
            assert!(length.is_finite() && length > 0.);
        }
        let spacing = [span[0] / 256., span[1] / 160., span[2] / 224.];
        Self {
            particles: None,
            dye: None,
            viscosity: Kernel::new(device, SOURCE, "viscosity"),
            diffuse: Kernel::new(device, SOURCE, "diffuse"),
            closure: 0.,
            confinement: 1.,
            breakdown: [0.; 2],
            plume: None,
            rolls: [[0.; 4]; 6],
            span,
            bottom: span[2] / 8.,
            layers: 112,
            time: 0.,
            forcing: [[0.; 4]; 16],
            source_count: 0,
            faces: crate::compute::upload(device, &[[1_f32; 4]]),
            curl: Kernel::new(device, SOURCE, "curl"),
            vortices: storage(device, bytes),
            predict: Kernel::new(device, SOURCE, "predict"),
            predicted: storage(device, bytes),
            advect: Kernel::new(device, SOURCE, "advect"),
            divergence: Kernel::new(device, SOURCE, "divergence"),
            project: Kernel::new(device, SOURCE, "project"),
            velocity: storage(device, bytes),
            trial: storage(device, bytes),
            pressure: Pressure::new(device, [256, 80, 112], spacing, &[[1.; 4]]),
            spacing,
            dt,
        }
    }

    /// Controls are accelerations integrated at solver ticks before projection.
    pub fn set_rolls(&mut self, rolls: WakeRolls) {
        for row in rolls {
            for value in row {
                assert!(value.is_finite());
            }
            assert!(row[2] > 0. || row[3] == 0.);
        }
        self.rolls = rolls;
    }

    /// Bake the stationary wall apertures once, before stepping the wake.
    /// The top stays at 5/8 of the parent height.
    pub fn configure(&mut self, device: &Device, air: &Airflow, wall: &Boundary, bottom: f32) {
        assert!(bottom.is_finite() && bottom < self.span[2] * 0.625);
        assert!(air.sources().len() <= 4);
        wall.validate();
        self.source_count = air.sources().len();
        for (dest, source) in self.forcing.chunks_exact_mut(4).zip(air.sources()) {
            dest.copy_from_slice(&source.packed());
        }
        // Extend down by whole layers so that fitting a floor never
        // stretches the original cells or shifts their upper faces.
        let top = self.span[2] * 0.625;
        let layers = ((top - bottom) / self.spacing[2]).ceil() as u32;
        assert!((8..=256).contains(&layers));
        if layers != self.layers {
            let bytes = u64::from(layers) * 256 * 80 * 16;
            assert!(bytes <= u64::from(device.limits().max_storage_buffer_binding_size));
            self.velocity = storage(device, bytes);
            self.trial = storage(device, bytes);
            self.predicted = storage(device, bytes);
            self.vortices = storage(device, bytes);
            self.layers = layers;
            if let Some(particles) = &self.particles {
                self.particles = Some(vortex::Vortices::new(device, layers, particles.settings));
            }
        }
        self.bottom = top - layers as f32 * self.spacing[2];
        let values = wall.rasterize(
            [256, 80, layers as usize],
            [0., self.span[1] / 4., self.bottom],
            self.spacing,
            self.dt,
        );
        self.faces = crate::compute::upload(device, &values);
        let settings = self.pressure.settings;
        self.pressure = Pressure::new(device, [256, 80, layers], self.spacing, &values);
        self.pressure.settings = settings;
    }

    /// Configure before a reset. None retains the Eulerian-only path.
    pub fn set_vortex_particles(&mut self, device: &Device, settings: Option<VortexSettings>) {
        self.particles = settings.map(|s| {
            vortex::Vortices::new(device, self.layers, s)
        });
    }

    /// Gas positions and wake-relative release times. Empty disables tracking.
    pub fn set_tracers(&mut self, device: &Device, seeds: &[[f32; 4]]) {
        self.dye = if seeds.is_empty() {
            None
        } else {
            Some(vortex::Dye::new(device, seeds))
        };
    }

    /// Read after submission. Status is 0 before release, 1 active, -1 retired.
    pub fn tracers(&self, device: &Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        match &self.dye {
            Some(dye) => dye.positions(device, queue),
            None => Vec::new(),
        }
    }

    pub fn set_turbulence(&mut self, model: Turbulence) {
        self.closure = model.packed();
    }

    /// Couple resolved strain and spin across three scales. A positive gain
    /// replaces scalar confinement with a bounded curl correction. The second
    /// coefficient bends only externally supplied rolls through the depth.
    pub fn set_breakdown(&mut self, gain: f32, bend: f32) {
        assert!((0.0..=8.0).contains(&gain));
        assert!((0.0..=1.0).contains(&bend));
        self.breakdown = [gain, bend];
    }

    /// Apply before projection so the surrounding gas supplies entrainment.
    pub fn set_plume(&mut self, plume: Option<Plume>) {
        if let Some(p) = plume {
            assert!(p.origin.iter().chain(&p.slope).all(|x| x.is_finite()));
            assert!(p.radius.is_finite() && p.radius > 0.);
            assert!(p.spread.is_finite() && p.spread >= 0.);
            assert!((-2.0..=2.0).contains(&p.roll_ratio));
            assert!(p.acceleration.is_finite() && p.acceleration >= 0.);
        }
        self.plume = plume;
    }

    /// Scale the separate artistic vorticity correction for controlled trials.
    pub fn set_confinement(&mut self, scale: f32) {
        assert!((0.0..=1.0).contains(&scale));
        self.confinement = scale;
    }

    pub fn set_pressure_settings(&mut self, settings: PressureSettings) {
        assert!(settings.iterations > 0);
        assert!(settings.relative.is_finite() && settings.relative >= 0.);
        assert!(settings.absolute.is_finite() && settings.absolute >= 0.);
        self.pressure.settings = settings;
    }

    /// Explicit diagnostic readback after queue submission.
    pub fn pressure_report(&self, device: &Device, queue: &wgpu::Queue) -> crate::pcg::Report {
        self.pressure.report(device, queue)
    }

    pub fn set_time(&mut self, seconds: f32) {
        assert!(seconds.is_finite());
        self.time = seconds;
    }

    /// Last projected positive MAC faces and centered heat.
    pub fn field(&self) -> &Buffer {
        &self.velocity
    }

    pub fn vertical_range(&self) -> [f32; 3] {
        [self.bottom, self.spacing[2], self.layers as f32]
    }

    /// Parent is a 128³ staggered velocity field with interleaved scalars.
    /// The refinement covers all x, the central half of y and, by default, z from 1/8 to 5/8.
    pub fn advance(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        parent: &Buffer,
        reset: bool,
    ) -> &Buffer {
        self.advance_impl(device, encoder, parent, reset, None)
    }

    /// Advance the sparse wake and its parent in one projection.
    pub fn advance_coupled(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        parent: &Buffer,
        reset: bool,
        level: &mut refinement::Refinement,
        concentration: &Buffer,
    ) -> &Buffer {
        assert!(level.coupled());
        self.advance_impl(device, encoder, parent, reset, Some((level, concentration)))
    }

    fn advance_impl(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        parent: &Buffer,
        reset: bool,
        mut fine: Option<(&mut refinement::Refinement, &Buffer)>,
    ) -> &Buffer {
        assert_eq!(parent.size(), 128_u64.pow(3) * 32);
        let [x, y, z] = self.spacing;
        let h = if reset {
            encoder.clear_buffer(&self.velocity, 0, None);
            0.
        } else {
            self.dt
        };
        let mut constants = [[0.; 4]; WAKE_ROWS];
        constants[0] = [x, y, z, h];
        constants[1..7].copy_from_slice(&self.rolls);
        constants[7] = [self.bottom, self.span[2], self.time, self.source_count as f32];
        constants[8] = [self.span[1] / 4., self.layers as f32, self.closure, self.confinement];
        constants[9..25].copy_from_slice(&self.forcing);
        constants[25][..2].copy_from_slice(&self.breakdown);
        if let Some(p) = self.plume {
            constants[25][2] = p.roll_ratio;
            constants[26] = [p.origin[0], p.origin[1], p.origin[2], p.radius];
            constants[27] = [p.slope[0], p.slope[1], p.spread, p.acceleration];
        }
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Wake cell spacing and timestep"),
            contents: bytemuck::cast_slice(&constants),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let count = self.layers * 256 * 80;
        self.curl.dispatch(
            device,
            encoder,
            count,
            &[(0, &params), (2, &self.velocity), (6, &self.vortices)],
        );
        self.predict.dispatch(
            device,
            encoder,
            count,
            &[(0, &params), (1, parent), (2, &self.velocity), (3, &self.predicted), (8, &self.faces)],
        );
        self.advect.dispatch(
            device,
            encoder,
            count,
            &[
                (0, &params),
                (1, parent),
                (2, &self.velocity),
                (3, &self.trial),
                (6, &self.vortices),
                (7, &self.predicted),
                (8, &self.faces),
            ],
        );
        // The old curl and predictor are dead after advection. Reuse both
        // allocations without changing the input to the stress evaluation.
        let provisional = if self.closure != 0. && !reset {
            self.viscosity.dispatch(
                device,
                encoder,
                count,
                &[(0, &params), (2, &self.trial), (3, &self.vortices), (8, &self.faces)],
            );
            self.diffuse.dispatch(
                device,
                encoder,
                count,
                &[
                    (0, &params),
                    (2, &self.trial),
                    (3, &self.predicted),
                    (7, &self.vortices),
                    (8, &self.faces),
                ],
            );
            &self.predicted
        } else {
            &self.trial
        };
        let mut projected_input = provisional;
        if let Some(particles) = &self.particles {
            if reset {
                particles.reset(encoder);
            } else {
                let corrected = if self.closure != 0. {
                    &self.trial
                } else {
                    &self.predicted
                };
                particles.advance(
                    device,
                    encoder,
                    &params,
                    &self.velocity,
                    provisional,
                    &self.faces,
                    &self.vortices,
                    corrected,
                );
                projected_input = corrected;
            }
        }
        let fine_params = fine.as_mut().map(|(level, concentration)| {
            let params = level.prepare(device, encoder, self, concentration, reset, projected_input);
            projected_input = &self.vortices;
            params
        });
        self.divergence.dispatch(
            device,
            encoder,
            count,
            &[(0, &params), (2, projected_input), (5, self.pressure.rhs()), (8, &self.faces)],
        );
        self.pressure.solve(device, encoder, reset);
        self.project.dispatch(
            device,
            encoder,
            count,
            &[
                (0, &params),
                (2, projected_input),
                (3, &self.velocity),
                (4, self.pressure.solution()),
                (8, &self.faces),
            ],
        );
        if let (Some((level, _)), Some(fine_params)) = (fine, fine_params) {
            level.finish(device, encoder, self, &fine_params);
        }
        if let Some(dye) = &self.dye {
            dye.advect(device, encoder, &params, &self.velocity, &self.faces);
        }
        &self.velocity
    }
}

#[cfg(test)]
mod breakdown_tests;
#[cfg(test)]
mod inlet_tests;

#[cfg(test)]
mod plume_tests;
#[cfg(test)]
mod les_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{download, headless, upload};

    #[test]
    #[ignore = "requires compute adapter"]
    fn face_transport_grid_convergence_and_momentum() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let kernel = Kernel::new(&device, SOURCE, "predict");
        let faces = upload(&device, &[[1_f32; 4]]);
        let blank = storage(&device, 128_u64.pow(3) * 32);
        let n = 256 * 80 * 8;
        let mut previous = f64::INFINITY;
        for resolution in [12, 24, 48] {
            // A transverse wave carried by uniform x velocity. Advance a
            // quarter wavelength at CFL 1/2. Sample far from outer faces.
            let dx = 1. / resolution as f32;
            let mut constants = [[0_f32; 4]; WAKE_ROWS];
            constants[0] = [dx, dx, dx, 0.5 * dx];
            constants[8][1] = 8.;
            let params = crate::compute::uniform(&device, &constants);
            let wave = |x: f32| {
                0.2 + 0.15 * (std::f32::consts::TAU * x * dx).sin()
            };
            let mut data = vec![[1., 0., 0., 0.]; n];
            for (i, row) in data.iter_mut().enumerate() {
                row[1] = wave((i % 256) as f32);
            }
            let buffers = [upload(&device, &data), storage(&device, n as u64 * 16)];
            let mut encoder = device.create_command_encoder(&Default::default());
            let steps = resolution / 2;
            for step in 0..steps {
                kernel.dispatch(&device, &mut encoder, n as u32, &[
                    (0, &params),
                    (1, &blank),
                    (2, &buffers[step % 2]),
                    (3, &buffers[1 - step % 2]),
                    (8, &faces),
                ]);
            }
            queue.submit([encoder.finish()]);
            let result = download::<[f32; 4]>(&device, &queue, &buffers[steps % 2], n);
            let mut error = 0.;
            let mut drift = 0.;
            for x in 80..176 {
                let i = x + 256 * (40 + 80 * 4);
                let exact = wave(x as f32 - 0.5 * steps as f32);
                let actual = result[i][1];
                error += f64::from(actual - exact).powi(2);
                drift += f64::from(actual - data[i][1]);
                assert!((0.04999..=0.35001).contains(&actual));
            }
            let rms = (error / 96.).sqrt();
            let relative = drift.abs() / (96. * 0.2);
            println!("Wave cells {resolution}, RMS {rms}, relative momentum drift {relative}");
            assert!(rms < previous && relative < 1e-5);
            previous = rms;
        }
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn source_faces_match_cpu_and_projection_respects_wall_apertures() {
        use athena_impulse::airflow::{Emitter, Envelope, FlowField, Obstacle, Source};
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut wake = Wake::new(&device, [3.5, 1.6, 2.56], 1. / 192.);
        let parent = storage(&device, 128_u64.pow(3) * 32);
        let point = athena_impulse::airflow::Point::new;
        let mut air = Airflow::default();
        let outlet = Emitter {
            center: point(1., 0.8, 0.96),
            direction: point(1., 0., 0.),
            radius: 0.2,
            speed: 2.,
            spread: 0.1,
            envelope: Envelope::Pulse {
                start: 0.1,
                duration: 1.,
            },
        };
        air.add(Source::Jet(outlet));
        air.add(Source::Fan {
            outlet,
            swirl: 0.4,
            hub_fraction: 0.15,
        });
        air.add(Source::Gust {
            velocity: point(0., 0.2, -0.1),
            envelope: Envelope::Steady,
        });
        air.add(Source::VortexRing {
            center: point(2.5, 0.78, 1.05),
            direction: point(-0.8, 0., 0.6),
            radius: 0.22,
            speed: 0.95,
            translation: 1.2,
            start: 0.6,
            duration: 0.72,
        });
        let floor = Boundary {
            solids: vec![Obstacle::Plane {
                point: point(0., 0., 0.68),
                normal: point(0., 0., 1.),
            }],
            thickness: 0.04,
            drag: 80.,
        };
        wake.configure(&device, &air, &floor, 0.32);
        wake.set_time(0.96);
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        queue.submit([encoder.finish()]);
        let count = wake.layers as usize * 256 * 80;
        let trial = download::<[f32; 4]>(&device, &queue, &wake.trial, count);
        let projected = download::<[f32; 4]>(&device, &queue, &wake.velocity, count);
        let areas = download::<[f32; 4]>(&device, &queue, &wake.faces, count);
        let [dx, dy, dz] = wake.spacing;
        for y in [40, 51, 68] {
            let index = 128 + 256 * (y + 80 * 56);
            let center = point(128.5 * dx, 0.4 + (y as f32 + 0.5) * dy, wake.bottom + 56.5 * dz);
            for axis in 0..3 {
                let mut face = center;
                face[axis] += wake.spacing[axis] * 0.5;
                let expected = air.velocity(face, 0.96)[axis];
                assert!((trial[index][axis] - expected).abs() < 5e-5);
            }
        }
        let mut partial = 0;
        let mut blocked = 0;
        let mut before = 0_f64;
        let mut after = 0_f64;
        for z in 1..wake.layers as usize - 1 {
            for y in 1..79 {
                for x in 1..255 {
                    let i = x + 256 * (y + 80 * z);
                    let mut divergence = [0_f32; 2];
                    for (axis, stride) in [1, 256, 20480].into_iter().enumerate() {
                        if areas[i][axis] == 0. {
                            assert_eq!(projected[i][axis], 0.);
                            blocked += 1;
                        } else if areas[i][axis] < 1. {
                            partial += 1;
                        }
                        for (j, field) in [&trial, &projected].into_iter().enumerate() {
                            let plus = areas[i][axis] * field[i][axis];
                            let minus = areas[i - stride][axis] * field[i - stride][axis];
                            divergence[j] += (plus - minus) / wake.spacing[axis];
                        }
                    }
                    before += f64::from(divergence[0]).powi(2);
                    after += f64::from(divergence[1]).powi(2);
                }
            }
        }
        assert!(partial > 0 && blocked > 0);
        let report = wake.pressure_report(&device, &queue);
        println!("PCG {report:?}");
        assert!(report.converged && !report.breakdown);
        println!("Area-weighted divergence RMS ratio {}", (after / before).sqrt());
        assert!(before > 0. && after < 0.025_f64.powi(2) * before);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn localized_roll_turns_both_sides_without_injecting_mass_or_heat() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut wake = Wake::new(&device, [3.5, 1.6, 2.56], 1. / 192.);
        let parent = storage(&device, 128_u64.pow(3) * 32);
        let mut rolls = [[0.; 4]; 6];
        rolls[0] = [1.75, 0.96, 0.18, 30.];
        wake.set_rolls(rolls);
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        wake.advance(&device, &mut encoder, &parent, false);
        queue.submit([encoder.finish()]);
        let data = download::<[f32; 4]>(&device, &queue, &wake.trial, CELLS as usize);
        let center = 128 + 256 * (40 + 80 * 56);
        assert!(data[center - 13][2] > 0.08);
        assert!(data[center + 13][2] < -0.08);
        assert!(data[center + 100][2].abs() < 1e-6);
        for z in 32..80 {
            for x in 104..152 {
                let i = x + 256 * (40 + 80 * z);
                let [u, v, w, heat] = data[i];
                let div =
                    (u - data[i - 1][0]) / wake.spacing[0] + (w - data[i - 20480][2]) / wake.spacing[2];
                assert!(div.abs() < 1e-4);
                assert_eq!([v, heat], [0., 0.]);
            }
        }
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn refined_wake_projects_and_preserves_uniform_fields() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let wake = Wake::new(&device, [3.5, 1.6, 2.56], 1. / 192.);
        let mut cells = vec![[0.5_f32, 0., 0.25, 0., 0., 0.75, 0., 0.]; 128_usize.pow(3)];
        let parent = upload(&device, &cells);
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        wake.advance(&device, &mut encoder, &parent, false);
        queue.submit([encoder.finish()]);
        let read = |buffer| {
            download::<[f32; 4]>(&device, &queue, buffer, CELLS as usize)
        };
        for cell in read(&wake.velocity) {
            for (a, b) in cell.into_iter().zip([0.5, 0., 0.25, 0.75]) {
                assert!((a - b).abs() < 2e-5);
            }
        }
        for (i, cell) in cells.iter_mut().enumerate() {
            cell[0] = ((i % 128) as f32 * 1.34).sin();
        }
        queue.write_buffer(&parent, 0, bytemuck::cast_slice(&cells));
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        queue.submit([encoder.finish()]);
        let divergence = |data: Vec<[f32; 4]>| {
            let mut norm = 0_f64;
            for z in 1..111 {
                for y in 1..79 {
                    for x in 1..255 {
                        let i = x + 256 * (y + 80 * z);
                        let mut div = 0.;
                        for (axis, stride) in [1, 256, 20480].into_iter().enumerate() {
                            div += (data[i][axis] - data[i - stride][axis]) / wake.spacing[axis];
                        }
                        norm += f64::from(div).powi(2);
                    }
                }
            }
            norm.sqrt()
        };
        let before = divergence(read(&wake.trial));
        let after = divergence(read(&wake.velocity));
        println!("refined wake divergence ratio {}", after / before);
        assert!(before > 0. && after < 0.8 * before);
    }
    #[test]
    #[ignore = "requires compute adapter"]
    fn corrected_heat_transport_preserves_more_of_a_translated_wave() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let wake = Wake::new(&device, [3.5, 1.6, 2.56], 1. / 192.);
        let speed = 0.5 * wake.spacing[0] / wake.dt;
        let sample = |x: f32| {
            0.5 + 0.48 * (x * std::f32::consts::TAU / 12.).sin()
        };
        let mut cells = vec![[speed, 0., 0., 0.]; CELLS as usize];
        for (i, cell) in cells.iter_mut().enumerate() {
            cell[3] = sample((i % 256) as f32);
        }
        queue.write_buffer(&wake.velocity, 0, bytemuck::cast_slice(&cells));
        let parent = upload(&device, &vec![[speed, 0., 0., 0., 0., 0.5, 0., 0.]; 128_usize.pow(3)]);
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, false);
        queue.submit([encoder.finish()]);
        let read = |buffer| {
            download::<[f32; 4]>(&device, &queue, buffer, CELLS as usize)
        };
        let predicted = read(&wake.predicted);
        let corrected = read(&wake.velocity);
        let retain = (-24. * wake.dt).exp();
        let mut initial_error = 0.;
        let mut limited_error = 0.;
        for x in 12..240 {
            let i = x + 256 * (40 + 80 * 56);
            let truth = sample(x as f32 - 0.5);
            // Remove the parent relaxation to compare advection alone.
            let value = (corrected[i][3] - 0.5) / retain + 0.5;
            let a = cells[i - 1][3];
            let b = cells[i][3];
            assert!(value >= a.min(b) - 1e-5 && value <= a.max(b) + 1e-5);
            initial_error += (predicted[i][3] - truth).powi(2);
            limited_error += (value - truth).powi(2);
        }
        println!("Wave RMS error ratio {}", (limited_error / initial_error).sqrt());
        assert!(limited_error < 0.5 * initial_error);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn wake_shear_tilts_a_short_wave_without_driving_uniform_flow() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let wake = Wake::new(&device, [3.5, 1.6, 2.56], 1. / 192.);
        let [dx, dy, dz] = wake.spacing;
        let mut constants = [[0.; 4]; WAKE_ROWS];
        constants[0] = [dx, dy, dz, wake.dt];
        constants[1..7].copy_from_slice(&wake.rolls);
        constants[8][1] = wake.layers as f32;
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Two-scale shear"),
            contents: bytemuck::cast_slice(&constants),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        // At x = 128 the four-cell stencil sees only the background
        // shear. The one-cell stencil resolves a perpendicular curl.
        let mut cells = vec![[0_f32; 4]; CELLS as usize];
        let shear = 8.;
        let fine = 12.;
        for (i, cell) in cells.iter_mut().enumerate() {
            let x = (i % 256) as f32 - 128.;
            let z = (i / 20480) as f32 - 56.;
            let phase = std::f32::consts::FRAC_PI_4;
            cell[0] = shear * dz * z;
            cell[1] = fine * dx * (x * phase).sin() / phase.sin();
        }
        queue.write_buffer(&wake.velocity, 0, bytemuck::cast_slice(&cells));
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.curl.dispatch(
            &device,
            &mut encoder,
            CELLS,
            &[(0, &params), (2, &wake.velocity), (6, &wake.vortices)],
        );
        queue.submit([encoder.finish()]);
        let data = download::<[f32; 4]>(&device, &queue, &wake.vortices, CELLS as usize);
        let center = 128 + 256 * (40 + 80 * 56);
        for (i, sign) in [(center, 1.), (center + 4, -1.)] {
            let [tilt, large, small, magnitude] = data[i];
            assert!((tilt - sign * shear * fine * wake.dt).abs() < 1e-4);
            assert!((large - shear).abs() < 1e-4);
            assert!(small * sign > fine);
            assert!((magnitude - tilt.hypot(large).hypot(small)).abs() < 1e-4);
        }
    }
}
