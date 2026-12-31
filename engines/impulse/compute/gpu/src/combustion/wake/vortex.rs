//! Persistent vortex samples, a coarse residual solve and optional passive dye.
use super::{Buffer, CommandEncoder, Device, Kernel, SOURCE, storage};
use crate::compute::{download, uniform, upload};

#[derive(Clone, Copy, Debug)]
pub struct VortexSettings {
    /// Rate of velocity correction toward particle circulation, in 1/s.
    pub feedback: f32,
    /// Rate of particle relaxation toward resolved spin, in 1/s.
    pub relaxation: f32,
    /// Screening length in fine cells.
    pub core: f32,
}

impl Default for VortexSettings {
    fn default() -> Self {
        Self {
            feedback: 22.,
            relaxation: 12.,
            core: 2.5,
        }
    }
}

pub(super) struct Vortices {
    pub settings: VortexSettings,
    constants: Buffer,
    count: u32,
    particles: Buffer,
    sums: Buffer,
    potential: [Buffer; 2],
    spin: Kernel,
    carry: Kernel,
    relax: Kernel,
    corners: Kernel,
    apply: Kernel,
}

impl Vortices {
    pub fn new(device: &Device, layers: u32, settings: VortexSettings) -> Self {
        assert!(settings.feedback.is_finite() && settings.feedback >= 0.);
        assert!(settings.relaxation.is_finite() && settings.relaxation >= 0.);
        assert!((0.5..=6.).contains(&settings.core));
        let values = [settings.feedback, settings.relaxation, settings.core, 0.];
        let count = 128 * 40 * layers.div_ceil(2);
        let bytes = u64::from(count) * 16;
        Self {
            settings,
            constants: uniform(device, &values),
            count,
            particles: storage(device, bytes * 2),
            sums: storage(device, bytes),
            potential: [storage(device, bytes), storage(device, bytes)],
            spin: Kernel::new(device, SOURCE, "resolved_spin"),
            carry: Kernel::new(device, SOURCE, "carry_vorticity"),
            relax: Kernel::new(device, SOURCE, "relax_potential"),
            corners: Kernel::new(device, SOURCE, "corner_potential"),
            apply: Kernel::new(device, SOURCE, "apply_circulation"),
        }
    }

    pub fn reset(&self, encoder: &mut CommandEncoder) {
        encoder.clear_buffer(&self.particles, 0, None);
    }

    pub fn advance(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        params: &Buffer,
        old: &Buffer,
        provisional: &Buffer,
        faces: &Buffer,
        scratch: &Buffer,
        corrected: &Buffer,
    ) {
        let n = (old.size() / 16) as u32;
        self.spin.dispatch(device, encoder, n, &[(0, params), (2, provisional), (3, scratch)]);
        encoder.clear_buffer(&self.sums, 0, None);
        self.carry.dispatch(
            device,
            encoder,
            self.count,
            &[
                (0, params),
                // The shared MAC interpolator declares both parent and fine
                // inputs. Vortons sample only the local field.
                (1, old),
                (2, old),
                (7, scratch),
                (8, faces),
                (9, &self.particles),
                (10, &self.sums),
                (11, &self.constants),
            ],
        );
        encoder.clear_buffer(&self.potential[0], 0, None);
        for k in 0..8 {
            self.relax.dispatch(
                device,
                encoder,
                self.count,
                &[
                    (0, params),
                    (2, &self.potential[k % 2]),
                    (3, &self.potential[1 - k % 2]),
                    (10, &self.sums),
                    (11, &self.constants),
                ],
            );
        }
        self.corners.dispatch(
            device,
            encoder,
            n,
            &[(0, params), (2, &self.potential[0]), (3, scratch), (8, faces), (11, &self.constants)],
        );
        self.apply.dispatch(
            device,
            encoder,
            n,
            &[(0, params), (2, provisional), (3, corrected), (7, scratch), (8, faces)],
        );
    }
}

pub(super) struct Dye {
    seeds: Buffer,
    state: Buffer,
    kernel: Kernel,
}

impl Dye {
    pub fn new(device: &Device, seeds: &[[f32; 4]]) -> Self {
        for row in seeds {
            for value in row {
                assert!(value.is_finite());
            }
            assert!(row[3] >= 0.);
        }
        Self {
            seeds: upload(device, seeds),
            state: upload(device, seeds),
            kernel: Kernel::new(device, SOURCE, "trace_dye"),
        }
    }

    pub fn advect(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        params: &Buffer,
        velocity: &Buffer,
        faces: &Buffer,
    ) {
        self.kernel.dispatch(
            device,
            encoder,
            (self.state.size() / 16) as u32,
            &[(0, params), (1, velocity), (2, velocity), (3, &self.state), (7, &self.seeds), (8, faces)],
        );
    }

    pub fn positions(&self, device: &Device, queue: &wgpu::Queue) -> Vec<[f32; 4]> {
        download(device, queue, &self.state, (self.state.size() / 16) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Airflow, Boundary, Turbulence, WAKE_ROWS, Wake};
    use super::*;
    use crate::compute::headless;

    const N: usize = 256 * 80 * 16;

    #[test]
    #[ignore = "requires compute adapter"]
    fn affine_stretch_tilt_and_signed_deposit() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let model = Vortices::new(
            &device,
            16,
            VortexSettings {
                relaxation: 0.,
                ..Default::default()
            },
        );
        let mut values = [[0_f32; 4]; WAKE_ROWS];
        values[0] = [0.125, 0.125, 0.125, 0.0625];
        values[8][1] = 16.;
        let params = uniform(&device, &values);
        let zero = storage(&device, N as u64 * 16);
        let faces = upload(&device, &[[1_f32; 4]]);
        // Restrict the dispatch to one workgroup. Only the first row
        // contributes. The rest have zero strength and see zero target.
        let mut seeds = vec![[120_f32, 40., 8., 1., 0., 0., 0., 0.]; 256];
        seeds[0] = [120., 40., 8., 1., 2., 0., -1., 0.];
        for affine in [false, true] {
            let mut velocity = vec![[1_f32, 0., 0., 0.]; N];
            if affine {
                // G = [[1,0,0],[2,-1,0],[0,0,0]]. Divergence is zero.
                for (i, row) in velocity.iter_mut().enumerate() {
                    let x = (i % 256) as f32 - 120.;
                    let y = (i / 256 % 80) as f32 - 40.;
                    row[0] = (x + 0.5) / 8.;
                    row[1] = (2. * x - y - 0.5) / 8.;
                }
            }
            let field = upload(&device, &velocity);
            let vortons = upload(&device, &seeds);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.clear_buffer(&model.sums, 0, None);
            model.carry.dispatch(
                &device,
                &mut encoder,
                256,
                &[
                    (0, &params),
                    (1, &field),
                    (2, &field),
                    (7, &zero),
                    (8, &faces),
                    (9, &vortons),
                    (10, &model.sums),
                    (11, &model.constants),
                ],
            );
            queue.submit([encoder.finish()]);
            let row = download::<[f32; 8]>(&device, &queue, &vortons, 1)[0];
            if affine {
                assert_eq!(&row[4..7], &[2.12890625, 0.25, -1.]);
            } else {
                assert_eq!(&row[..3], &[120.5, 40., 8.]);
                assert_eq!(&row[4..7], &seeds[0][4..7]);
            }
            let sums = download::<[i32; 4]>(&device, &queue, &model.sums, model.count as usize);
            let mut totals = [0_i32; 4];
            for cell in sums {
                for k in 0..4 {
                    totals[k] += cell[k];
                }
            }
            for k in 0..3 {
                assert_eq!(totals[k], (16. * row[4 + k]).round() as i32);
            }
            assert_eq!(totals[3], 256 * 2048);
        }
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn recovered_spin_is_solenoidal_and_preserves_heat() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let model = Vortices::new(&device, 16, VortexSettings::default());
        let mut values = [[0_f32; 4]; WAKE_ROWS];
        values[0] = [0.125, 0.0625, 0.25, 0.01];
        values[8][1] = 16.;
        let params = uniform(&device, &values);
        let seed = [124.25_f32, 40.5, 8.5, 1., 0., 0., 18., 0.];
        queue.write_buffer(&model.particles, 0, bytemuck::bytes_of(&seed));
        let field = upload(&device, &vec![[0_f32, 0., 0., 0.75]; N]);
        let faces = upload(&device, &[[1_f32; 4]]);
        let scratch = storage(&device, N as u64 * 16);
        let out = storage(&device, N as u64 * 16);
        let mut encoder = device.create_command_encoder(&Default::default());
        model.advance(&device, &mut encoder, &params, &field, &field, &faces, &scratch, &out);
        queue.submit([encoder.finish()]);
        let cells = download::<[f32; 4]>(&device, &queue, &out, N);
        let mut peak = 0_f32;
        let mut error = 0_f32;
        for (i, row) in cells.iter().enumerate() {
            assert_eq!(row[3], 0.75);
            peak = peak.max(row[0].abs());
            if i % 256 == 0 || i / 256 % 80 == 0 || i < 20480 {
                continue;
            }
            let div = (row[0] - cells[i - 1][0]) * 8.
                + (row[1] - cells[i - 256][1]) * 16.
                + (row[2] - cells[i - 20480][2]) * 4.;
            error = error.max(div.abs());
        }
        eprintln!("Recovered velocity peak {peak}, max divergence {error}");
        assert!(peak > 0.001 && error < 1e-5);
    }
    #[test]
    #[ignore = "requires compute adapter"]
    fn passive_dye_and_coupled_replay() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut wake = Wake::new(&device, [4., 2.5, 3.5], 1. / 192.);
        wake.configure(&device, &Airflow::default(), &Boundary::default(), 1.9375);
        wake.set_turbulence(Turbulence::Wale {
            cw: 0.5,
        });
        let parent = upload(&device, &vec![[0.5_f32, 0., 0., 0., 0., 0., 0., 0.]; 128_usize.pow(3)]);
        let run = |wake: &Wake| {
            let mut encoder = device.create_command_encoder(&Default::default());
            wake.advance(&device, &mut encoder, &parent, true);
            for _ in 0..4 {
                wake.advance(&device, &mut encoder, &parent, false);
            }
            queue.submit([encoder.finish()]);
            download::<[f32; 4]>(&device, &queue, &wake.velocity, N)
        };
        wake.set_time(1.);
        wake.set_tracers(&device, &[[2., 1.25, 2.0625, 0.], [2., 1.25, 2.0625, 2.]]);
        let no_particles = run(&wake);
        let positions = wake.tracers(&device, &queue);
        assert!((positions[0][0] - (2. + 2. / 192.)).abs() < 2e-6);
        assert_eq!(positions[1][3], 0.);
        wake.set_vortex_particles(&device, Some(VortexSettings::default()));
        assert_eq!(no_particles, run(&wake));
        let mut rolls = [[0.; 4]; 6];
        rolls[0] = [2., 2.0625, 0.065, 3.];
        wake.set_rolls(rolls);
        for scale in [0., 1.] {
            wake.set_confinement(scale);
            let with = run(&wake);
            assert_eq!(with, run(&wake));
            wake.set_tracers(&device, &[]);
            assert_eq!(with, run(&wake));
            wake.set_vortex_particles(&device, None);
            let without = run(&wake);
            let mut energy = [0_f64; 2];
            for (k, data) in [&without, &with].into_iter().enumerate() {
                for row in data {
                    for value in &row[..3] {
                        energy[k] += 0.5 * f64::from(*value).powi(2);
                    }
                }
            }
            eprintln!("Confinement {scale}, vortex off/on {energy:?}");
            assert!(energy[1].is_finite() && energy[1] != energy[0]);
            wake.set_vortex_particles(&device, Some(VortexSettings::default()));
        }
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn passive_dye_retires_before_crossing_a_thin_wall() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut values = [[0_f32; 4]; WAKE_ROWS];
        values[0] = [0.125, 0.125, 0.125, 0.5];
        values[7][2] = 0.5;
        values[8][1] = 16.;
        let params = uniform(&device, &values);
        let mut apertures = vec![[1_f32; 4]; N];
        for (i, row) in apertures.iter_mut().enumerate() {
            if i % 256 == 122 {
                row[0] = 0.;
            }
        }
        let faces = upload(&device, &apertures);
        let field = upload(&device, &vec![[1_f32, 0., 0., 0.]; N]);
        let seed = [15.0625, 5., 1., 0.];
        let dye = Dye::new(&device, &[seed]);
        let mut encoder = device.create_command_encoder(&Default::default());
        dye.advect(&device, &mut encoder, &params, &field, &faces);
        queue.submit([encoder.finish()]);
        let position = dye.positions(&device, &queue)[0];
        assert_eq!(&position[..3], &seed[..3]);
        assert_eq!(position[3], -1.);
    }
}
