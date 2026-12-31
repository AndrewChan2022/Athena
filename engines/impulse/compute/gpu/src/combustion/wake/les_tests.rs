//! Isolate the two SGS passes from advection, forcing and projection.
use super::*;
use crate::compute::{download, headless, uniform, upload};

const COUNT: usize = 256 * 80 * 8;
type Row = [f32; 4];

struct Experiment {
    device: Device,
    queue: wgpu::Queue,
    viscosity: Kernel,
    diffuse: Kernel,
}

impl Experiment {
    fn new() -> Self {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        Self {
            viscosity: Kernel::new(&device, SOURCE, "viscosity"),
            diffuse: Kernel::new(&device, SOURCE, "diffuse"),
            device,
            queue,
        }
    }

    fn step(
        &self,
        model: Turbulence,
        spacing_dt: Row,
        input: &[Row],
        areas: &[Row],
    ) -> (Vec<Row>, Vec<Row>) {
        let device = &self.device;
        let mut constants = [[0_f32; 4]; WAKE_ROWS];
        constants[0] = spacing_dt;
        constants[8] = [0., 8., model.packed(), 1.];
        let params = uniform(device, &constants);
        let velocity = upload(device, input);
        let faces = upload(device, areas);
        let stress = storage(device, COUNT as u64 * 16);
        let next = storage(device, COUNT as u64 * 16);
        let mut encoder = device.create_command_encoder(&Default::default());
        self.viscosity.dispatch(
            device,
            &mut encoder,
            COUNT as u32,
            &[(0, &params), (2, &velocity), (3, &stress), (8, &faces)],
        );
        self.diffuse.dispatch(
            device,
            &mut encoder,
            COUNT as u32,
            &[(0, &params), (2, &velocity), (3, &next), (7, &stress), (8, &faces)],
        );
        self.queue.submit([encoder.finish()]);
        (download(device, &self.queue, &stress, COUNT), download(device, &self.queue, &next, COUNT))
    }
}

const SMAG: Turbulence = Turbulence::Smagorinsky {
    cs: 0.16,
};
const WALE: Turbulence = Turbulence::Wale {
    cw: 0.5,
};

#[test]
#[ignore = "requires compute adapter"]
fn gradients_and_invariants() {
    let gpu = Experiment::new();
    let step = [0.125, 0.0625, 0.25, 0.005];
    let mut flow = vec![[1., 2., 3., 4.]; COUNT];
    for (i, row) in flow.iter_mut().enumerate() {
        let x = (i % 256) as f32 * step[0];
        let y = (i / 256 % 80) as f32 * step[1];
        match i % 256 {
            64..=127 => {
                row[0] = -y;
                row[1] = x;
            }
            128..=191 => {
                row[0] = 2. * y;
            }
            192..=255 => {
                row[0] = x;
                row[1] = -y;
            }
            _ => {}
        }
    }
    let index = 256 * (40 + 80 * 4);
    let (smag, _) = gpu.step(SMAG, step, &flow, &[[1.; 4]]);
    let (wale, output) = gpu.step(WALE, step, &flow, &[[1.; 4]]);
    assert_eq!(wale[index + 32][3], 0.);
    assert_eq!(smag[index + 32][3], 0.);
    // A rigid spin has nonzero WALE viscosity but zero strain and stress.
    assert_eq!(smag[index + 96][3], 0.);
    assert!(wale[index + 96][3] > 0.);
    assert_eq!(output[index + 96], flow[index + 96]);
    // Pure shear G^2 = 0. Smagorinsky instead predicts (Cs delta)^2 * 2.
    assert_eq!(wale[index + 160][3], 0.);
    assert!((smag[index + 160][3] - 0.0008).abs() < 1e-8);
    let b = 2_f32 / 3.;
    let expected = 0.0625_f32.powi(2) * b.powf(1.5) / (2_f32.powf(2.5) + b.powf(1.25));
    assert!((wale[index + 224][3] - expected).abs() < 1e-8);
    assert!((wale[index + 224][0] - 2. * expected).abs() < 1e-8);
}

#[test]
#[ignore = "requires compute adapter"]
fn subgrid_exchange_respects_wall_momentum_and_energy() {
    let gpu = Experiment::new();
    let mut flow = vec![[0.; 4]; COUNT];
    let mut areas = vec![[1.; 4]; COUNT];
    for (i, row) in flow.iter_mut().enumerate() {
        let x = i % 256;
        let y = i / 256 % 80;
        let z = i / 20480;
        if x == 127 {
            areas[i][0] = 0.;
        } else if x == 126 {
            areas[i][0] = 0.25;
        }
        if x < 128 {
            row[0] = (0.7 * (x + y) as f32).sin() * areas[i][0];
            row[1] = (0.3 * (x + z) as f32).cos();
            row[2] = (0.5 * (y + z) as f32).sin();
        }
        row[3] = z as f32;
    }
    let step = [0.01, 0.012, 0.02, 0.05];
    let cap = 0.20 / (step[3] * (10000. + 1. / (step[1] * step[1]) + 2500.));
    for model in [SMAG, WALE] {
        let (stress, output) = gpu.step(model, step, &flow, &areas);
        let mut momentum = [0_f64; 3];
        let mut before = 0.;
        let mut after = 0.;
        let mut limited = 0;
        for (i, row) in output.iter().enumerate() {
            assert_eq!(flow[i][3], row[3]);
            if i % 256 >= 128 {
                assert_eq!(*row, flow[i]);
            }
            if i % 256 == 127 {
                assert_eq!(row[0], 0.);
            }
            let nu = stress[i][3];
            assert!((0.0..=cap * 1.00001).contains(&nu));
            if nu > cap * 0.99999 {
                limited += 1;
            }
            for k in 0..3 {
                let a = flow[i][k] as f64;
                let b = row[k] as f64;
                momentum[k] += b - a;
                before += a * a;
                after += b * b;
            }
        }
        let ratio = after / before;
        eprintln!("{model:?} energy ratio {ratio}, limited {limited}, momentum {momentum:?}");
        assert!(limited > 0);
        assert!(ratio < 0.999);
        for change in momentum {
            assert!(change.abs() / (COUNT as f64) < 1e-8);
        }
    }
}

#[test]
#[ignore = "requires compute adapter"]
fn shear_dissipation_scales_with_filter_area() {
    let gpu = Experiment::new();
    let mut previous = 0.;
    for resolution in [16, 32, 64] {
        let h = 1. / resolution as f32;
        let mut flow = vec![[0.; 4]; COUNT];
        for (i, row) in flow.iter_mut().enumerate() {
            row[1] = (std::f32::consts::TAU * (i % 256) as f32 * h).sin();
        }
        let dt = 0.005;
        let (_, output) = gpu.step(SMAG, [h, h, h, dt], &flow, &[[1.; 4]]);
        let mut loss = 0.;
        let base = 64 + 256 * (40 + 80 * 4);
        for i in base..base + 128 {
            loss += (flow[i][1] as f64).powi(2) - (output[i][1] as f64).powi(2);
        }
        let rate = loss / (256. * dt as f64);
        eprintln!("Shear resolution {resolution}, energy loss per second {rate}");
        assert!(rate > 0.);
        if previous > 0. {
            assert!((3.4..4.3).contains(&(previous / rate)));
        }
        previous = rate;
    }
}

#[test]
#[ignore = "requires compute adapter"]
fn projected_les_with_and_without_confinement() {
    let (device, queue, _) = pollster::block_on(headless()).unwrap();
    let parent = storage(&device, 128_u64.pow(3) * 32);
    let mut wake = Wake::new(&device, [4., 2.5, 3.5], 1. / 192.);
    wake.configure(&device, &Airflow::default(), &Boundary::default(), 1.9375);
    let mut rolls = [[0.; 4]; 6];
    rolls[0] = [2., 2.0625, 0.065, 3.];
    wake.set_rolls(rolls);
    for confinement in [0., 1.] {
        wake.set_confinement(confinement);
        let mut baseline = 0.;
        for model in [Turbulence::Off, SMAG, WALE] {
            wake.set_turbulence(model);
            let mut encoder = device.create_command_encoder(&Default::default());
            wake.advance(&device, &mut encoder, &parent, true);
            for _ in 0..5 {
                wake.advance(&device, &mut encoder, &parent, false);
            }
            queue.submit([encoder.finish()]);
            let report = wake.pressure_report(&device, &queue);
            assert!(!report.breakdown && report.residual.is_finite());
            let cells = download::<Row>(&device, &queue, &wake.velocity, 256 * 80 * 16);
            let mut energy = 0.;
            for row in cells {
                for velocity in &row[..3] {
                    energy += 0.5 * f64::from(*velocity).powi(2);
                }
            }
            eprintln!("Confinement {confinement}, {model:?}, energy {energy}, {report:?}");
            assert!(energy > 0. && energy.is_finite());
            if matches!(model, Turbulence::Off) {
                baseline = energy;
            } else {
                assert!(energy < baseline);
            }
        }
    }
}
