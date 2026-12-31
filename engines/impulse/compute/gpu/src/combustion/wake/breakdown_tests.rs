//! Isolate cross-band forcing before the pressure projection.
use super::*;
use crate::compute::{download, headless, uniform, upload};

const DEPTH: usize = 20;
const COUNT: usize = 256 * 80 * DEPTH;
type Row = [f32; 4];

#[test]
#[ignore = "requires compute adapter"]
fn cross_band_force_is_bounded_solenoidal_and_requires_3d_strain() {
    let (device, queue, _) = pollster::block_on(headless()).unwrap();
    let mut params = [[0_f32; 4]; WAKE_ROWS];
    let h = [0.013, 0.010, 0.011];
    let dt = 1. / 192.;
    params[0] = [h[0], h[1], h[2], dt];
    params[8][1] = DEPTH as f32;
    params[25][0] = 4.;
    let constants = uniform(&device, &params);
    let curl = Kernel::new(&device, SOURCE, "curl");
    let shader = format!(
        "{SOURCE}{}",
        r#"
@compute @workgroup_size(256)
fn probe_exchange(@builtin(global_invocation_id) id: vec3u) {
    dst[id.x] = vec4f(exchange_velocity(position(id.x)), 0.);
}
"#
    );
    let probe = Kernel::new(&device, &shader, "probe_exchange");
    let potential = storage(&device, (COUNT * 16) as u64);
    let delta = storage(&device, (COUNT * 16) as u64);
    let run = |input: &[Row]| {
        let velocity = upload(&device, input);
        let mut encoder = device.create_command_encoder(&Default::default());
        curl.dispatch(
            &device,
            &mut encoder,
            COUNT as u32,
            &[(0, &constants), (2, &velocity), (6, &potential)],
        );
        probe.dispatch(
            &device,
            &mut encoder,
            COUNT as u32,
            &[(0, &constants), (3, &delta), (6, &potential)],
        );
        queue.submit([encoder.finish()]);
        download::<Row>(&device, &queue, &delta, COUNT)
    };
    // An x-z shear with no spanwise variation has zero stretching.
    let mut cells = vec![[0_f32; 4]; COUNT];
    for (i, cell) in cells.iter_mut().enumerate() {
        cell[0] = 3. + (i / 20480) as f32 * h[2] * 23.;
    }
    assert!(run(&cells).iter().all(|v| { *v == [0.; 4] }));
    // Add a transverse wave, then inspect the actual face correction.
    for (i, cell) in cells.iter_mut().enumerate() {
        let x = (i % 256) as f32;
        let z = (i / 20480) as f32;
        cell[1] = 2. * (0.72 * x).sin() * (0.58 * z).cos();
    }
    let data = run(&cells);
    let mut peak = 0_f32;
    let mut divergence = 0_f32;
    let mut total = [0_f64; 3];
    let mut work = 0_f64;
    let mut magnitude = 0_f64;
    for (i, row) in data.iter().enumerate() {
        let mut balance = 0.;
        for (axis, stride) in [1, 256, 20480].into_iter().enumerate() {
            let value = row[axis];
            assert!(value.is_finite());
            total[axis] += f64::from(value);
            let product = f64::from(value) * f64::from(cells[i][axis]);
            work += product;
            magnitude += product.abs();
            peak = peak.max(value.abs() * dt / h[1]);
            if i >= stride {
                balance += (value - data[i - stride][axis]) / h[axis];
            }
        }
        divergence = divergence.max(balance.abs());
    }
    eprintln!(
        "Cross-band peak {peak} cells, divergence {divergence}, net {total:?}, work {} / {}",
        work, magnitude
    );
    assert!(work.abs() < 1e-5 * magnitude.max(1.));
    assert!((0.001..=0.12001).contains(&peak));
    assert!(divergence < 1e-4);
    for value in total {
        assert!(value.abs() < 1e-3);
    }
}
