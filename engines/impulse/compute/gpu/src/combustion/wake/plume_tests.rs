//! Isolate the projected plume from the candle, ambient wind and shear layer.
use super::*;
use crate::compute::{download, headless};

#[test]
#[ignore = "requires compute adapter"]
fn projected_updraft_draws_air_in_from_both_sides() {
    let (device, queue, _) = pollster::block_on(headless()).unwrap();
    let mut wake = Wake::new(&device, [2.56, 1.6, 2.24], 1. / 240.);
    let parent = storage(&device, 128_u64.pow(3) * 32);
    wake.configure(&device, &Airflow::default(), &Boundary::default(), 0.881);
    wake.set_confinement(0.);
    let plume = Plume {
        origin: [1.28, 0.8, wake.bottom + 0.10],
        radius: 0.08,
        slope: [0., 0.],
        spread: 0.14,
        acceleration: 60.,
        roll_ratio: 0.,
    };
    for source in [Some(plume), None] {
        wake.set_plume(source);
        let mut encoder = device.create_command_encoder(&Default::default());
        for tick in 0..6 {
            wake.advance(&device, &mut encoder, &parent, tick == 0);
        }
        queue.submit([encoder.finish()]);
        let field = download::<[f32; 4]>(&device, &queue, wake.field(), 256 * 80 * wake.layers as usize);
        let sample = |x: usize, z: usize| {
            field[x + 256 * (40 + 80 * z)]
        };
        assert!(field.iter().flatten().all(|x| x.is_finite()));
        if source.is_some() {
            assert!(sample(128, 20)[2] > 0.05);
            assert!(sample(117, 12)[0] > 0.001);
            assert!(sample(137, 12)[0] < -0.001);
        } else {
            assert!(field.iter().all(|v| *v == [0.; 4]));
        }
    }
}

#[test]
#[ignore = "requires compute adapter"]
fn streamwise_rolls_redistribute_the_impulse() {
    let (device, queue, _) = pollster::block_on(headless()).unwrap();
    let mut wake = Wake::new(&device, [2.56, 1.6, 2.24], 1. / 240.);
    let parent = storage(&device, 128_u64.pow(3) * 32);
    wake.configure(&device, &Airflow::default(), &Boundary::default(), 0.881);
    let mut trials = Vec::new();
    for ratio in [0., 0.7] {
        wake.set_plume(Some(Plume {
            origin: [1.28, 0.8, wake.bottom + 0.10],
            radius: 0.08,
            slope: [-0.4, 0.],
            spread: 0.14,
            acceleration: 60.,
            roll_ratio: ratio,
        }));
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        wake.advance(&device, &mut encoder, &parent, false);
        queue.submit([encoder.finish()]);
        let count = 256 * 80 * wake.layers as usize;
        trials.push(download::<[f32; 4]>(&device, &queue, &wake.trial, count));
    }
    let change = |i: usize, axis: usize| {
        trials[1][i][axis] - trials[0][i][axis]
    };
    let mut peak = 0_f32;
    let mut net = 0_f64;
    let mut total = 0_f64;
    for z in 8..44 {
        for y in 8..72 {
            let i = 122 + 256 * (y + 80 * z);
            let dy = change(i, 1) - change(i - 256, 1);
            let dz = change(i, 2) - change(i - 256 * 80, 2);
            assert!((dy + dz).abs() < 1e-6);
            let vertical = change(i, 2);
            peak = peak.max(vertical);
            net += f64::from(vertical);
            total += f64::from(vertical.abs());
        }
    }
    assert!(peak > 0.10);
    assert!(net.abs() < total * 1e-5);
}
