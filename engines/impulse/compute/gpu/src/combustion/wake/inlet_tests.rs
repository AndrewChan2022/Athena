//! Round jet in initially still air. No prescribed rolls, ring sources,
//! buoyancy or optical particles participate in this experiment.
use super::*;
use crate::compute::{download, headless};
use athena_impulse::airflow::{FlowField, Point, RoundInlet, Source};

const H: f32 = 0.01;
const DT: f32 = 1. / 240.;
const STEPS: [u32; 5] = [32, 48, 60, 72, 96];
type Row = [f32; 4];

#[derive(Debug, Default)]
struct Probe {
    center: f64,
    toroidal: f64,
    peak: f32,
    inward: f64,
    outward: f64,
    shell: u32,
    axial_energy: f64,
    stretch: f64,
    core_energy: f64,
}

fn sample(field: &[Row]) -> Probe {
    let mut probe = Probe::default();
    let strides = [1, 256, 20480];
    let value = |i: usize| {
        Point::from_array(std::array::from_fn(|axis| {
            0.5 * (field[i][axis] + field[i - strides[axis]][axis])
        }))
    };
    // Exclude x < 0.12. The last prescribed sample is at x = 0.09.
    for z in 4..48 {
        for y in 18..62 {
            let radial = Point::new(0., y as f32 - 39.5, z as f32 - 25.5) * H;
            let radius = radial.length();
            if radius > 0.21 {
                continue;
            }
            let normal = radial / radius;
            let tangent = Point::X.cross(normal);
            for x in 12..108 {
                let i = x + 256 * (y + 80 * z);
                let speed = value(i);
                assert!(speed.is_finite());
                let [dx, dy, dz] = strides.map(|step| (value(i + step) - value(i - step)) / (2. * H));
                let omega = Point::new(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
                let stretching = dx * omega.x + dy * omega.y + dz * omega.z;
                let spin = omega.dot(tangent);
                let weight = f64::from(spin.max(0.)).powi(2);
                probe.toroidal += weight;
                probe.center += (x as f64 + 0.5) * f64::from(H) * weight;
                probe.peak = probe.peak.max(spin);
                probe.axial_energy += f64::from(omega.x).powi(2);
                probe.core_energy += f64::from(omega.length_squared());
                probe.stretch += f64::from(omega.dot(stretching).max(0.));
                if (0.14..0.16).contains(&radius) {
                    probe.shell += 1;
                    probe.outward += f64::from(speed.dot(normal).max(0.));
                    probe.inward += f64::from((-speed.dot(normal)).max(0.));
                }
            }
        }
    }
    probe.center /= probe.toroidal.max(1e-15);
    probe.inward /= f64::from(probe.shell);
    probe.outward /= f64::from(probe.shell);
    probe
}

/// Emit a signed midplane curl slice only for the optional teaching plot.
fn print_slice(field: &[Row], tick: u32) {
    for z in 4..48 {
        let mut line = String::new();
        for x in 2..54 {
            // Collocate both derivatives at the same MAC edge, then
            // average four surrounding edges and both central Y slices.
            let mut spin = 0.;
            for y in [39, 40] {
                for k in [z - 1, z] {
                    for j in [x - 1, x] {
                        let i = j + 256 * (y + 80 * k);
                        let dx = field[i + 1][2] - field[i][2];
                        let dz = field[i + 20480][0] - field[i][0];
                        spin += (dz - dx) / (8. * H);
                    }
                }
            }
            line.push_str(&format!(" {spin:.2}"));
        }
        eprintln!("LIP {tick} {z}{line}");
    }
}

#[test]
#[ignore = "requires compute adapter"]
fn inlet_sheds_a_translating_vortex_and_entrains_air() {
    let (device, queue, _) = pollster::block_on(headless()).unwrap();
    let mut wake = Wake::new(&device, [2.56, 1.6, 2.24], DT);
    let parent = storage(&device, 128_u64.pow(3) * 32);
    let mut measurements = Vec::new();
    for (disturbance, exchange) in [(0., 0.), (0.21, 0.), (0.21, 3.5)] {
        wake.set_breakdown(exchange, 0.);
        let inlet = RoundInlet {
            center: Point::new(-0.01, 0.8, 1.14),
            direction: Point::X,
            radius: 0.1,
            lip_width: 0.022,
            length: 0.10,
            speed: 4.1,
            start: 0.,
            duration: 0.20,
            disturbance,
            strouhal: 0.36,
        };
        let mut air = Airflow::default();
        air.add(Source::Inlet(inlet));
        wake.configure(&device, &air, &Boundary::default(), 0.881);
        assert_eq!(wake.layers, 52);
        wake.set_confinement(0.);
        wake.set_turbulence(Turbulence::Wale {
            cw: 0.5,
        });
        // Check the unprojected inlet against the CPU at a nontrivial phase.
        wake.set_time(0.072);
        let mut encoder = device.create_command_encoder(&Default::default());
        wake.advance(&device, &mut encoder, &parent, true);
        queue.submit([encoder.finish()]);
        let trial = download::<Row>(&device, &queue, &wake.trial, 256 * 80 * 52);
        for z in 16..36 {
            for y in 25..55 {
                for x in 0..12 {
                    let face = Point::new(
                        (x + 1) as f32 * H,
                        0.4 + (y as f32 + 0.5) * H,
                        wake.bottom + (z as f32 + 0.5) * H,
                    );
                    let actual = trial[x + 256 * (y + 80 * z)][0];
                    let expected = inlet.velocity(face, 0.072).x;
                    assert!((actual - expected).abs() < 2e-4, "{actual} vs {expected} at {face:?}");
                }
            }
        }
        let mut probes = Vec::new();
        for tick in 0..=96 {
            wake.set_time(tick as f32 * DT);
            let mut encoder = device.create_command_encoder(&Default::default());
            wake.advance(&device, &mut encoder, &parent, tick == 0);
            queue.submit([encoder.finish()]);
            if STEPS.contains(&tick) {
                let field = download::<Row>(&device, &queue, wake.field(), 256 * 80 * 52);
                if disturbance > 0. && exchange == 0. && std::env::var_os("IMPULSE_JET_SLICE").is_some() {
                    print_slice(&field, tick);
                }
                let p = sample(&field);
                eprintln!("JET {disturbance} {exchange} {tick} {p:?}");
                probes.push(p);
            }
        }
        measurements.push(probes);
    }
    for rows in &measurements {
        assert!(rows[1].peak > 1.);
        assert!(rows[3].peak > 1.);
        assert!(rows[3].center > rows[1].center + 2. * f64::from(H));
        assert!(rows[3].stretch > 0. && rows[3].inward > 0. && rows[3].outward > 0.);
        assert!(rows[4].center > rows[3].center);
    }
    let active = &measurements[2][3];
    let base = &measurements[1][3];
    assert!(active.axial_energy.is_finite() && active.axial_energy > 0.);
    assert!((active.axial_energy - base.axial_energy).abs() > 1e-5 * base.axial_energy);
    let quiet = &measurements[0][2];
    let seeded = &measurements[1][2];
    assert!(seeded.axial_energy / seeded.core_energy > quiet.axial_energy / quiet.core_energy);
}
