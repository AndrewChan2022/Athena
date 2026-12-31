//! A macro tea-light shot. Geometry and light are authored in solver units.
//! Neither the solver nor the path tracer consumes the reference photographs.
pub(super) mod optics;
pub(super) mod calibration;
mod surfaces;
pub(super) mod transport;
mod wick;
pub(super) use wick::Wick;
use super::burner::Candle;
use anyhow::Result;
use athena_prism::{
    Camera, Material, Mesh, NodeId, Scene, Vertex, View,
    capture::Headless,
    geometry::solids,
    raytracing::path::{Bsdf, Environment, Lens, Lighting, Rectangle, ResidentSample, SceneSample},
};
use glam::{DMat4, DVec3, Vec2, Vec3};
use impulse_fields::combustion::candle::{Drive, Jet};
use std::f64::consts::FRAC_PI_2;

// WEDO paraffin tealight 3 and the NIST paraffin net calorific value.
// See the measurement notes in showcase/tealight/README.md.
pub(super) const CONSUMPTION_G_H: f32 = 2.69;
pub(super) const HEAT_KJ_G: f32 = 43.3;
const WAX: f64 = 1.409;
const WICK_X: f64 = 0.010;
const DISTANCE: f64 = 7.8;
const HEIGHT: f64 = 2.10;
const PITCH: f64 = 0.105;

// The wick sits near the right side of the gas domain, leaving room
// for a leftward puff. Keep the emitter proposal in the same units.
// One scene unit spans the nominal 38 mm cup diameter.
pub(super) const METERS_PER_UNIT: f32 = 0.038;
pub(super) const SCALE: f32 = 0.554;
const EXTENT: [f32; 3] = [3.5, 1.6, 2.56];
const TIP: [f32; 3] = [3.03, 0.8, 0.513];

pub(super) const EXTINCTION: f32 = 1440.;

// Keep historical wake modes reproducible with one switch.
fn coupled_wake() -> bool {
    !matches!(std::env::var("ATHENA_TEA_REFINEMENT").as_deref(), Ok("on" | "off"))
}

fn puff_gains() -> Result<[f32; 3]> {
    let gains = match std::env::var("ATHENA_TEA_PUFFS") {
        Ok(text) => parse_airflow::<3>(&text)?,
        Err(std::env::VarError::NotPresent) => [0.82, 1.0, 1.0],
        Err(error) => return Err(error.into()),
    };
    for gain in gains {
        anyhow::ensure!(gain >= 0., "Puff strengths must be nonnegative");
    }
    Ok(gains)
}

// The historical wake modes retain their original analytic flow sources.
fn inlet_mode() -> Result<bool> {
    match std::env::var("ATHENA_TEA_JET").as_deref() {
        Ok("inlet") => Ok(true),
        Ok("analytic") => Ok(false),
        Err(std::env::VarError::NotPresent) => Ok(coupled_wake()),
        _ => anyhow::bail!("ATHENA_TEA_JET must be inlet or analytic"),
    }
}

pub(super) fn optical_extinction() -> Result<f32> {
    let gain = match std::env::var("ATHENA_TEA_OPACITY") {
        Ok(text) => text.parse::<f32>()?,
        Err(std::env::VarError::NotPresent) if coupled_wake() => 1.18,
        Err(std::env::VarError::NotPresent) => 1.,
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!((0.0..=3.0).contains(&gain), "Invalid mist opacity scale");
    Ok(EXTINCTION * gain)
}
pub(super) const PRE_ROLL: f32 = 2.5;

pub(super) fn mist(device: &wgpu::Device, dt: f32) -> Result<athena::rt::volume::Mist> {
    use athena_impulse::airflow::{Airflow, Boundary, Emitter, Envelope, Obstacle, Source};

    let mut mist = athena::rt::volume::Mist::new(device, EXTENT, TIP, dt)?;
    let tip = Vec3::from(TIP);
    let wax = tip.z - 0.086 / SCALE;
    let table = wax - 0.4145 / SCALE;
    let base = Vec3::new(tip.x - WICK_X as f32 / SCALE, tip.y + 0.009 / SCALE, table);
    // Static collision proxies in the gas frame. The filled sleeve and
    // wax share a flat top, slightly below the rolled aluminum lip.
    let wall = Boundary {
        solids: vec![
            Obstacle::Plane {
                point: base,
                normal: Vec3::Z,
            },
            Obstacle::Cylinder {
                base,
                radius: 0.507 / SCALE,
                height: wax - table,
            },
            Obstacle::Cylinder {
                base: Vec3::new(tip.x, tip.y, wax),
                radius: 0.012 / SCALE,
                height: tip.z - wax,
            },
        ],
        thickness: 0.045,
        drag: 84.,
    };
    // Resolved puff at the right edge of the patch. The parent retains
    // the sheltered wick drive. The inlet clock starts at PRE_ROLL.
    let mut air = Airflow::default();
    if inlet_mode()? {
        use athena_impulse::airflow::RoundInlet;
        let gains = puff_gains()?;
        // The driving profile occupies a short slab by the right
        // boundary. Projection and advection must carry it to the wick.
        let offsets = jet_timing()?;
        let tuning = calibration::Calibration::load()?;
        for (gain, start, duration, radius, pitch) in [
            (gains[0], 2.55, 0.31, 0.114, -0.12),
            (gains[1], 2.97 + offsets[0], 0.32, 0.145, -0.06),
            (
                gains[2] * tuning.map_or(1., |c| {
                    c.momentum.sqrt()
                }),
                3.51 + offsets[1],
                0.31,
                0.166,
                tuning.map_or(0.15, |c| {
                    c.pitch
                }),
            ),
        ] {
            if gain > 0. {
                air.add(Source::Inlet(RoundInlet {
                    center: Vec3::new(3.56, tip.y, tip.z + 0.16),
                    direction: Vec3::new(-1., 0.025, pitch).normalize(),
                    radius,
                    lip_width: 0.030,
                    length: 0.19,
                    speed: 6. * gain,
                    start: start - PRE_ROLL,
                    duration,
                    disturbance: 0.21,
                    strouhal: 0.36,
                }));
            }
        }
    } else {
        air.add(Source::Jet(Emitter {
            center: Vec3::new(3.49, tip.y, tip.z + 0.16),
            direction: Vec3::new(-1., 0.025, -0.15).normalize(),
            radius: 0.095,
            speed: 3.6,
            spread: 0.13,
            envelope: Envelope::Pulse {
                start: 2.55 - PRE_ROLL,
                duration: 0.31,
            },
        }));
    }
    // Two finite puffs represent the onset and the weaker return of the breath.
    // Their return flow entrains ambient air without adding a net axial flux.
    let gains = match std::env::var("ATHENA_TEA_RINGS") {
        Ok(text) => parse_airflow::<2>(&text)?,
        Err(std::env::VarError::NotPresent) if !inlet_mode()? && coupled_wake() => [0.38, 0.60],
        Err(std::env::VarError::NotPresent) => [0.; 2],
        Err(error) => return Err(error.into()),
    };
    for (gain, center, pitch, radius, speed, translation, start, duration) in [
        (gains[0], [3.08, 0.80, 0.58], 0.04, 0.245, 2.65, 2.85, 2.99, 0.73),
        (gains[1], [3.06, 0.79, 0.54], 0.46, 0.227, 2.95, 2.22, 3.47, 0.69),
    ] {
        if gain != 0. {
            air.add(Source::VortexRing {
                center: Vec3::from(center),
                direction: Vec3::new(-1., 0., pitch).normalize(),
                radius,
                speed: speed * gain,
                translation,
                start: start - PRE_ROLL,
                duration,
            });
        }
    }
    mist.configure_airflow(device, &air, &wall, table - 0.10);
    use impulse_fields::combustion::wake::Turbulence;
    let model = match std::env::var("ATHENA_TEA_LES") {
        Ok(name) if name == "off" => Turbulence::Off,
        Ok(name) if name == "smagorinsky" => Turbulence::Smagorinsky { cs: 0.16 },
        Ok(name) if name == "wale" => Turbulence::Wale { cw: 0.5 },
        Err(std::env::VarError::NotPresent) => Turbulence::Wale { cw: 0.5 },
        _ => anyhow::bail!("ATHENA_TEA_LES must be off, smagorinsky or wale"),
    };
    mist.set_turbulence(model);
    if inlet_mode()? {
        // Measure physical roll-up without an artificial curl boost.
        mist.wake_mut().set_confinement(0.);
        let (exchange, bend) = calibration::breakdown()?;
        mist.wake_mut().set_breakdown(exchange, bend);
    }
    use impulse_fields::combustion::wake::VortexSettings;
    let particles = match std::env::var("ATHENA_TEA_VORTICES") {
        Ok(mode) if mode == "off" => None,
        Ok(mode) if mode == "on" => Some(VortexSettings::default()),
        Err(std::env::VarError::NotPresent) => Some(VortexSettings::default()),
        _ => anyhow::bail!("ATHENA_TEA_VORTICES must be on or off"),
    };
    mist.wake_mut().set_vortex_particles(device, particles);
    let smoke = match std::env::var("ATHENA_TEA_SMOKE") {
        Ok(scale) => scale.parse::<f32>()?,
        Err(std::env::VarError::NotPresent) => 1.4,
        Err(error) => return Err(error.into()),
    };
    mist.set_aerosol_yield(smoke)?;
    let dispersion = match std::env::var("ATHENA_TEA_DISPERSION") {
        Ok(text) => text.parse::<f32>()?,
        Err(std::env::VarError::NotPresent) if calibration::phase_o()? => 0.165,
        Err(std::env::VarError::NotPresent) if calibration::phase_m()? => 0.22,
        Err(std::env::VarError::NotPresent) if calibration::phase_l()? => 0.61,
        Err(std::env::VarError::NotPresent) if inlet_mode()? => 0.76,
        Err(std::env::VarError::NotPresent) if coupled_wake() => 0.35,
        Err(std::env::VarError::NotPresent) => 0.,
        Err(error) => return Err(error.into()),
    };
    mist.set_dispersion(dispersion)?;
    mist.set_anisotropy(calibration::anisotropy()?)?;
    match std::env::var("ATHENA_TEA_REPLAY_DRIVER") {
        Ok(text) => {
            mist.set_replay_driver(device, text.parse()?)?;
            if let Ok(amount) = std::env::var("ATHENA_TEA_OBSERVER_ANISOTROPY") {
                mist.set_anisotropy(amount.parse()?)?;
            }
        }
        Err(std::env::VarError::NotPresent) => {}
        Err(error) => return Err(error.into()),
    }
    use impulse_fields::combustion::wake::refinement::RefinementSettings;
    match std::env::var("ATHENA_TEA_REFINEMENT").as_deref() {
        Ok("off") => {}
        mode @ (Ok("on" | "coupled") | Err(std::env::VarError::NotPresent)) => {
            let capacity = match std::env::var("ATHENA_TEA_BLOCKS") {
                Ok(text) => text.parse::<u32>()?,
                Err(std::env::VarError::NotPresent) if matches!(mode, Ok("on")) => 4096,
                Err(std::env::VarError::NotPresent) => 5120,
                Err(error) => return Err(error.into()),
            };
            anyhow::ensure!((1..=8192).contains(&capacity), "Invalid fine block budget");
            mist.set_refinement(device, Some(RefinementSettings {
                focus: [TIP[0], TIP[1], TIP[2] + 0.075],
                radius: 0.105,
                gradient: 48.,
                spin: 120.,
                relaxation: 56.,
                capacity,
            }))?;
            if !matches!(mode, Ok("on")) {
                mist.enable_coupling(device)?;
            }
        }
        _ => anyhow::bail!("ATHENA_TEA_REFINEMENT must be coupled, on or off"),
    }
    match std::env::var("ATHENA_TEA_CONDENSATION").as_deref() {
        Ok("legacy") => {}
        Ok("delayed") | Err(std::env::VarError::NotPresent) => {
            mist.set_condensation(0.075, 12.)?;
        }
        _ => anyhow::bail!("ATHENA_TEA_CONDENSATION must be delayed or legacy"),
    }
    let diagnostics = std::env::var_os(transport::PATH).is_some();
    if diagnostics || std::env::var_os("ATHENA_TEA_TRACERS").is_some() {
        let mut seeds = Vec::with_capacity(256);
        for i in 0..256 {
            let phase = 2.399963 * i as f32;
            let r = 0.034 * (-((i as f32 + 0.5) / 256.).ln()).sqrt();
            seeds.push([
                TIP[0],
                TIP[1] + 3.35 * r * phase.cos(),
                TIP[2] + 0.075 + 0.77 * r * phase.sin(),
                68. / 24. - PRE_ROLL,
            ]);
        }
        if diagnostics {
            transport::add_contours(&mut seeds);
        }
        mist.wake_mut().set_tracers(device, &seeds);
    }
    Ok(mist)
}

pub(super) fn gas(
    device: &wgpu::Device,
    mut domain: impulse_fields::combustion::Domain,
) -> Box<impulse_fields::combustion::candle::Candle> {
    use impulse_fields::combustion::candle;
    domain.confinement = 7.3;
    domain.spacing = EXTENT.map(|length| {
        length / 128.
    });
    let mut gas = candle::Candle::new(device, domain, TIP, candle::Material::default());
    gas.set_fuel_properties(CONSUMPTION_G_H / 3.6, HEAT_KJ_G);
    gas.set_mixing_length(0.682);
    gas.set_reaction_rate(44.);
    gas.set_soot_kinetics(103., 0.001);
    Box::new(gas)
}

fn shot_camera(seconds: f64) -> Camera {
    let drift = (1. - (-seconds / 2.15).exp()) / (1. - (-4.0_f64 / 2.15).exp());
    Camera {
        target: DVec3::new(-0.028 - drift * 0.047, 0., WAX + 0.165 + drift * 0.080),
        radius: DISTANCE / 3.6,
        azimuth: -FRAC_PI_2 + 0.0054 * drift,
        elevation: PITCH - 0.011 * drift,
        zoom: 1.,
        perspective: true,
    }
}

/// Opt-in diagnostic. Match the RT lens at the nominal display resolution.
pub(super) fn trace_report(
    mist: &mut athena::rt::volume::Mist,
    gpu: &Headless,
    frame: u32,
) -> u64 {
    let mut bytes = 0;
    let mut camera = shot_camera(f64::from(frame) / 24.);
    camera.zoom = 2. * DISTANCE / (3.6 * HEIGHT);
    if let Some(counts) = mist.refinement_counts(&gpu.device, &gpu.queue) {
        bytes += size_of_val(&counts) as u64;
        eprintln!("AMR {frame} {counts:?}");
    }
    let mut columns = Vec::new();
    let tracers = mist.wake_mut().tracers(&gpu.device, &gpu.queue);
    bytes += size_of_val(tracers.as_slice()) as u64;
    for [x, y, z, active] in tracers.into_iter().take(256) {
        if active > 0. {
            let world = origin() + DVec3::from_array([x, y, z].map(f64::from)) * f64::from(SCALE);
            columns.push(camera.project(world, glam::DVec2::new(768., 432.)).x);
        }
    }
    columns.sort_by(f64::total_cmp);
    if !columns.is_empty() {
        let count = columns.len();
        eprintln!("DYE {frame} {count} {:.3} {:.3}", columns[(count - 1) / 10], columns[count / 2]);
    }
    bytes
}

pub(super) fn origin() -> DVec3 {
    DVec3::new(WICK_X, -0.009, WAX + 0.086) - DVec3::from_array(TIP.map(f64::from)) * f64::from(SCALE)
}

pub(super) fn calibrate(flame: &mut athena::rt::Flame) -> Result<()> {
    let origin = origin();
    let extent = EXTENT.map(|length| {
        length * SCALE
    });
    // Only the nested front emits. Residual hot gas scatters after quenching.
    flame.reaction_response(1., 0., TIP[2] * SCALE, 0.081)?;
    flame.calibrate(origin, extent, [0.; 3], 1. / SCALE, 1.92)
}

// Approximate pressure-driven release with a fitted crosswind threshold.
// Keep unreleased tracer in the wick reservoir between gusts.
pub(super) fn permeability(air: Drive, jet: Jet) -> f32 {
    let speed = (Vec3::from(air.wind) + Vec3::from(jet.velocity)).length();
    let q = ((speed - 4.96) / 2.2).clamp(0., 1.);
    0.041 + 0.167 * q * q * (3. - 2. * q)
}

// The leading edge of the puff reaches the exposed plume before it
// reaches the sheltered wick. Velocity in gas units per second.
pub(super) fn crosswind(t: f32) -> [f32; 3] {
    let front = (-((t - 2.715) / 0.065).powi(2)).exp();
    let downwash = (-((t - 2.749) / 0.054).powi(2)).exp();
    [-3.85 * front - 1.37 * downwash, 0.12 * front, -0.31 * front - 1.79 * downwash]
}

pub(super) const WAKE_START: f32 = 2.76;

// Dimensionless corrections to the leading, sweep and late airflow pulses.
// fit_tealight.py fits these once per shot. Production needs no camera input.
const FIT: [f32; 5] = [0.205336, 0.429826, -0.139403, 0.321151, -0.412153];

fn parse_airflow<const N: usize>(text: &str) -> Result<[f32; N]> {
    let mut controls = [0.; N];
    let mut parts = text.split(',');
    for value in &mut controls {
        *value = parts.next().ok_or_else(|| {
            anyhow::anyhow!("Expected {N} airflow coefficients")
        })?.trim().parse::<f32>()?;
        anyhow::ensure!((-1.0..=1.0).contains(value), "Airflow correction outside [-1, 1]");
    }
    anyhow::ensure!(parts.next().is_none(), "Too many airflow coefficients");
    Ok(controls)
}

const CIRCULATION: [f32; 6] = [0.210226, -0.030073, -0.709881, 0.940496, -1.0, 1.0];

pub(super) fn circulation() -> Result<[f32; 6]> {
    match std::env::var("ATHENA_TEA_ROLLS") {
        Ok(text) => parse_airflow(&text),
        Err(std::env::VarError::NotPresent) if inlet_mode()? => Ok([0.; 6]),
        Err(std::env::VarError::NotPresent) if coupled_wake() => {
            Ok([0.21, 0.06, 0.58, -0.42, -0.68, 0.62])
        }
        Err(std::env::VarError::NotPresent) => Ok(CIRCULATION),
        Err(error) => Err(error.into()),
    }
}

// Signed stream-function modes. Evaluate in simulation time, independent
// of camera sample counts. The initial puff precedes the upper return flow.
pub(super) fn rolls(time: f32, fit: [f32; 6]) -> [[f32; 4]; 6] {
    if time < WAKE_START {
        return [[0.; 4]; 6];
    }
    let pulse = |center: f32, width: f32| {
        (-((time - center) / width).powi(2)).exp()
    };
    [
        [2.06, 0.68, 0.32, 27. * fit[0] * pulse(3.32, 0.23)],
        [1.72, 1.04, 0.38, 38. * fit[1] * pulse(3.55, 0.29)],
        [2.30, 0.94, 0.32, -55. * fit[2] * pulse(3.84, 0.17)],
        [2.75, 1.01, 0.26, 51. * fit[3] * pulse(3.88, 0.14)],
        [1.95, 0.74, 0.24, 42. * fit[4] * pulse(3.86, 0.15)],
        [2.63, 0.57, 0.17, -39. * fit[5] * pulse(3.79, 0.17)],
    ]
}

pub(super) fn airflow() -> Result<[f32; 5]> {
    match std::env::var("ATHENA_TEA_AIRFLOW") {
        Ok(text) => parse_airflow(&text),
        Err(std::env::VarError::NotPresent) if inlet_mode()? => {
            if calibration::phase_m()? {
                Ok([0.15, -0.04, -0.65, 0.35, 0.01])
            } else if calibration::enabled()? {
                Ok([0.15, -0.04, -0.65, -0.33, -0.32])
            } else {
                Ok([0.15, -0.04, -0.65, 0.64, 0.16])
            }
        }
        Err(std::env::VarError::NotPresent) if coupled_wake() => {
            Ok([0.205336, 0.17, -0.139403, 0.66, -0.31])
        }
        Err(std::env::VarError::NotPresent) => Ok(FIT),
        Err(error) => Err(error.into()),
    }
}

/// Horizontal return pulse, independent of the vertical lift and the optical gain.
pub(super) fn rebound() -> Result<f32> {
    match std::env::var("ATHENA_TEA_REBOUND") {
        Ok(text) => {
            let gain = text.parse::<f32>()?;
            anyhow::ensure!((0.0..=2.0).contains(&gain), "Invalid rebound scale");
            Ok(gain)
        }
        Err(std::env::VarError::NotPresent) if calibration::phase_m()? => Ok(0.61),
        Err(std::env::VarError::NotPresent) if calibration::enabled()? => Ok(0.46),
        Err(std::env::VarError::NotPresent) if inlet_mode()? => Ok(0.08),
        Err(std::env::VarError::NotPresent) if coupled_wake() => Ok(0.48),
        Err(std::env::VarError::NotPresent) => Ok(1.),
        Err(error) => Err(error.into()),
    }
}

/// Offset the early sweep and the later return independently, in seconds.
pub(super) fn jet_timing() -> Result<[f32; 2]> {
    match std::env::var("ATHENA_TEA_JET_TIMING") {
        Ok(text) => {
            let offsets = parse_airflow::<2>(&text)?;
            anyhow::ensure!(
                offsets.iter().all(|t| t.abs() <= 0.12),
                "Jet timing offsets must be within 120 ms"
            );
            Ok(offsets)
        }
        Err(std::env::VarError::NotPresent) if calibration::phase_m()? => Ok([-0.053, 0.013]),
        Err(std::env::VarError::NotPresent) if calibration::enabled()? => Ok([-0.053, -0.017]),
        Err(std::env::VarError::NotPresent) if inlet_mode()? => Ok([-0.053, 0.008]),
        Err(std::env::VarError::NotPresent) => Ok([0.; 2]),
        Err(error) => Err(error.into()),
    }
}

pub(super) fn draught(
    time: f32,
    mut air: Drive,
    mut jet: Jet,
    fit: [f32; 5],
    rebound_scale: f32,
    offsets: [f32; 2],
) -> (Drive, Jet) {
    if time < WAKE_START {
        let t = time - 0.136;
        let gust = (-((t - 2.78) / 0.122).powi(2)).exp();
        let settling = 1. - (-3. * t.max(0.)).exp();
        air.wind[0] *= 0.26;
        air.wind[1] *= 0.33;
        air.wind[2] -= 0.68 * settling;
        jet.radius = 0.084;
        jet.velocity = [-2.45 * gust, 0.32 * gust, 0.11 * gust];
        return (air, jet);
    }
    // A sheltered wick sees less of the initial crosswind. A second,
    // broader pulse then carries the first roll away before the final puff.
    let pulse = |center: f32, width: f32| {
        (-((time - center) / width).powi(2)).exp()
    };
    let leading = pulse(2.83, 0.105);
    let rebound = pulse(3.10 + offsets[0], 0.085);
    let sweep = pulse(3.184 + offsets[0], 0.125);
    let wake = pulse(3.449 + offsets[0], 0.076);
    let trailing = pulse(3.73 + offsets[1], 0.165);
    let eddy = pulse(3.936 + offsets[1], 0.038);
    let roll = pulse(3.714 + offsets[1], 0.054);
    let tail = pulse(3.786 + offsets[1], 0.041);
    let recoil = pulse(3.852 + offsets[1], 0.044);
    air.wind = [
        -0.62 - 0.48 * leading - 2.55 * sweep - 4.14 * trailing,
        0.04,
        0.06 + 0.25 * sweep + 1.68 * trailing,
    ];
    jet.radius = 0.067 + 0.05 * leading + 0.034 * sweep + 0.028 * trailing;
    jet.velocity = [
        -1.16 - 1.57 * leading - 2.2 * sweep - 3.87 * trailing
            + 11.51 * rebound_scale * roll - 4.8 * tail - 2.22 * recoil + 2.42 * eddy,
        -0.54 * leading + 2.4 * sweep - 3.65 * wake + 5.83 * roll - 4.1 * tail + 4.1 * eddy,
        -0.42 - 0.36 * leading + 2.32 * rebound + 5.23 * wake - 0.26 * trailing
            + 10.51 * roll - 5.9 * tail + 9.1 * recoil + 2.78 * eddy,
    ];
    air.wind[0] += 0.96 * fit[0] * leading + 1.40 * fit[1] * sweep + 1.80 * fit[3] * trailing;
    // Advance the middle sweep without increasing its total impulse.
    // The two equal-area lobes affect neither the flame nor the shot clock.
    air.wind[0] += 0.92 * (pulse(3.31 + offsets[0], 0.095) - pulse(3.10 + offsets[0], 0.095));
    air.wind[2] += 0.85 * fit[2] * sweep + 1.12 * fit[4] * trailing;
    (air, jet)
}

// The background is an analytic far-field light rig. Integrate the defocused
// highlights against a clipped exit pupil once, independently of the near lens.
fn sky() -> Result<Environment> {
    let [width, height] = [3072_u32, 1536];
    let pitch = PITCH as f32;
    let mut pixels = vec![[0.00032, 0.00030, 0.00018]; (width * height) as usize];
    let lights = [
        (Vec2::new(624., 21.), 106., Vec3::new(1.45, 0.80, 0.123)),
        (Vec2::new(485., 132.), 111., Vec3::new(0.0063, 0.0051, 0.002)),
        (Vec2::new(136., 311.), 126., Vec3::new(0.0015, 0.001, 0.00032)),
        (Vec2::new(585., 376.), 105., Vec3::new(0.008, 0.006, 0.003)),
        (Vec2::new(429., 408.), 98., Vec3::new(0.052, 0.041, 0.026)),
        (Vec2::new(612., 41.), 115., Vec3::new(0.023, 0.017, 0.007)),
        (Vec2::new(-131., 205.), 200., Vec3::new(0.007, 0.005, 0.001)),
        // A narrow warm source reflected at grazing incidence on the pool.
        (Vec2::new(412., -179.), 56., Vec3::new(0.48, 0.375, 0.165)),
        (Vec2::new(422., -321.), 144., Vec3::new(0.022, 0.016, 0.006)),
        (Vec2::new(514., -246.), 124., Vec3::new(0.029, 0.02, 0.01)),
        (Vec2::new(282., -117.), 149., Vec3::new(0.009, 0.007, 0.001)),
        (Vec2::new(440., 116.), 117., Vec3::new(0.0016, 0.0015, 0.00041)),
        (Vec2::new(817., 29.), 139., Vec3::new(0.024, 0.014, 0.005)),
    ];
    let center = Vec2::new(384., 216.);
    let k = (DISTANCE / HEIGHT) as f32 * 432.;
    for row in height / 3..height * 2 / 3 {
        let latitude = std::f32::consts::PI * (0.5 - (row as f32 + 0.5) / height as f32);
        for col in width / 6..width / 3 {
            let longitude = std::f32::consts::TAU * ((col as f32 + 0.5) / width as f32 - 0.25);
            let y = latitude.cos() * longitude.cos();
            let z = latitude.sin();
            let forward = y * pitch.cos() - z * pitch.sin();
            let p = center
                + k * Vec2::new(-longitude.sin() * latitude.cos(), -z * pitch.cos() - y * pitch.sin())
                    / forward;
            let mut color = Vec3::new(0.00158, 0.00207, 0.00025);
            color += Vec3::new(0.00464, 0.00198, 0.00026)
                * (-p.distance_squared(Vec2::new(614., 134.)) / 115000.).exp();
            for (light, radius, tint) in lights {
                let offset = (light - center) * 0.105;
                let outside = p.distance(light - offset) / radius;
                let inside = p.distance(light + offset) / radius;
                let r = outside.max(inside);
                if r > 1.12 {
                    continue;
                }
                // Field-dependent vignetting and a narrow dispersive rim
                // at the far aperture. Use angular coordinates for both
                // the direct background and its reflection through glass.
                let disk = 1. / (1. + ((r - 1.) * 206.).exp());
                let edge = (-((r - 0.977) * 48.).powi(2)).exp();
                let highlight = (-((outside - 0.982) * 49.).powi(2)).exp() * disk;
                let glass = Vec3::new(0.18, 0.32, 0.37) * edge;
                // Partial internal reflections collect on the outside rim,
                // strongest on the side opposite the optical axis.
                let radial = (light - center).normalize_or_zero();
                let azimuth = radial.dot((p - light) / radius);
                let glint = ((azimuth - 0.17) * 1.8).clamp(0., 1.);
                let rim = (-((outside - 0.99) * 30.).powi(2)).exp() * disk;
                let illumination = (1.1 - 0.44 * r.powi(2)) * disk;
                color += tint * (Vec3::splat(illumination + 0.48 * highlight + 1.14 * glint * rim) + glass);
            }
            pixels[(row * width + col) as usize] = color.to_array();
        }
    }
    Ok(Environment::new([width, height], pixels)?.bilinear())
}

fn add(scene: &mut Scene, name: &str, mesh: Mesh, center: DVec3, material: Material) -> NodeId {
    let id = scene.add_mesh(mesh);
    scene.add(name, Some(id), None, DMat4::from_translation(center), material)
}

fn studio() -> Result<Lighting> {
    let lights = vec![
        // A high warm bounce card lights the opposite face of the foil
        // in the mirror. Keep the lower edge clear of the viewing cone.
        Rectangle {
            center: DVec3::new(5.1, -9.25, 2.64),
            u: Vec3::X * 4.81,
            v: -Vec3::Z * 1.02,
            radiance: Vec3::new(0.293, 0.277, 0.24),
        },
        Rectangle {
            center: DVec3::new(1.96, -2.23, 1.43),
            u: Vec3::new(0.31, 0.235, 0.),
            v: -Vec3::Z * 1.83,
            radiance: Vec3::new(0.80, 0.81, 0.75),
        },
        Rectangle {
            center: DVec3::new(2.88, -1.35, 1.47),
            u: Vec3::new(2.6, 1.55, 0.),
            v: -Vec3::Z * 1.75,
            radiance: Vec3::new(0.081, 0.089, 0.085),
        },
        Rectangle {
            center: DVec3::new(2.8, 0.9, 1.7),
            u: Vec3::Z * 1.8,
            v: Vec3::Y * 0.56,
            radiance: Vec3::new(0.13, 0.171, 0.3),
        },
        Rectangle {
            center: DVec3::new(-3.15, 1.7, 1.8),
            u: Vec3::X * 0.81,
            v: Vec3::Z * 1.34,
            radiance: Vec3::new(0.23, 0.194, 0.166),
        },
        Rectangle {
            center: DVec3::new(0.92, 2.45, 3.89),
            u: Vec3::X * 0.64,
            v: Vec3::Z * 0.76,
            radiance: Vec3::new(4.35, 4.12, 3.94),
        },
    ];
    Ok(Lighting {
        lights,
        environment: sky()?,
        ..Default::default()
    })
}

// A soft flag crosses the narrow side light ahead of the draught.
// Model the penumbra and core separately from the candle bounce.
fn side_visibility(seconds: f32) -> f32 {
    let cover = |start: f32, end: f32| {
        let f = ((seconds - start) / (end - start)).clamp(0., 1.);
        f * f * (3. - 2. * f)
    };
    1. - (0.32 * cover(0.95, 1.33) + 0.68 * cover(1.21, 1.57))
}

// EV compensation for the measured change in illumination. A locked
// exposure during the leading gust avoids metering the flame itself.
fn sensor_exposure(frame: f32) -> f32 {
    let settle = ((frame - 2.77) / 0.33).clamp(0., 1.);
    let lift = ((frame - 3.21) / 0.79).clamp(0., 1.);
    let ev = 0.04 * settle * settle * (3. - 2. * settle)
        + 0.29 * lift * lift * (3. - 2. * lift);
    3.42 * ev.exp2()
}

pub(super) struct Study {
    candle: Candle,
    scene: Scene,
    lighting: Lighting,
}

impl Study {
    pub(super) fn take_diagnostic_bytes(&mut self) -> u64 {
        std::mem::take(&mut self.candle.diagnostic_bytes)
    }

    pub(super) fn new(gpu: &Headless) -> Result<Self> {
        let mut scene = Scene::default();
        let mut lighting = studio()?;
        let center = DVec3::Z * WAX;
        let metal = add(
            &mut scene,
            "Pressed aluminum",
            surfaces::sleeve()?,
            center,
            Material {
                roughness: 0.464,
                metallic: 0.932,
                ..Material::metal([221, 223, 232])
            },
        );
        lighting.materials.insert(
            metal,
            Bsdf::Layered {
                ior: 1.4,
                anisotropy: 0.07,
                rotation: 0.,
                clearcoat: 0.,
                coat_roughness: 0.1,
            },
        );
        let mut profile = vec![
            (0., -0.33),
            (0.479, -0.33),
            (0.495, -0.007),
            (0.494, -0.001),
            (0.483, -0.006),
        ];
        for i in (0..=60).rev() {
            let r = i as f32 * 0.0075;
            profile.push((r, -0.006 - 0.003 * (r / 0.45).powi(2)));
        }
        let pool = surfaces::wax(&profile)?;
        let wax = add(
            &mut scene,
            "Wax meniscus",
            pool.clone(),
            center,
            Material {
                metallic: 0.,
                roughness: 0.096,
                ..Material::paint([255, 228, 192])
            },
        );
        lighting.materials.insert(
            wax,
            Bsdf::Diffusion {
                ior: 1.43,
                transport: [0.094, 0.064, 0.038],
                transmission: 0.41,
            },
        );
        add(
            &mut scene,
            "Burnished foot",
            surfaces::foot()?,
            center,
            Material {
                metallic: 0.34,
                roughness: 0.455,
                ..Material::metal([247, 197, 134])
            },
        );
        let wick = Wick::install(&gpu.device, &mut scene, &mut lighting, center)?;
        let floor = solids::extrude(&solids::rounded_rect(Vec2::new(4., 3.), 0.015), &[], 0.025, false);
        let glass = add(
            &mut scene,
            "Smoked mirror",
            floor,
            DVec3::new(0., -2.08, WAX - 0.4395),
            Material {
                metallic: 0.,
                roughness: 0.,
                ..Material::paint([255, 255, 255])
            },
        );
        lighting.materials.insert(
            glass,
            Bsdf::Medium {
                ior: 1.59,
                absorption: [3.3, 3.1, 3.6],
            },
        );
        add(
            &mut scene,
            "Back edge of glass",
            solids::extrude(&solids::rounded_rect(Vec2::new(4.01, 0.045), 0.013), &[], 0.082, false),
            DVec3::new(0., 0.967, WAX - 0.45),
            Material {
                roughness: 0.51,
                metallic: 0.63,
                ..Material::metal([48, 44, 32])
            },
        );
        add(
            &mut scene,
            "Surface residue",
            surfaces::residue()?,
            center - DVec3::Z * 0.427,
            Material {
                roughness: 0.97,
                ..Material::paint([40, 34, 25])
            },
        );
        let mut candle = Candle::tea_light(gpu)?;
        candle.embers = Some(wick);
        candle.meniscus = Some(super::pool::Surface::tea_pool(&gpu.device, wax, &pool));
        Ok(Self {
            candle,
            lighting,
            scene,
        })
    }

    pub(super) fn sample(
        &mut self,
        gpu: &Headless,
        seconds: f64,
        f_number: f32,
        focus: Option<f32>,
    ) -> Result<ResidentSample> {
        let (gas, meshes) = self.candle.sample(gpu, seconds as f32)?;
        let mut view = View::new(shot_camera(seconds));
        let frame_time = seconds as f32;
        // Exposure is a property of the frame. The physical lights still
        // change continuously across its shutter interval.
        let shutter = (frame_time * 24.).round() / 24.;
        view.exposure = sensor_exposure(shutter);
        let mut lighting = self.lighting.clone();
        // Overhead bounce fades at extinction.
        let exposure = ((2.797 - frame_time) / 0.034).clamp(0., 1.);
        let proximity = crosswind(frame_time)[0].abs() / 4.05;
        let bounce = exposure * (1. + 1.26 * proximity);
        lighting.lights.push(Rectangle {
            center: DVec3::new(1.93, -1.36, 1.256),
            u: Vec3::new(0.104, 0.181, 0.),
            v: -Vec3::Z * 0.52,
            radiance: Vec3::new(0.9, 0.906, 0.85) * (0.03 + side_visibility(frame_time)),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(-2.08, -8.8, 1.99),
            u: Vec3::X * 9.6,
            v: -Vec3::Z * 4.8,
            radiance: Vec3::new(0.010, 0.009, 0.006),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(-2.68, -2.26, 1.46),
            u: Vec3::X * 2.35,
            v: -Vec3::Z * 2.1,
            radiance: Vec3::new(0.023, 0.018, 0.012),
        });
        lighting.lights.push(Rectangle {
            center: DVec3::new(-0.58, 0.15, 3.78),
            u: Vec3::X * 1.4,
            v: -Vec3::Y * 1.6,
            radiance: Vec3::new(1.76, 1.81, 1.90) + Vec3::new(14.9, 14.4, 7.5) * bounce,
        });
        Ok(ResidentSample {
            meshes,
            volume: Some(gas),
            sample: SceneSample {
                scene: self.scene.clone(),
                view,
                volume: None,
                lighting,
                lens: Some(Lens {
                    focal_mm: (DISTANCE * 36. / HEIGHT) as f32,
                    sensor_height_mm: 36.,
                    f_number,
                    focus_m: focus.unwrap_or(DISTANCE as f32),
                }),
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use impulse_fields::compute::download;

    #[test]
    fn puff_offsets_preserve_ignition_and_separate_sweep_from_lift() {
        let sample = |time, offsets| {
            let air = Drive {
                wind: [0.; 3],
                oxygen: 1.,
            };
            let jet = Jet {
                velocity: [0.; 3],
                radius: 0.08,
            };
            let (air, jet) = draught(time, air, jet, FIT, 1., offsets);
            (air.wind, jet.velocity)
        };
        assert_eq!(sample(2.68, [0.; 2]), sample(2.68, [-0.05, 0.04]));
        // The transverse jet isolates the sweep from the two
        // counteracting horizontal wind corrections.
        let (_, sweep) = sample(3.134, [0.; 2]);
        let (_, early) = sample(3.134, [-0.05, 0.]);
        assert!(early[1] > sweep[1]);
        assert!((early[1] - 2.4).abs() < 0.001);
        let (_, lift) = sample(3.714, [0.; 2]);
        let (_, delayed) = sample(3.714, [0., 0.04]);
        assert!(delayed[2] < lift[2]);
    }

    #[test]
    fn horizontal_rebound_is_independent_of_lift() {
        let sample = |time, gain| {
            let air = Drive {
                wind: [0.; 3],
                oxygen: 1.,
            };
            let jet = Jet {
                velocity: [0.; 3],
                radius: 0.08,
            };
            let (_, jet) = draught(time, air, jet, FIT, gain, [0.; 2]);
            jet.velocity
        };
        assert_eq!(sample(2.68, 0.), sample(2.68, 1.));
        let original = sample(3.714, 1.);
        let weaker = sample(3.714, 0.48);
        assert_eq!(&original[1..], &weaker[1..]);
        assert!((original[0] - weaker[0] - 11.51 * 0.52).abs() < 1e-5);
    }

    #[test]
    fn tealight_sheltered_vent_and_return_flow() {
        let sample = |time| {
            let air = Drive {
                wind: [0.; 3],
                oxygen: 1.,
            };
            let jet = Jet {
                velocity: [0.; 3],
                radius: 0.08,
            };
            let (air, jet) = draught(time, air, jet, FIT, 1., [0.; 2]);
            Vec3::from(air.wind) + Vec3::from(jet.velocity)
        };
        assert!(sample(3.18).x < sample(2.83).x);
        assert!(sample(3.46).z > 3.);
        assert!(sample(3.72).x > 0.);
        assert!(sample(3.8).z < 0.);
        assert!(sample(3.85).z > 3.);
        for tick in 332..=480 {
            let flow = sample(tick as f32 / 120.);
            assert!(flow.is_finite() && flow.length() < 17.);
        }
    }

    #[test]
    fn tealight_rolls_are_local_to_the_wake() {
        assert_eq!(rolls(2.7, [1.; 6]), [[0.; 4]; 6]);
        for row in rolls(3.7, [0.; 6]) {
            assert_eq!(row[3], 0.);
        }
        assert!(parse_airflow::<6>("1,0,0,0,0").is_err());
        let peak = rolls(3.84, [1.; 6]);
        assert!(peak[2][3] < -50.);
    }

    #[test]
    fn tealight_airflow_requires_five_bounded_values() {
        assert_eq!(parse_airflow("-1,0, 0.5,1,0").unwrap(), [-1., 0., 0.5, 1., 0.]);
        for bad in ["0,0", "0,0,0,0,0,0", "0,NaN,0,0,0", "0,0,0,0,1.1"] {
            assert!(parse_airflow::<5>(bad).is_err());
        }
    }

    #[test]
    fn tealight_exposure_is_locked_then_recovers_smoothly() {
        let steady = sensor_exposure(0.);
        assert_eq!(steady, sensor_exposure(66. / 24.));
        assert!(sensor_exposure(3.15) > steady);
        assert!(sensor_exposure(4.) > sensor_exposure(3.15));
        let mut previous = steady;
        for index in 1..=96 {
            let exposure = sensor_exposure(index as f32 / 24.);
            let delta_ev = (exposure / previous).log2().abs();
            assert!(exposure.is_finite() && delta_ev < 0.03);
            previous = exposure;
        }
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn tealight_char_heats_cools_and_replays() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Study::new(&gpu)?;
        let mut sample = |time| -> Result<Vec<[u32; 8]>> {
            let frame = stage.sample(&gpu, time, 3.2, None)?;
            let vertices = &frame.meshes[1].vertices;
            Ok(download(&gpu.device, &gpu.queue, vertices, (vertices.size() / 32) as usize))
        };
        let strength = |vertices: &[[u32; 8]]| {
            let mut red = 0;
            for row in vertices {
                red += row[3] & 255;
            }
            red
        };
        let sheltered = sample(0.)?;
        let exposed = sample(2.82)?;
        let cooled = sample(3.96)?;
        assert!(strength(&exposed) > strength(&cooled));
        assert!(strength(&cooled) > strength(&sheltered));
        for (a, b) in exposed.iter().zip(&sheltered) {
            assert_eq!(&a[..3], &b[..3]);
            assert_eq!(&a[4..], &b[4..]);
        }
        assert!(sample(2.82)? == exposed);
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan ray queries"]
    fn tealight_meniscus_interpolates_and_replays() -> Result<()> {
        let gpu = pollster::block_on(Headless::open_rt())?;
        let mut stage = Study::new(&gpu)?;
        let mut sample = |t: f64| -> Result<Vec<[u32; 8]>> {
            let frame = stage.sample(&gpu, t, 3.2, None)?;
            assert_eq!(frame.meshes.len(), 2);
            let vertices = &frame.meshes[0].vertices;
            let data = download::<[u32; 8]>(
                &gpu.device,
                &gpu.queue,
                vertices,
                (vertices.size() / 32) as usize,
            );
            for cell in &data {
                let position = Vec3::new(
                    f32::from_bits(cell[0]),
                    f32::from_bits(cell[1]),
                    f32::from_bits(cell[2]),
                );
                let normal = Vec3::new(
                    f32::from_bits(cell[4]),
                    f32::from_bits(cell[5]),
                    f32::from_bits(cell[6]),
                );
                assert!(position.is_finite() && position.z.abs() < 0.35);
                assert!((normal.length() - 1.).abs() < 0.001);
            }
            Ok(data)
        };
        let start = sample(0.)?;
        let mid = sample(0.5 / 192.)?;
        assert!(start != mid);
        let late = sample(2.9)?;
        assert!(mid != late);
        assert!(sample(0.5 / 192.)? == mid);
        Ok(())
    }
}
