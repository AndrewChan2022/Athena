//! Coupled return puff and wet-wick release for the macro shot.
use super::{Drive, Jet, Result, Vec3, inlet_mode, permeability};
use anyhow::ensure;
use impulse_fields::combustion::wake::Plume;

#[derive(Clone, Copy)]
pub(in super::super) struct Calibration {
    pub(super) pitch: f32,
    pub(super) momentum: f32,
    lag: f32,
    stripping: f32,
    pressure: f32,
    relief: f32,
    lift: f32,
    roll: Option<RollUp>,
    plume: Option<Plume>,
    recovery: f32,
    vent: Option<PorousVent>,
}

fn read(name: &str, default: f32, low: f32, high: f32) -> Result<f32> {
    let value = match std::env::var(name) {
        Ok(text) => text.parse()?,
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => return Err(error.into()),
    };
    ensure!((low..=high).contains(&value), "{name} must lie in [{low}, {high}]");
    Ok(value)
}

pub(super) fn enabled() -> Result<bool> {
    match std::env::var("ATHENA_TEA_CALIBRATION").as_deref() {
        Ok("40j") => Ok(false),
        Ok("40k" | "40l" | "40m" | "40n" | "40o") | Err(std::env::VarError::NotPresent) => inlet_mode(),
        _ => anyhow::bail!("Expected 40j, 40k, 40l, 40m, 40n or 40o for ATHENA_TEA_CALIBRATION"),
    }
}

pub(super) fn phase_l() -> Result<bool> {
    Ok(enabled()? && !matches!(std::env::var("ATHENA_TEA_CALIBRATION").as_deref(), Ok("40k")))
}

pub(super) fn phase_m() -> Result<bool> {
    Ok(enabled()?
        && matches!(
            std::env::var("ATHENA_TEA_CALIBRATION").as_deref(),
            Ok("40m" | "40n" | "40o") | Err(std::env::VarError::NotPresent)
        ))
}

pub(super) fn phase_o() -> Result<bool> {
    Ok(enabled()? && matches!(
        std::env::var("ATHENA_TEA_CALIBRATION").as_deref(),
        Ok("40o") | Err(std::env::VarError::NotPresent)
    ))
}

fn phase_n() -> bool {
    matches!(
        std::env::var("ATHENA_TEA_CALIBRATION").as_deref(),
        Ok("40n" | "40o") | Err(std::env::VarError::NotPresent)
    )
}

// Conductance has memory. Leave the actual mass and oxidation ledger
// in the wick solver. No shot frames or display values drive this state.
#[derive(Clone, Copy, Default)]
struct PoreState {
    first: f32,
    second: f32,
    phase: f32,
    response: f32,
    mixed: f32,
}

#[derive(Clone, Copy)]
struct PorousVent {
    delay: f32,
    contrast: f32,
    frequency: f32,
    thin: f32,
    saturation: f32,
    bend: f32,
    state: PoreState,
}

impl PorousVent {
    fn load() -> Result<Option<Self>> {
        if !phase_o()? {
            return Ok(None);
        }
        Ok(Some(Self {
            delay: read("ATHENA_TEA_PORE_LAG", 0.028, 0., 0.16)?,
            contrast: read("ATHENA_TEA_BURST", 0.83, 0., 1.)?,
            frequency: read("ATHENA_TEA_SHEDDING", 0.25, 0.05, 0.8)?,
            saturation: read("ATHENA_TEA_SATURATION", 0.00021, 0., 0.003)?,
            thin: read("ATHENA_TEA_SHEET", 0.81, 0., 1.)?,
            bend: read("ATHENA_TEA_CURVATURE", 1.35, 0., 2.)?,
            state: PoreState::default(),
        }))
    }

    fn advance(&mut self, rate: f32, dt: f32, speed: f32, diameter: f32, shear: f32) -> f32 {
        let state = &mut self.state;
        // Exact zero-order hold for two equal time constants in series.
        let base = 0.041;
        let excess = (rate - base).max(0.);
        if self.delay > 0. {
            let u = (2. * dt / self.delay).min(80.);
            let decay = (-u).exp();
            let old = state.first;
            state.first = excess + (old - excess) * decay;
            state.second = excess + (state.second - excess) * decay + u * decay * (old - excess);
        } else {
            state.first = excess;
            state.second = excess;
        }
        // Integrate a convective phase, sampling the aperture at midstep.
        let step = std::f32::consts::TAU * self.frequency * speed * dt / diameter;
        let phase = state.phase + 0.5 * step;
        state.phase = (state.phase + step).rem_euclid(std::f32::consts::TAU);
        state.response += (shear - state.response) * (1. - (-dt / 0.024).exp());
        // Fraction of the wake exposed to fresh ambient gas. This is a
        // bulk mixing model for one returning puff, reset on a seek.
        state.mixed += (1. - state.mixed) * (1. - (-dt * shear / 0.075).exp());
        let aperture = (1. + phase.cos()).powi(2) / 1.5;
        let gate = 1. + self.contrast * state.response * (aperture - 1.);
        rate.min(base) + state.second.max(0.) * gate
    }

    fn sheet(self) -> [f32; 4] {
        let strength = self.thin * self.state.response;
        [
            strength,
            strength * self.state.phase.sin(),
            self.bend * self.state.response,
            self.saturation * self.state.mixed,
        ]
    }
}

fn entrainment() -> Result<Option<Plume>> {
    if !phase_n() {
        return Ok(None);
    }
    let mut origin = super::TIP;
    origin[0] -= read("ATHENA_TEA_FETCH", 0.29, 0., 1.2)?;
    origin[2] -= 0.13;
    Ok(Some(Plume {
        origin,
        radius: read("ATHENA_TEA_CORE", 0.228, 0.06, 0.48)?,
        slope: [-read("ATHENA_TEA_TILT", 0.48, 0., 2.)?, 0.],
        spread: read("ATHENA_TEA_SPREAD", 0.18, 0., 0.65)?,
        roll_ratio: read("ATHENA_TEA_PAIR", -0.47, -2., 2.)?,
        acceleration: read("ATHENA_TEA_ENTRAINMENT", 310.0, 0., 800.)?,
    }))
}

fn select_default(legacy: f32, current: f32) -> Result<f32> {
    if phase_m()? {
        Ok(current)
    } else {
        Ok(legacy)
    }
}

pub(super) fn breakdown() -> Result<(f32, f32)> {
    if !phase_m()? {
        return Ok((0., 0.));
    }
    Ok((read("ATHENA_TEA_EXCHANGE", 3.5, 0., 8.)?, read("ATHENA_TEA_BEND", 0.77, 0., 1.)?))
}

pub(super) fn anisotropy() -> Result<f32> {
    let default = if phase_l()? {
        0.98
    } else {
        0.
    };
    read("ATHENA_TEA_ANISOTROPY", default, 0., 1.)
}

// Convected shear layers with signed circulation. All lengths and speeds are
// in gas units. A prescribed pair represents unresolved puff circulation.
#[derive(Clone, Copy)]
struct RollUp {
    strength: f32,
    delay: f32,
    height: f32,
    travel: f32,
    ratio: f32,
    secondary: f32,
    gain: f32,
    duration: f32,
}

impl RollUp {
    fn load() -> Result<Option<Self>> {
        if !phase_l()? || std::env::var_os("ATHENA_TEA_ROLLS").is_some() {
            return Ok(None);
        }
        // A stronger counter-rotating lower roll keeps a separate sheet
        // beneath the updraft. Preserve the original 40L and 40M controls.
        let ratio = if phase_o()? {
            0.65
        } else if phase_n() {
            0.66
        } else {
            select_default(0.72, 0.44)?
        };
        Ok(Some(Self {
            strength: read("ATHENA_TEA_ROLL_GAIN", select_default(1.21, 1.84)?, -2., 2.)?,
            delay: read("ATHENA_TEA_ROLL_DELAY", select_default(0.235, 0.259)?, 0.1, 0.45)?,
            height: read("ATHENA_TEA_ROLL_HEIGHT", select_default(0.454, 0.535)?, 0.2, 0.9)?,
            travel: read("ATHENA_TEA_ROLL_TRAVEL", select_default(0.404, 0.43)?, 0.1, 0.9)?,
            gain: super::puff_gains()?[2],
            duration: if phase_m()? {
                read("ATHENA_TEA_SHEAR_DURATION", 0.165, 0.09, 0.32)?
            } else {
                0.285
            },
            secondary: read("ATHENA_TEA_SECONDARY", select_default(-1.5, -1.45)?, -1.5, 1.5)?,
            ratio: read("ATHENA_TEA_ROLL_RATIO", ratio, -1., 1.)?,
        }))
    }

    fn apply(self, elapsed: f32, speed: f32, pitch: f32, rolls: &mut [[f32; 4]; 6]) {
        let speed = speed * self.gain;
        let age = elapsed - self.delay;
        let phase = age / self.duration;
        if phase <= 0. || phase >= 1. || self.strength == 0. || speed == 0. {
            return;
        }
        let travel = self.travel * speed * elapsed;
        let radius = 0.166 + 0.044 * travel;
        let x = super::TIP[0] - travel;
        let z = super::TIP[2] + self.height + pitch * (travel - 1.);
        let window = (std::f32::consts::PI * phase).sin().powi(2);
        let force = self.strength * window * speed.powi(2) / radius;
        rolls[0] = [x, z, radius, force];
        rolls[1] = [x, z - 1.75 * radius, radius, -self.ratio * force];

        // Place the trailing roll 1.6 inlet wavelengths behind the front.
        // Scale its core and its onset window by convected distance.
        let period = 2. * 0.166 / (0.36 * speed);
        let lag = elapsed - 1.6 * period;
        if lag > 0. && self.secondary != 0. {
            let distance = self.travel * speed * lag;
            let core = 0.58 * radius;
            let rise = (age.min(lag) / period).clamp(0., 1.);
            let strength = self.secondary * force * rise * rise * (3. - 2. * rise);
            rolls[2] = [super::TIP[0] - distance, z - 0.49 * radius, core, strength];
        }
    }
}

impl Calibration {
    pub(in super::super) fn shed(&self, elapsed: f32, rolls: &mut [[f32; 4]; 6]) {
        if let Some(pair) = self.roll {
            pair.apply(elapsed, 6. * self.momentum.sqrt(), self.pitch, rolls);
        }
    }

    pub(in super::super) fn load() -> Result<Option<Self>> {
        if !enabled()? {
            return Ok(None);
        }
        Ok(Some(Self {
            pitch: read("ATHENA_TEA_PITCH", select_default(0.17, 0.2)?, -0.6, 0.6)?,
            momentum: read("ATHENA_TEA_MOMENTUM", select_default(1.11, 1.31)?, 0.25, 2.25)?,
            lag: read("ATHENA_TEA_VENT_LAG", select_default(0.042, 0.057)?, 0.005, 0.15)?,
            stripping: read("ATHENA_TEA_STRIPPING", select_default(3.55, 6.6)?, 0., 8.)?,
            pressure: 0.,
            relief: if phase_m()? {
                read("ATHENA_TEA_RELIEF", 7.0, 0., 10.)?
            } else {
                0.
            },
            lift: if phase_m()? {
                read("ATHENA_TEA_LIFT", 12.0, 0., 16.)?
            } else {
                0.
            },
            roll: RollUp::load()?,
            plume: entrainment()?,
            recovery: 0.,
            vent: PorousVent::load()?,
        }))
    }

    pub(in super::super) fn reset(&mut self) {
        self.pressure = 0.;
        self.recovery = 0.;
        if let Some(vent) = &mut self.vent {
            vent.state = PoreState::default();
        }
    }

    pub(in super::super) fn sheet(&self) -> [f32; 4] {
        self.vent.map_or([0.; 4], PorousVent::sheet)
    }

    pub(in super::super) fn plume(&self) -> Option<Plume> {
        let mut plume = self.plume?;
        plume.acceleration *= self.recovery;
        Some(plume)
    }

    // Rotate the nominal trailing component only, leaving the existing
    // upward draft and short transverse wake terms independent.
    pub(super) fn direction(&self) -> Vec3 {
        Vec3::new(-1., 0.025, self.pitch).normalize()
    }

    pub(in super::super) fn couple(
        &mut self,
        elapsed: f32,
        dt: f32,
        air: &mut Drive,
        jet: &mut Jet,
    ) -> (f32, [f32; 4]) {
        let mut wake = [0.115, 45., 0.2, 0.077];
        if elapsed < 0. {
            return (permeability(*air, *jet), wake);
        }
        let ramp = (elapsed / 0.075).clamp(0., 1.);
        let pulse = (-((elapsed - 0.22) / 0.165).powi(2)).exp();
        let weight = ramp * ramp * (3. - 2. * ramp) * pulse;
        let reference = Vec3::new(-1., 0.025, 0.15).normalize();
        let change = self.direction() * self.momentum.sqrt() - reference;
        air.wind = (Vec3::from(air.wind) + 4.14 * weight * change).to_array();
        jet.velocity = (Vec3::from(jet.velocity) + 3.87 * weight * change).to_array();

        // A crossflow meeting a rising plume spreads the parent source.
        // The shader scales center speed inversely with its growing radius.
        let velocity = Vec3::from(jet.velocity);
        let rise = Vec3::Z * air.wind[2].max(0.);
        let shear = (velocity - rise).length();
        let mixing = weight * (shear / 10.).min(1.);
        wake[2] += 0.16 * mixing;
        wake[1] /= 1. + 0.35 * mixing;

        // Filter excess dynamic pressure in the exposed wick. The wax
        // solver still partitions its finite inventory into vent and oxidation.
        let speed2 = (velocity + Vec3::from(air.wind)).length_squared();
        let drive = ((speed2 - 4.96_f32.powi(2)) / (10_f32.powi(2) - 4.96_f32.powi(2))).clamp(0., 1.);
        self.pressure += (drive - self.pressure) * (1. - (-dt / self.lag).exp());
        let scale = permeability(*air, *jet) * (1. + self.stripping * self.pressure);
        // During unloading the sheltered jet can turn upward and vent
        // more retained condensate. Sample pressure before applying lift
        // so this empirical response cannot drive itself.
        let unloading = (self.pressure - drive).max(0.);
        // Time-filter the deceleration response independently of the wick
        // ledger. Only the refined gas receives this additional momentum.
        // The upward part of the turning jet also deflects compressed air
        // before the pressure has fully relaxed.
        let turning = (velocity.z / 10.).clamp(0., 1.) * self.pressure;
        // Only the returning shear layer can turn the stored impulse.
        // Ramp over the time to convect one inlet diameter.
        let arrival = self.roll.map_or(0., |roll| {
            roll.delay
        });
        let phase = ((elapsed - arrival) * (6. * self.momentum.sqrt() / 0.332)).clamp(0., 1.);
        let developed = phase * phase * (3. - 2. * phase);
        let target = developed * unloading.max(turning);
        self.recovery += (target - self.recovery) * (1. - (-dt / 0.018).exp());
        jet.velocity[2] += self.lift * unloading;
        let mut rate = scale + self.relief * unloading * self.pressure;
        if let Some(vent) = &mut self.vent {
            rate = vent.advance(rate, dt, speed2.sqrt(), 2. * jet.radius.max(0.04), drive.max(self.pressure));
        }
        (rate, wake)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shed_layer_follows_the_puff_and_switches_off() {
        let mut pair = RollUp {
            strength: 1.,
            ratio: 0.5,
            delay: 0.225,
            travel: 0.4,
            height: 0.5,
            gain: 1.,
            duration: 0.285,
            secondary: 0.7,
        };
        let mut rolls = [[0.; 4]; 6];
        for elapsed in [-0.1, 0.1, 0.225, 0.52] {
            pair.apply(elapsed, 6., 0.17, &mut rolls);
            assert_eq!(rolls, [[0.; 4]; 6]);
        }
        pair.apply(0.34, 6., 0.17, &mut rolls);
        let early = rolls;
        pair.apply(0.39, 6., 0.17, &mut rolls);
        assert!(rolls[0][0] < early[0][0] && rolls[0][2] > early[0][2]);
        assert_eq!(rolls[1][3], -0.5 * rolls[0][3]);
        assert!(rolls[2][0] > rolls[0][0] && rolls[2][2] < rolls[0][2]);
        assert!(rolls[2][3] > 0.);
        pair.gain = 0.;
        let mut still = [[0.; 4]; 6];
        pair.apply(0.39, 6., 0.17, &mut still);
        assert_eq!(still, [[0.; 4]; 6]);
    }

    fn vent() -> PorousVent {
        PorousVent {
            delay: 0.05,
            contrast: 0.,
            frequency: 0.25,
            thin: 0.8,
            bend: 1.,
            saturation: 0.0003,
            state: PoreState::default(),
        }
    }

    #[test]
    fn wet_pores_delay_the_pulse_and_replay_after_reset() {
        let mut coarse = vent();
        let mut fine = coarse;
        let result = coarse.advance(1., 0.05, 6., 0.2, 1.);
        let mut split = 0.;
        for _ in 0..10 {
            split = fine.advance(1., 0.005, 6., 0.2, 1.);
        }
        assert!((result - split).abs() < 1e-5);
        assert!((result - (0.041 + 0.959 * (1. - 3. * (-2_f32).exp()))).abs() < 1e-5);
        assert!(fine.advance(0.041, 0.005, 0., 0.2, 0.) > 0.041);
        let mut run = calibration();
        run.vent = Some(fine);
        run.reset();
        assert_eq!(run.sheet(), [0.; 4]);
        let restarted = run.vent.as_mut().unwrap().advance(1., 0.05, 6., 0.2, 1.);
        assert_eq!(restarted, result);
    }

    #[test]
    fn aperture_is_bounded_and_has_unit_mean_under_constant_drive() {
        let mut source = vent();
        source.contrast = 1.;
        source.delay = 0.;
        source.state.response = 1.;
        let mut total = 0.;
        for _ in 0..128 {
            let value = source.advance(1., 1. / 128., 1., 0.25, 1.);
            assert!((0.041..=2.667).contains(&value));
            total += value;
        }
        assert!((total / 128. - 1.).abs() < 1e-5);
    }

    fn calibration() -> Calibration {
        Calibration {
            pitch: 0.15,
            momentum: 1.,
            lag: 0.04,
            stripping: 3.,
            pressure: 0.,
            relief: 0.,
            lift: 0.,
            roll: None,
            plume: None,
            recovery: 0.,
            vent: None,
        }
    }

    fn drive(c: &mut Calibration, dt: f32, speed: f32) -> (f32, [f32; 4]) {
        let mut air = Drive {
            wind: [0., 0., 1.],
            oxygen: 1.,
        };
        let mut jet = Jet {
            radius: 0.1,
            velocity: [-speed, 0., 0.],
        };
        c.couple(0.22, dt, &mut air, &mut jet)
    }

    #[test]
    fn plume_moves_air_without_changing_the_release() {
        let mut active = calibration();
        let mut control = active;
        active.plume = Some(Plume {
            origin: super::super::TIP,
            radius: 0.2,
            slope: [-0.8, 0.],
            spread: 0.18,
            acceleration: 120.,
            roll_ratio: 0.,
        });
        for speed in [14., 14., 12., 0., 0.] {
            assert_eq!(drive(&mut active, 0.02, speed), drive(&mut control, 0.02, speed));
        }
        assert!(active.plume().unwrap().acceleration > 0.);
        for _ in 0..60 {
            drive(&mut active, 0.02, 0.);
        }
        assert!(active.plume().unwrap().acceleration < 1e-6);
        active.reset();
        assert_eq!(active.plume().unwrap().acceleration, 0.);
    }

    #[test]
    fn unloading_uses_prior_pressure_without_self_excitation() {
        let mut control = calibration();
        let mut active = control;
        active.relief = 4.;
        active.lift = 8.;
        assert_eq!(drive(&mut active, 0.05, 12.), drive(&mut control, 0.05, 12.));
        let mut air = Drive {
            wind: [0., 0., 1.],
            oxygen: 1.,
        };
        let mut jet = Jet {
            radius: 0.1,
            velocity: [0.; 3],
        };
        let (vent, _) = active.couple(0.22, 0.01, &mut air, &mut jet);
        let (baseline, _) = drive(&mut control, 0.01, 0.);
        assert_eq!(active.pressure, control.pressure);
        assert!(vent > baseline && jet.velocity[2] > 0.);
        active.reset();
        control.reset();
        assert_eq!(drive(&mut active, 0.01, 0.), drive(&mut control, 0.01, 0.));
    }

    #[test]
    fn pressure_response_is_step_invariant_and_rewinds() {
        let mut full = calibration();
        let mut half = calibration();
        let (vent, wake) = drive(&mut full, 0.04, 12.);
        drive(&mut half, 0.02, 12.);
        let (split, _) = drive(&mut half, 0.02, 12.);
        assert!((vent - split).abs() < 1e-6);
        assert!((full.pressure - (1. - (-1_f32).exp())).abs() < 1e-6);
        assert!(wake[2] > 0.2 && wake[1] < 45.);
        let charged = full.pressure;
        drive(&mut full, 0.04, 0.);
        assert!((full.pressure - charged * (-1_f32).exp()).abs() < 1e-6);
        full.reset();
        assert_eq!(drive(&mut full, 0.04, 12.).0, vent);
    }

    #[test]
    fn rotating_an_inlet_keeps_its_nominal_momentum() {
        let mut c = calibration();
        c.momentum = 1.44;
        for pitch in [-0.6, 0., 0.6] {
            c.pitch = pitch;
            let axis = c.direction() * c.momentum.sqrt();
            assert!((axis.length_squared() - c.momentum).abs() < 1e-6);
            assert_eq!(axis.z.signum(), pitch.signum());
        }
    }

    #[test]
    fn initial_blowout_is_independent_of_return_controls() {
        let mut c = calibration();
        c.pitch = -0.4;
        c.momentum = 1.8;
        let mut air = Drive {
            wind: [-1., 0., 1.],
            oxygen: 1.,
        };
        let mut jet = Jet {
            radius: 0.1,
            velocity: [-6., 0., 0.],
        };
        let expected = permeability(air, jet);
        let (vent, _) = c.couple(-0.1, 0.005, &mut air, &mut jet);
        assert_eq!(air.wind, [-1., 0., 1.]);
        assert_eq!(jet.velocity, [-6., 0., 0.]);
        assert_eq!(vent, expected);
        assert_eq!(c.pressure, 0.);
    }
}
