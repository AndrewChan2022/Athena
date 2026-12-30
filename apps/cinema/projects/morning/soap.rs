//! Drive one conserved film per bubble on the same clock as its shape.
use super::soap_ligament::Detail;
use super::bridge::{Role, Stage};
use super::soap_surface::{self, Skin};
use crate::shots::BUBBLE_RADII;
use anyhow::{Result, ensure};
use glam::{DMat4, DVec3};
use athena_impulse::{
    DT, HZ,
    film::{FoamNetwork, Breakup, BubbleDynamics, CapillaryShape, Drying, FilmFlow, FilmParameters, Gas, SurfaceState},
};
use athena_prism::Scene;
use athena_prism::raytracing::path::{Bsdf, Environment, Lighting};
use std::sync::Arc;

const PUNCTURE_TICK: u32 = 60;
#[cfg(test)]
const EVENT: f64 = PUNCTURE_TICK as f64 * DT;

const AIR: Drying = Drying {
    relative_humidity: 0.35,
    saturated_vapor_density: 0.017,
    transfer_velocity: 0.016,
    hamaker: 4e-20,
    viscosity: 1e-3,
    seed_m: 1e-9,
};

const SIZE: [usize; 2] = [128, 64];
pub(super) const METRES: f64 = 0.05;
const GAS: Gas = Gas {
    ambient_pa: 101325.,
    density: 1.2,
    tension: 0.032,
    drag_coefficient: 0.65,
    damping: 3.8,
};

struct Bubble {
    body: BubbleDynamics,
    phase: f64,
    clear: bool,
    prior: SurfaceState,
    previous_shape: CapillaryShape,
    skin: Skin,
    previous: Vec<f64>,
}

impl Bubble {
    // A drained upper cap and thicker lower reservoir separated by a
    // gently tilted transition. This is the startup field only. Impulse
    // transports both the liquid and the surfactant from this point on.
    fn drained_coating(n: DVec3, u: f64, v: f64, curl: f64, phase: f64) -> f64 {
        // Two counter-rotating eddies fold the transition around the
        // bubble. Work on the sphere to avoid a longitude seam and suppress
        // the disturbance toward both poles. FilmFlow advects it thereafter.
        let equator = (1. - n.z * n.z).powi(2);
        let twist = 3.4 * curl + 0.61 * (3. * v + u + phase).sin();
        let (s, c) = twist.sin_cos();
        let across = u * c - n.z * s;
        let along = n.z * c + u * s;
        let ribbon = (8. * along + 2.4 * across + (5. * v - phase).cos()).sin();
        let drift = 0.068 * (2. * v + phase).cos() + 0.039 * (3. * u - phase).sin();
        let height = n.z + equator * (
            0.108 * u + 0.153 * curl + 0.070 * (4. * v + u).sin() + 0.083 * ribbon + drift
        );
        let reservoir = 0.5 - 0.5 * ((height - 0.015) / 0.34).tanh();
        let depth = 0.5 * (1. - n.z);
        42. + 114. * depth + 398. * reservoir + 86. * depth.powi(4)
    }

    fn new(index: usize, radius: f64) -> Self {
        Self::placed(index, radius, false)
    }

    fn placed(index: usize, radius: f64, contact: bool) -> Self {
        Self::configured(index, radius, contact, false, false)
    }

    fn configured(index: usize, radius: f64, contact: bool, cluster: bool, clear: bool) -> Self {
        let phase = index as f64 * 2.39996;
        let p = FilmParameters {
            radius: radius * METRES,
            density: 1000.,
            gravity: 9.81,
            drag: 2.4,
            elasticity: 6e-6,
            shear: if clear {
                0.42 * phase.cos()
            } else {
                0.85 * phase.cos()
            },
        };
        // The initial coating and residual spin are shot inputs. No time
        // term enters either the coating or the shader.
        let center = [
            [-0.36, 0.10, 1.17],
            [1.04, -0.16, 0.88],
            [-1.64, -0.10, 0.73],
            [1.67, 0.83, 1.74],
            [0.56, -0.35, 1.90],
            [-1.51, 0.40, 1.85],
        ][index];
        let flow = FilmFlow::new(SIZE, p, |n| {
            let u = phase.cos() * n.x + phase.sin() * n.y;
            let v = phase.cos() * n.y - phase.sin() * n.x;
            // Residual vortices in the initial coating are carried by FilmFlow.
            let curl = (-8. * ((u - 0.32).powi(2) + (n.z + 0.12).powi(2))).exp()
                - (-12. * ((u + 0.35).powi(2) + (n.z - 0.25).powi(2))).exp();
            let (s, c) = (3.7 * curl).sin_cos();
            let z = n.z * c + u * s;
            let u = u * c - n.z * s;
            let swirl = (7. * z + 2.2 * u + 1.6 * (3. * v).sin()).sin();
            let h = 430. - 195. * n.z + 105. * swirl + 98. * u * v + 55. * (7. * v + n.z).sin();
            let coverage = 1. + 0.11 * (3. * u - 2. * v + 5. * n.z).sin();
            let coating = if clear {
                Self::drained_coating(n, u, v, curl, phase)
            } else {
                h
            };
            (coating * 1e-9, coverage)
        });
        let mut position = DVec3::from(center) * METRES;
        let mut velocity = DVec3::new(0.002 * phase.sin(), 0., 0.007);
        if contact {
            let side = if index == 0 {
                -1.
            } else {
                1.
            };
            position = DVec3::new(side * 0.93, 0., 1.25) * METRES;
            velocity = DVec3::new(-side * 0.125, 0., 0.007);
        }
        if cluster {
            let [x, z] = [[-1., -0.433], [0., -0.433], [1., -0.433],
                [-0.5, 0.433], [0.5, 0.433], [1.5, 0.433]][index];
            let offset = DVec3::new(x - 0.25, 0., z);
            position = (offset * 0.852 + DVec3::Z * 1.25) * METRES;
            velocity = -offset * 0.014 + DVec3::Z * 0.006;
        }
        let mut body = BubbleDynamics::new(
            flow,
            GAS,
            position,
            velocity,
            0.054 * (phase + 1.).sin(),
        );
        let axis = |z: f64, offset: f64| {
            DVec3::new((phase + offset).cos(), (phase + offset).sin(), z).normalize()
        };
        body.enable_waves(
            [axis(0.36, -0.2), axis(-0.57, 0.72), axis(0.13, -1.13)],
            [0.032, -0.017, 0.009],
        );
        Self {
            prior: body.state(),
            previous_shape: body.shape(),
            skin: Skin::default(),
            phase,
            clear,
            body,
            previous: Vec::with_capacity(SIZE[0] * SIZE[1]),
        }
    }

    fn step(&mut self, time: f64) {
        self.previous.clear();
        self.previous.extend(self.body.film().thickness());
        self.prior = self.body.state();
        self.previous_shape = self.body.shape();
        // A weak upward draft lifts the coating. Cross-flow rolls the
        // film about a tilted axis and excites the free surface mode.
        let q = self.phase + 1.9 * time;
        let (draft, circulation) = if self.clear {
            (0.184, 0.23 + 0.07 * self.phase.cos())
        } else {
            (0.214, 1.)
        };
        let wind = DVec3::new(0.004 * q.cos(), 0.003 * q.sin(), draft + 0.006 * q.sin());
        let spin = DVec3::new(1.9 * q.sin(), 1.2 * (q * 0.65).cos(), 0.48 * q.cos()) * circulation;
        // Prescribed nonuniform wind pressure (Pa), separate from the
        // ambient pressure and net translational drag.
        let pressure = [0.16 * q.sin(), 0.12 * (2.4 * q).cos(), 0.08 * (3.2 * q).sin()];
        self.body.advance_loaded(DT, wind, spin, GAS.ambient_pa, pressure);
    }

    fn transform(&self, fraction: f64) -> DMat4 {
        let end = self.body.state();
        let center = self.prior.center.lerp(end.center, fraction);
        let axes = self.prior.axes.lerp(end.axes, fraction);
        DMat4::from_translation(center / METRES) * DMat4::from_scale(axes / METRES)
    }

    fn sample(&self, fraction: f64) -> Arc<[f32]> {
        let mut values = Vec::with_capacity(self.previous.len());
        for (&a, b) in self.previous.iter().zip(self.body.film().thickness()) {
            values.push(((a + fraction * (b - a)) * 1e9) as f32);
        }
        values.into()
    }
}

#[derive(Default)]
pub(super) struct Bubbles {
    fields: Vec<Bubble>,
    tick: u32,
    pub(super) burst: bool,
    pub(super) contact: bool,
    pub(super) close_up: bool,
    pub(super) merge: bool,
    pub(super) cluster: bool,
    pub(super) ligament: Option<Detail>,
    network: FoamNetwork,
    spray: Option<athena_impulse::film::LigamentSpray>,
    natural: Option<(u32, DVec3, f64)>,
    rupture: Option<Breakup>,
    environment: Option<Environment>,
}

impl Bubbles {
    // Find the first failure from the actual weather and advected film.
    // The prepass permits a slow-motion edit and deterministic random seeks.
    fn failure(air: Drying) -> Result<(u32, DVec3, f64)> {
        let mut probe = Bubble::new(0, BUBBLE_RADII[0]);
        for tick in 1..=8 * HZ {
            probe.step(f64::from(tick - 1) * DT);
            if let Some(axis) = probe.body.dry(DT, air) {
                let duration = probe.body.puncture(axis).duration();
                return Ok((tick, axis, duration));
            }
        }
        anyhow::bail!("film remained intact throughout the eight-second observation")
    }

    fn event_tick(&self) -> u32 {
        match self.natural {
            Some((tick, _, _)) => tick,
            None => PUNCTURE_TICK,
        }
    }

    pub(super) fn study_time(&self, seconds: f64) -> f64 {
        if self.contact || self.cluster || self.merge {
            return seconds / 10.;
        }
        if !self.burst {
            return seconds;
        }
        let event = f64::from(self.event_tick()) * DT;
        if let Some((_, _, duration)) = self.natural {
            if self.close_up {
                return event + (0.74 + 0.075 * seconds) * duration;
            }
            // Show the full drying history and ease into high-speed
            // photography without a cut or a discontinuity in clock rate.
            let onset = 1.45;
            let rate = duration / 2.32;
            let offset = seconds - onset;
            let lead = (offset / onset).clamp(-1., 0.);
            return (event + offset * rate - (event - onset * rate) * lead * lead).max(0.);
        }
        event + (seconds - 0.45) / 320.
    }

    pub(super) fn from_environment(mode: &str) -> Result<Self> {
        let mut set = Self {
            burst: matches!(mode, "soap-burst" | "soap-natural" | "soap-macro"),
            close_up: mode == "soap-macro",
            contact: mode == "soap-contact",
            merge: mode == "soap-merge",
            cluster: mode == "soap-foam",
            ..Self::default()
        };
        if matches!(mode, "soap-natural" | "soap-macro") {
            set.natural = Some(Self::failure(AIR)?);
        }
        if mode == "soap-ligament" {
            let mut hero = Bubble::new(0, BUBBLE_RADII[0]);
            for i in 0..PUNCTURE_TICK {
                hero.step(f64::from(i) * DT);
            }
            let event = hero.body.breakup(DVec3::new(-0.33, -1., 0.36).normalize(), AIR.viscosity);
            let packets = event.sample(event.duration());
            let parcel = packets.drops.iter().max_by(|a, b| {
                a.volume.total_cmp(&b.volume)
            }).ok_or_else(|| {
                anyhow::anyhow!("no rim parcel detached")
            })?;
            set.ligament = Some(Detail::new(parcel.volume));
        }
        if let Some(path) = std::env::var_os("PRISM_SOAP_HDR") {
            let yaw = std::env::var("PRISM_SOAP_YAW").unwrap_or_default();
            let stops = std::env::var("PRISM_SOAP_EV").unwrap_or_default();
            let hdr = Environment::load_hdr_oriented(
                std::path::Path::new(&path),
                if yaw.is_empty() {
                    0.
                } else {
                    yaw.parse()?
                },
                if stops.is_empty() {
                    0.
                } else {
                    stops.parse()?
                },
            )?;
            set.environment = Some(hdr);
        }
        Ok(set)
    }

    pub(super) fn environment(&self) -> Option<&Environment> {
        self.environment.as_ref()
    }

    fn seek(&mut self, seconds: f64) -> f64 {
        let mut time = seconds.max(0.) * f64::from(HZ);
        if (time - time.round()).abs() < 1e-10 {
            time = time.round();
        }
        let next = time.floor() as u32 + 1;
        if self.tick > next || self.fields.is_empty() {
            self.tick = 0;
            self.fields.clear();
            self.rupture = None;
            self.spray = None;
            self.network = FoamNetwork::default();
            if self.merge {
                self.network.settings.rupture_thickness = 65e-9;
                self.network.settings.mobility = 525.;
            }
            for (i, &radius) in BUBBLE_RADII.iter().enumerate() {
                if (self.contact || self.merge) && i >= 2 {
                    break;
                }
                let r = if self.merge {
                    0.59
                } else if self.cluster {
                    0.445
                } else {
                    radius
                };
                self.fields.push(Bubble::configured(
                    i,
                    r,
                    self.contact || self.merge,
                    self.cluster,
                    !self.burst,
                ));
            }
        }
        // Always retain the ticks bracketing the shutter time. A random seek
        // and a sequential render then produce the same field.
        while self.tick < next {
            if self.burst && self.tick == self.event_tick() {
                let axis = match self.natural {
                    Some((_, axis, _)) => axis,
                    None => DVec3::new(-0.33, -1., 0.36).normalize(),
                };
                let event = self.fields[0].body.breakup(axis, AIR.viscosity);
                self.rupture = Some(event);
            }
            for bubble in &mut self.fields {
                bubble.step(f64::from(self.tick) * DT);
            }
            if self.natural.is_some() && self.rupture.is_none() {
                self.fields[0].body.dry(DT, AIR);
            }
            if self.contact {
                let (first, rest) = self.fields.split_at_mut(1);
                first[0].body.resolve_contact(&mut rest[0].body, DT, 0.000012);
            }
            if self.merge || self.cluster {
                let mut bodies: Vec<_> = self.fields.iter_mut().map(|field| {
                    &mut field.body
                }).collect();
                if let Some([keep, remove]) = self.network.resolve(&mut bodies, DT) {
                    self.fields.remove(remove);
                    let joined = &mut self.fields[keep];
                    joined.previous_shape = joined.body.shape();
                    joined.prior = joined.body.state();
                    joined.previous.clear();
                    joined.previous.extend(joined.body.film().thickness());
                    joined.skin = Skin::default();
                }
            }
            self.tick += 1;
        }
        time.fract()
    }

    pub(super) fn update(
        &mut self,
        seconds: f64,
        stage: &Stage,
        scene: &mut Scene,
        lighting: &mut Lighting,
    ) -> Result<()> {
        if let Some(detail) = &mut self.ligament {
            for (&node, role) in &stage.bindings {
                if matches!(role, Role::Bubble) {
                    scene.node_mut(node).visible = false;
                }
            }
            return detail.publish(seconds, scene, lighting);
        }
        // The few milliseconds of open-sheet motion use the coating and
        // geometry at puncture. Never continue the sealed gas model on a hole.
        let event = f64::from(self.event_tick()) * DT;
        let fraction = if self.burst {
            self.seek(seconds.min(event))
        } else {
            self.seek(seconds)
        };
        let spray = self.rupture.as_ref().and_then(|rupture| {
            if seconds > event {
                Some(rupture.sample(seconds - event))
            } else {
                None
            }
        });
        let mut hole = spray.as_ref().map(|state| {
            state.front
        });
        let mut rim = None;
        let mut sheet = None;
        // Stage allocates IDs in shot order and reuses them on each publish.
        let mut fields = self.fields.iter_mut().enumerate();
        for (&node, role) in &stage.bindings {
            if matches!(role, Role::Bubble) {
                let Some((i, bubble)) = fields.next() else {
                    if self.contact || self.merge {
                        scene.node_mut(node).visible = false;
                        continue;
                    }
                    anyhow::bail!("missing film for bubble {node:?}");
                };
                let shape = bubble.previous_shape.interpolate(bubble.body.shape(), fraction);
                let mut transform = bubble.transform(fraction);
                if let Some(state) = &spray {
                    transform = DMat4::from_translation(bubble.body.velocity() * state.time / METRES)
                        * transform;
                }
                let cut = hole.take();
                let material = scene.node(node).material;
                scene.node_mut(node).visible = false;
                if let Some(front) = cut {
                    rim = Some((shape, transform));
                    if front.angle >= std::f64::consts::PI - 1e-7 {
                        // Reserve the same slot for the vanished sheet. The
                        // other bubbles retain their IDs after closure.
                        scene.add("ruptured sheet", None, None, transform, material);
                        continue;
                    }
                }
                let count = [256, 192, 160, 128, 96, 96][i];
                let mesh = scene.add_mesh(bubble.skin.sheet(shape, count, cut)?);
                let node = scene.add("soap sheet", Some(mesh), None, transform, material);
                if cut.is_some() {
                    sheet = Some(node);
                }
                let film = Bsdf::SpectralFilm {
                    ior: 1.333,
                    size: [SIZE[0] as u32, SIZE[1] as u32],
                    thickness_nm: bubble.sample(fraction),
                };
                lighting.materials.insert(node, film);
            }
        }
        ensure!(fields.len() == 0, "bubble count differs from shot");
        if let (Some((shape, transform)), Some(state)) = (rim, spray) {
            if soap_surface::rim(&state, shape, transform, METRES, scene, lighting) {
                if let Some(node) = sheet {
                    scene.node_mut(node).visible = false;
                    lighting.materials.remove(&node);
                }
            }
            if !state.drops.is_empty() {
                let event = self.rupture.as_ref().unwrap();
                let spray = self.spray.get_or_insert_with(|| {
                    let all = event.sample(event.duration());
                    athena_impulse::film::LigamentSpray::solve(
                        all.drops, 1000., GAS.tension, AIR.viscosity,
                    )
                });
                soap_surface::droplets(&state, spray, METRES, scene, lighting)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "complete per-parcel 3D fluid simulation"]
    fn all_emissions_resolve_independently() -> Result<()> {
        for natural in [false, true] {
            let mut set = Bubbles {
                burst: true,
                ..Default::default()
            };
            if natural {
                set.natural = Some(Bubbles::failure(AIR)?);
            }
            set.seek(f64::from(set.event_tick()) * DT);
            let event = set.rupture.as_ref().unwrap();
            let sources = event.sample(event.duration()).drops;
            println!("solving {} sources, natural {natural}", sources.len());
            let spray = athena_impulse::film::LigamentSpray::solve(sources, 1000., GAS.tension, AIR.viscosity);
            assert_eq!(spray.packets.len(), sources.len());
            let mut children = 0;
            let mut split = 0;
            for (packet, source) in spray.packets.iter().zip(sources) {
                assert_eq!(packet.source.birth, source.birth);
                assert_eq!(packet.source.volume, source.volume);
                let mut volume = 0.;
                let mut coating = 0.;
                let mut momentum = DVec3::ZERO;
                for child in &packet.children {
                    volume += child.volume;
                    coating += child.surfactant;
                    momentum += child.volume * child.velocity;
                }
                let birth = source.birth + packet.end_age;
                assert!((volume / source.volume - 1.).abs() < 1e-10);
                assert!((coating / source.surfactant - 1.).abs() < 1e-10);
                assert!((momentum / volume - source.velocity_at(birth)).length() < 1e-8);
                assert!(packet.surface(source.birth + 0.5 * packet.end_age).unwrap().volume() > 0.);
                children += packet.children.len();
                split += usize::from(packet.split_age.is_finite());
            }
            println!("natural {natural}: {split} split, {children} child components");
            assert!(split > 0);
        }
        Ok(())
    }

    #[test]
    fn thinning_threshold_selects_the_weakest_cell() {
        let bubble = Bubble::new(0, BUBBLE_RADII[0]);
        let thickness: Vec<_> = bubble.body.film().thickness().collect();
        let (index, &minimum) = thickness.iter().enumerate().min_by(|a, b| {
            a.1.total_cmp(b.1)
        }).unwrap();
        assert!(bubble.body.rupture_below(0.99 * minimum).is_none());
        let event = bubble.body.rupture_below(minimum).unwrap();
        let angle = std::f64::consts::TAU * ((index % SIZE[0]) as f64 + 0.5) / SIZE[0] as f64
            - std::f64::consts::PI;
        let z = 2. * ((index / SIZE[0]) as f64 + 0.5) / SIZE[1] as f64 - 1.;
        let axis = event.sample(0.).axis;
        assert!((axis.z - z).abs() < 1e-12);
        assert!((axis.y.atan2(axis.x) - angle).abs() < 1e-12);
    }

    #[test]
    fn mesh_has_one_outward_sheet_and_the_correct_boundary() -> Result<()> {
        let mut bubble = Bubble::new(0, BUBBLE_RADII[0]);
        let hole = bubble.body.puncture(DVec3::Y);
        let shape = bubble.body.shape();
        for fraction in [0., 0.02, 0.4, 0.8, 0.98] {
            let front = if fraction == 0. {
                None
            } else {
                Some(hole.sample(hole.duration() * fraction))
            };
            let mesh = bubble.skin.sheet(shape, 96, front)?;
            let mut edges = std::collections::BTreeMap::new();
            for triangle in mesh.vertices().chunks_exact(3) {
                let point = |i: usize| {
                    glam::Vec3::from(triangle[i].position)
                };
                let area = (point(1) - point(0)).cross(point(2) - point(0));
                assert!(area.dot(point(0)) > 0.);
                for i in 0..3 {
                    let mut edge = [triangle[i].position.map(f32::to_bits),
                        triangle[(i + 1) % 3].position.map(f32::to_bits)];
                    edge.sort();
                    *edges.entry(edge).or_insert(0) += 1;
                }
            }
            let boundary = edges.values().filter(|&&n| {
                n == 1
            }).count();
            let expected = if fraction == 0. {
                0
            } else {
                96
            };
            assert_eq!(boundary, expected);
            assert!(edges.values().all(|&n| {
                n <= 2
            }));
        }
        Ok(())
    }

    #[test]
    fn puncture_interpolates_on_subtick_shutters_and_rewinds() {
        let mut set = Bubbles {
            burst: true,
            ..Default::default()
        };
        set.seek(EVENT);
        let front = set.rupture.as_ref().unwrap();
        let duration = front.duration();
        let t = duration * 0.45;
        let state = front.sample(t);
        let volume = set.fields[0].body.film().liquid_volume();
        let emitted: f64 = state.drops.iter().map(|drop| {
            drop.volume
        }).sum();
        assert!(((state.front.film_volume + state.front.rim_volume + emitted) / volume - 1.).abs() < 1e-10);
        assert!(front.sample(t + 0.00001).front.film_volume < state.front.film_volume);
        assert!(front.sample(duration).front.film_volume < 1e-20);
        let angle = state.front.angle;
        println!("puncture duration {} ms, volume {} m^3", duration * 1000., volume);
        set.seek(EVENT - DT);
        assert!(set.rupture.is_none());
        set.seek(EVENT);
        assert_eq!(set.rupture.as_ref().unwrap().sample(t).front.angle, angle);
    }

    #[test]
    fn natural_failure_and_spray_repeat_across_seeks() -> Result<()> {
        let (tick, axis, duration) = Bubbles::failure(AIR)?;
        let mut set = Bubbles {
            burst: true,
            natural: Some((tick, axis, duration)),
            ..Default::default()
        };
        let event = set.study_time(1.45);
        set.seek(event - DT);
        assert!(set.rupture.is_none());
        set.seek(event);
        let rupture = set.rupture.as_ref().unwrap();
        assert_eq!(duration, rupture.duration());
        let last = rupture.sample(duration);
        let count = last.drops.len();
        let volume = set.fields[0].body.film().liquid_volume();
        let emitted: f64 = last.drops.iter().map(|d| {
            d.volume
        }).sum();
        assert!(count > 0 && emitted > 0.);
        assert!(((emitted + last.front.rim_volume) / volume - 1.).abs() < 1e-10);
        let first = last.drops[0];
        println!("natural tick {tick}, axis {axis:?}, duration {duration}, {count} drops, shed fraction {}", emitted / volume);
        set.seek(event - 2. * DT);
        set.seek(event);
        let replay = set.rupture.as_ref().unwrap().sample(duration);
        assert_eq!(count, replay.drops.len());
        assert_eq!(first.center, replay.drops[0].center);
        Ok(())
    }

    #[test]
    fn contact_study_has_a_finite_contact_interval() {
        let mut set = Bubbles {
            contact: true,
            ..Default::default()
        };
        let mut start = None;
        let mut end = 0;
        let mut minimum = f64::INFINITY;
        for tick in 0..96 {
            set.seek(f64::from(tick) * DT);
            let a = &set.fields[0].body;
            let b = &set.fields[1].body;
            let gap = a.state().center.distance(b.state().center);
            minimum = minimum.min(gap);
            if a.in_contact() {
                start.get_or_insert(tick);
                end = tick;
                assert!(b.in_contact());
            }
        }
        println!("contact tick {start:?} to {end}, minimum distance {minimum}");
        assert!(start.unwrap() > 0 && end < 95);
        assert!(minimum < 0.061);
    }

    #[test]
    fn network_contact_and_replay_through_merge() {
        let mut set = Bubbles {
            merge: true,
            ..Default::default()
        };
        let mut attached = false;
        let mut joined = None;
        let mut peak = 0.0_f64;
        for i in 0..96 {
            set.seek(f64::from(i) * DT);
            for bubble in &set.fields {
                for h in bubble.body.film().thickness() {
                    assert!(h > 0. && h.is_finite());
                    peak = peak.max(h * 1e9);
                }
            }
            attached |= !set.network.edges().is_empty();
            if set.fields.len() == 1 {
                joined.get_or_insert(i);
            }
        }
        println!("peak thickness {peak} nm");
        assert!(peak < 4000.);
        assert!(attached && joined.is_some());
        let last = set.fields[0].sample(0.);
        set.seek(0.);
        assert_eq!(set.fields.len(), 2);
        set.seek(95. * DT);
        assert_eq!(last, set.fields[0].sample(0.));
        let mut cluster = Bubbles {
            cluster: true,
            ..Default::default()
        };
        cluster.seek(95. * DT);
        println!("merge at {joined:?}, contact graph {:?}", cluster.network.edges());
        assert!(cluster.network.edges().len() >= 7);
        assert!(cluster.fields.iter().all(|bubble| {
            bubble.body.in_contact()
        }));
    }

    #[test]
    fn shutter_interpolates_and_rewinds() {
        let mut set = Bubbles::default();
        let t = set.seek(0.);
        let start = set.fields[0].sample(t);
        let t = set.seek(0.5 * DT);
        let mid = set.fields[0].sample(t);
        let t = set.seek(DT);
        let end = set.fields[0].sample(t);
        assert_ne!(start, end);
        for i in 0..start.len() {
            assert!((mid[i] - (start[i] + end[i]) * 0.5).abs() < 0.0001);
        }
        let t = set.seek(0.1251);
        let frame = set.fields[0].sample(t);
        set.seek(0.);
        let t = set.seek(0.1251);
        assert_eq!(frame, set.fields[0].sample(t));
    }

    #[test]
    fn intact_coating_has_a_drained_cap_and_a_lower_reservoir() {
        let mut set = Bubbles::default();
        set.seek(0.);
        for bubble in &set.fields {
            // Read the exposed shutter sample at t = 0. Shape modes
            // change the area of individual cells near the poles.
            let field = bubble.sample(0.);
            let cap = &field[field.len() - SIZE[0]..];
            let base = &field[..SIZE[0]];
            let top = cap.iter().sum::<f32>() / SIZE[0] as f32;
            let bottom = base.iter().sum::<f32>() / SIZE[0] as f32;
            println!("pole means {top} and {bottom} nm");
            assert!((35.0..60.0).contains(&top));
            assert!((550.0..720.0).contains(&bottom));
        }
    }

    #[test]
    fn complete_shot_stays_in_optical_range() {
        let mut set = Bubbles::default();
        set.seek(0.);
        let mut volumes = Vec::new();
        for bubble in &set.fields {
            volumes.push(bubble.body.film().liquid_volume());
        }
        let mut minimum = f64::INFINITY;
        let mut maximum = 0.0_f64;
        let mut drift = 0.0_f64;
        let mut gap = f64::INFINITY;
        let mut bottom = f64::INFINITY;
        let mut top = 0.0_f64;
        for frame in 0..=96 {
            set.seek(f64::from(frame) / 24.);
            for (i, bubble) in set.fields.iter().enumerate() {
                let a = bubble.body.state();
                bottom = bottom.min(a.center.z - a.axes.z);
                top = top.max(a.center.z + a.axes.z);
                for other in &set.fields[..i] {
                    let b = other.body.state();
                    let clearance = a.center.distance(b.center)
                        - a.axes.max_element() * bubble.body.shape().bound()
                        - b.axes.max_element() * other.body.shape().bound();
                    gap = gap.min(clearance);
                }
            }
            for (bubble, &volume) in set.fields.iter().zip(&volumes) {
                drift = drift.max((bubble.body.film().liquid_volume() / volume - 1.).abs());
                for h in bubble.body.film().thickness() {
                    assert!(h.is_finite() && h > 0. && h < 4e-6);
                    minimum = minimum.min(h);
                    maximum = maximum.max(h);
                }
            }
        }
        println!("film {}..{} nm, peak relative volume drift {drift:e}", minimum * 1e9, maximum * 1e9);
        println!("height {bottom}..{top} m, minimum clearance {gap} m");
        assert!(bottom > 0. && gap > 0.);
        assert!(drift < 1e-12);
    }
}
