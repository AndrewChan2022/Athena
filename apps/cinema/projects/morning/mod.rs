//! Separate simulation and playback so a shot can be photographed repeatedly.
mod bridge;
mod burner;
mod pool;
mod dawn;
mod delivery;
mod develop;
mod fields;
mod fracture;
mod interior;
mod kitchen;
mod closure;
mod liquid;
mod look;
mod materials;
mod morning;
mod motion;
mod reconstruct;
mod reference;
mod soap;
mod soap_surface;
mod soap_ligament;
mod spray;
mod still_life;
mod study;
mod tealight;
#[cfg(test)]
mod tests;

use crate::{
    FPS, FRAMES, NAMES,
    shots::Shot,
};
use athena::{
    cache, compositing as curve, geometry::procedural::strand, lighting::studio as lighting,
};
use anyhow::{Result, bail, ensure};
use bridge::Stage;
use glam::{DVec3, Vec3};
use athena_prism::{
    capture::Headless,
    raytracing::path::{
        Backend, Environment, Lighting, LightPaths, PathTracer, Rectangle, Resampling, ResidentSample, SampleSequence,
        SceneSample, Settings, Shutter,
    },
};
use impulse_fields::Fields;
use std::path::Path;

struct Capture<'a> {
    fps: u32,
    frames: std::ops::Range<u32>,
    width: u32,
    samples: u32,
    folder: &'a Path,
}

fn capture<'a>(args: &'a [String], default_folder: &'a str) -> Result<Capture<'a>> {
    let fps = if let Some(rate) = args.get(11) {
        ensure!(
            args[0] == "study" && args[1] == "splash" && matches!(args[10].as_str(), "flip" | "apic"),
            "custom frame rate requires a FLIP or APIC study"
        );
        let fps = rate.parse::<u32>()?;
        ensure!(matches!(fps, 24 | 48 | 60), "expected 24, 48 or 60 fps");
        fps
    } else {
        FPS
    };
    let count = FRAMES * fps / FPS;
    // A still at the closing boundary lets us compare the plume to the
    // four-second camera exposure. Keep the movie range half-open.
    let frames = if args[0] == "study" && args[1] == "tealight" && args[2] == "end" {
        count..count + 1
    } else {
        athena::pipeline::frame_range(&args[2], count)?
    };
    let fine = fine_splash(args);
    let default_width = if fine {
        "1920"
    } else {
        "960"
    };
    let default_samples = if fine {
        "512"
    } else {
        "256"
    };
    let width = args.get(3).map(String::as_str).unwrap_or(default_width).parse::<u32>()?;
    let samples = args.get(4).map(String::as_str).unwrap_or(default_samples).parse::<u32>()?;
    let folder = Path::new(args.get(5).map(String::as_str).unwrap_or(default_folder));
    ensure!((160..=7680).contains(&width) && width.is_multiple_of(16), "invalid film width");
    ensure!((1..=1 << 24).contains(&samples), "invalid sample count");
    Ok(Capture {
        fps,
        frames,
        width,
        samples,
        folder,
    })
}

fn fine_splash(args: &[String]) -> bool {
    args[0] == "study" && args[1] == "splash" && args.get(10).is_none_or(|mode| mode == "fine")
}

pub fn run(args: &[String]) -> Result<()> {
    if args[0] == "develop" {
        return develop::run(args);
    }
    if args[0] == "bake" {
        ensure!(args.len() == 3, "cinema bake <hammer|pencils> <file>");
        let id = match args[1].as_str() {
            "hammer" => 2,
            "pencils" => 3,
            _ => bail!("expected hammer or pencils"),
        };
        let file = Path::new(&args[2]);
        if let Some(parent) = file.parent() {
            std::fs::create_dir_all(parent)?;
        }
        return motion::bake(id, file);
    }
    let cached = args[0] == "path";
    ensure!(
        (3..=10).contains(&args.len()) || (!cached && (11..=12).contains(&args.len())),
        "cinema path <file> <frame|first..last|all> [width] [spp] [directory] [angle] [f-stop] [focus_m|auto] [mode]\ncinema study <name|tealight> <frame|first..last|all|end (tealight only)> [width] [spp] [directory] [mode] [angle] [f-stop] [focus_m|auto] [cpu|surface|gpu|fine|flip|apic|soap|soap-burst|soap-natural|soap-contact|soap-macro|soap-merge|soap-foam|soap-ligament|combustion|coupled|coupled-pool|coupled-runoff|coupled-flame] [fps]"
    );
    let default_folder = if cached {
        "target/path-film"
    } else {
        "target/studies"
    };
    let Capture {
        fps,
        frames,
        width,
        samples,
        folder,
    } = capture(args, default_folder)?;
    let mode = args
        .get(if cached {
            9
        } else {
            6
        })
        .map(String::as_str)
        .unwrap_or("raw");
    let offset = if cached {
        6
    } else {
        7
    };
    let fine = fine_splash(args);
    let default_angle = if fine {
        "120"
    } else if cached {
        "180"
    } else {
        "0"
    };
    let default_stop = if fine {
        "1.0"
    } else if cached {
        "1.4"
    } else {
        "2"
    };
    let angle = args.get(offset).map(String::as_str).unwrap_or(default_angle).parse::<f64>()?;
    let f_number = args.get(offset + 1).map(String::as_str).unwrap_or(default_stop).parse::<f32>()?;
    let focus = match args.get(offset + 2).map(String::as_str) {
        None | Some("auto") => None,
        Some(value) => Some(value.parse::<f32>()?),
    };
    let filtered_liquid = !cached
        && mode == "spatial"
        && matches!(args.get(10).map(String::as_str), Some("flip" | "apic"));
    let mut strata = 1;
    if angle > 0. {
        let limit = if filtered_liquid {
            32
        } else {
            16
        };
        for n in (2..=limit).rev() {
            if samples.is_multiple_of(n) {
                strata = n;
                break;
            }
        }
    }
    ensure!(
        angle == 0. || samples == 1 || strata > 1,
        "motion blur requires a sample count divisible by an integer from 2 to 16 (up to 32 for spatial FLIP/APIC)"
    );
    if let Some(value) = std::env::var_os("PRISM_SHUTTER_TIMES") {
        strata = value.to_string_lossy().parse()?;
        ensure!(
            (1..=32).contains(&strata) && samples.is_multiple_of(strata) && (angle > 0. || strata == 1),
            "invalid shutter time count"
        );
    }
    let mut output = delivery::Output::from_environment(mode)?;
    let studio = look::Studio::load()?;
    let gpu = pollster::block_on(Headless::open_rt())?;
    let board = !cached && args[1] == "materials";
    let tea = !cached && args[1] == "tealight";
    output.macro_lens = tea;
    let root = if tea {
        None
    } else {
        materials::directory(board)
    };
    let (mut production, id, mode_name) = if tea {
        ensure!(args.len() <= 10, "tealight uses the coupled wax and gas solver");
        (Production::TeaLight(Box::new(tealight::Study::new(&gpu)?)), 6, "tealight")
    } else if board {
        ensure!(args.len() <= 10, "materials is a static study with no solver argument");
        let path = root.clone().unwrap_or_else(materials::bundled);
        (Production::Materials(Box::new(materials::Board::new(&path)?)), 8, "studio")
    } else {
        Production::new(&gpu, args, fine)?
    };
    let morning = match std::env::var("PRISM_SET").as_deref() {
        Ok("morning") => true,
        Err(std::env::VarError::NotPresent) => false,
        _ => bail!("expected PRISM_SET=morning"),
    };
    if studio.is_tabletop() {
        ensure!(
            (cached && matches!(id, 2 | 3)) || (morning && id == 1),
            "tabletop requires cached hammer or pencils, or Morning impact"
        );
    }
    if morning {
        ensure!(matches!(id, 1..=3) && studio.is_tabletop() || id == 7 && studio.is_dawn(),
                "Morning requires tabletop impact, hammer, pencils or twilight Dawn");
        if let Production::Standard { stage, .. } = &mut production {
            stage.install_morning();
        }
    }
    if let Some(mode) = std::env::var_os("PRISM_FRACTURE") {
        if mode == "advanced" {
            ensure!(matches!(id, 2 | 7), "advanced fracture requires hammer or dawn");
            if let Production::Standard { stage, .. } = &mut production {
                stage.install_fracture();
            }
        } else {
            ensure!(mode == "original", "PRISM_FRACTURE must be original or advanced");
        }
    }
    if studio.is_dawn() {
        ensure!(id == 7, "twilight requires Dawn");
        if let Production::Standard { stage, .. } = &mut production {
            stage.install_dawn()?;
        }
    }
    if root.is_some()
        && id == 6
        && !matches!(mode_name, "coupled" | "coupled-pool" | "coupled-runoff" | "coupled-flame")
        && let Production::Standard { stage, .. } = &mut production
    {
        stage.install_candle();
    }
    let mut library = None;
    let mut tracer = PathTracer::new(&gpu.device, &gpu.queue, Lighting::default())?;
    if matches!(mode_name, "tealight" | "combustion" | "coupled" | "coupled-pool" | "coupled-runoff" | "coupled-flame") {
        tracer.set_volume_anisotropy(0.38)?;
    }
    let liquid = matches!(production, Production::Liquid(_));
    let mut delivery = delivery::Delivery::new(mode, liquid, strata)?;
    let halton = delivery.uses_halton();
    if halton {
        tracer.set_sequence(SampleSequence::Halton)?;
    } else {
        tracer.set_filtered_camera(filtered_liquid);
    }
    if let Some(name) = std::env::var_os("PRISM_RT_BACKEND") {
        let backend = match name.to_str() {
            Some("megakernel") => Backend::Megakernel,
            Some("wavefront") => Backend::Wavefront,
            Some("specialized") => Backend::Specialized,
            _ => bail!("PRISM_RT_BACKEND must be megakernel, wavefront or specialized"),
        };
        ensure!(
            backend == Backend::Megakernel || matches!(delivery, delivery::Delivery::Raw),
            "wavefront modes require raw beauty output"
        );
        tracer.set_backend(backend)?;
    }
    tracer.set_sampling(delivery.sampling(strata))?;
    if delivery.uses_direct_reuse() {
        tracer.set_resampling(Resampling::Direct)?;
    }
    if let delivery::Delivery::Light(method) = &delivery {
        tracer.set_light_paths(LightPaths {
            method: *method,
            ..Default::default()
        })?;
    }
    std::fs::create_dir_all(folder)?;
    let profile = std::env::var_os("PRISM_PROFILE").is_some();
    let timestamps = profile && gpu.device.features().contains(wgpu::Features::TIMESTAMP_QUERY);
    let mut reference = reference::Reference::open(folder.as_ref(), liquid, mode, samples, strata)?;
    for i in frames {
        if timestamps {
            tracer.begin_profile()?;
        }
        let start = std::time::Instant::now();
        let mut prepare = 0.;
        let fps = f64::from(fps);
        let shutter = Shutter::from_angle(f64::from(i) / fps, fps, angle, strata)?;
        // Only non-luminous exposures can reconstruct the scattering pass
        // independently of the emitting flame.
        output.mist_only = tea && shutter.open_s >= 2.81;
        if let Production::Liquid(study) = &production {
            let t = liquid::shot_time(i as f32 / fps as f32);
            let guide = if t <= 0.05 {
                // Broaden after first contact to cover the pressure-coupled
                // sphere during this shutter without advancing the solver.
                let radius = liquid::RADIUS * 1.08 + t.clamp(0., 0.05) * 2.;
                Some((study.solver.approach(t.min(0.041)).as_dvec3(), radius))
            } else {
                None
            };
            tracer.set_caustic_guide(guide)?;
            if !matches!(delivery, delivery::Delivery::Light(_))
                && (matches!(mode, "spatial" | "svgf" | "exr") || (halton && mode != "halton-raw"))
            {
                tracer.set_caustic_limit(3.)?;
            }
        }
        let settings = Settings {
            // Common random numbers stabilize static props. Temporal
            // accumulation still receives independent samples each frame.
            seed: if (matches!(production, Production::Liquid(_))
                || tea
                || mode_name == "coupled-flame"
                || studio.is_dawn()
                || studio.kitchen.is_some())
                && (halton || mode == "spatial")
                && mode != "halton-temporal"
            {
                delivery.seed(0)
            } else {
                delivery.seed(i)
            },
            bounces: if board || (root.is_some() && id == 6) {
                24
            } else if cached {
                6
            } else {
                10
            },
            ..Default::default()
        };
        let mut exposure = 1.;
        let mut readback = 0u64;
        // Upload fixed topology UVs once. Consume that first shutter sample
        // in the exposure so a stateful solver never evaluates it twice.
        let mut prepared = None;
        if let Some(root) = &root {
            if library.is_none() {
                let first_time = shutter.open_s + shutter.duration_s * (0.5 / f64::from(shutter.strata));
                let sample = production.sample(&gpu, first_time, f_number, focus, &mut readback)?;
                library = Some(materials::Library::upload(root, &production, &sample, &mut tracer)?);
                prepared = Some((first_time, sample));
            }
        }
        let frame = tracer.render_resident_exposure(
            [width, width * 9 / 16],
            settings,
            samples,
            shutter,
            |seconds| {
                if profile {
                    gpu.device.poll(wgpu::Maintain::Wait);
                }
                let evaluation = std::time::Instant::now();
                let mut sample = match prepared.take() {
                    Some((time, sample)) => {
                        ensure!(time == seconds, "initial material sample differs from shutter time");
                        sample
                    }
                    None => production.sample(&gpu, seconds, f_number, focus, &mut readback)?,
                };
                if let Some(library) = &library {
                    library.apply(&production, &mut sample);
                }
                let anchor = match id {
                    4 => DVec3::ZERO,
                    5 | 6 => DVec3::Z * 1.5,
                    _ => DVec3::Z * 0.8,
                };
                if studio.replaces_backdrop() {
                    let Production::Standard { stage, soap, .. } = &production else {
                        anyhow::bail!("incompatible production for the selected studio rig");
                    };
                    sample.sample.scene.node_mut(stage.backdrop).visible = false;
                    if let Some(soap) = soap {
                        if let Some(room) = &studio.kitchen {
                            let detail = soap.close_up || soap.ligament.is_some();
                            room.stage(&mut sample.sample, studio.gain, studio.fill, detail);
                        }
                    } else if let Some(room) = &studio.kitchen
                        && studio.is_tabletop()
                    {
                        room.tabletop(&mut sample.sample, studio.gain, studio.fill, studio.softness);
                    } else {
                        anyhow::bail!("studio rig requires study bubbles with the soap solver");
                    }
                }
                if studio.kitchen.is_none() {
                    studio.illuminate(&mut sample.sample.lighting, anchor)?;
                }
                exposure = sample.sample.view.exposure;
                if let Some(study) = &mut reference {
                    study.record(seconds, &sample)?;
                }
                if profile {
                    gpu.device.poll(wgpu::Maintain::Wait);
                    prepare += evaluation.elapsed().as_secs_f64() * 1000.;
                }
                Ok(sample)
            },
        )?;
        let name = if tea {
            "tealight"
        } else if board {
            "materials"
        } else {
            NAMES[id as usize - 1]
        };
        let file = folder.join(format!("{name}-{i:03}.png"));
        if profile {
            gpu.device.poll(wgpu::Maintain::Wait);
        }
        let [read, filter, io] =
            delivery.write(&gpu, &tracer, &frame.image, &file, exposure, &mut output)?;
        if profile {
            let wall = start.elapsed().as_secs_f64() * 1000.;
            let [accel, transport] = if timestamps {
                tracer.finish_profile()?
            } else {
                [-1., -1.]
            };
            let (allocated, reserved) = match gpu.device.generate_allocator_report() {
                Some(report) => {
                    (report.total_allocated_bytes as i64, report.total_reserved_bytes as i64)
                }
                None => (-1, -1),
            };
            if mode == "raw" {
                println!(
                    "profile scheduler frame={i} backend={:?} queue_bytes={}",
                    tracer.active_backend(),
                    tracer.queue_bytes()
                );
            }
            let triangles = frame.stats.triangles;
            println!(
                "profile frame={i} prepare_ms={prepare:.3} accel_ms={accel:.3} transport_ms={transport:.3} film_ms={:.3} filter_ms={:.3} io_ms={:.3} wall_ms={wall:.3} allocated_bytes={allocated} reserved_bytes={reserved} readback_bytes={readback} triangles={triangles} exposure={exposure} shutter_times={strata}",
                read * 1000.,
                filter * 1000.,
                io * 1000.
            );
        }
        if profile && matches!(delivery, delivery::Delivery::Light(_)) {
            let stats = tracer.read_light_stats()?;
            println!("profile light frame={i} {stats:?}");
        }
        if profile && delivery.uses_direct_reuse() {
            let stats = tracer.read_direct_reuse()?;
            println!("profile direct frame={i} {stats:?}");
        }
        let budget = if mode == "halton-adaptive" {
            "spp cap"
        } else {
            "spp"
        };
        println!(
            "{} · {samples} {budget} · {strata} times · {mode_name} field readback {readback} B · {:?}",
            file.display(),
            frame.stats
        );
        if let Some(study) = &mut reference {
            study.replay(&gpu, &mut tracer, &mut delivery, i, width, settings, shutter, exposure)?;
        }
    }
    Ok(())
}

enum Production {
    TeaLight(Box<tealight::Study>),
    Materials(Box<materials::Board>),
    Liquid(Box<still_life::LiquidStudy>),
    Standard {
        source: Source,
        stage: Box<Stage>,
        exchange: Box<fields::Exchange>,
        soap: Option<soap::Bubbles>,
    },
}

impl Production {
    fn new<'a>(gpu: &Headless, args: &'a [String], fine: bool) -> Result<(Self, u32, &'a str)> {
        if let Some(mode @ ("flip" | "apic")) = args.get(10).map(String::as_str) {
            ensure!(args[1] == "splash", "flip and apic require study splash");
            let capillary = match std::env::var("PRISM_CAPILLARY").as_deref() {
                Ok("satellites") => liquid::Capillary::Satellites,
                Ok("calibrated") => liquid::Capillary::Calibrated,
                Ok("continuous") => liquid::Capillary::Continuous,
                Ok("rim") => liquid::Capillary::Rim,
                Ok("closure") => liquid::Capillary::Closure,
                Ok("sheet") => liquid::Capillary::Sheet,
                Ok("swept") => liquid::Capillary::Swept,
                Ok("adaptive") => liquid::Capillary::Adaptive,
                Ok("markers") => liquid::Capillary::Markers,
                Ok("cells") | Err(std::env::VarError::NotPresent) => liquid::Capillary::Cells,
                _ => {
                    anyhow::bail!("PRISM_CAPILLARY must be cells, markers, adaptive, satellites, swept, sheet, closure, rim, continuous or calibrated")
                }
            };
            let set = still_life::LiquidStudy::new(gpu, mode, capillary);
            return Ok((Self::Liquid(Box::new(set)), 4, mode));
        }
        let source = if args[0] == "study" {
            let id = study::shot_id(&args[1])?;
            Source::Live(id, Box::new(Live::new(id, gpu, fine)))
        } else {
            Source::Cached(motion::load(Path::new(&args[1]))?)
        };
        let id = source.id();
        let mut stage = Box::new(Stage::studio(id, fine));
        let default_mode = match id {
            4 => "fine",
            6 => "gpu",
            _ => "cpu",
        };
        let mode = args.get(10).map(String::as_str).unwrap_or(default_mode);
        let mut soap = None;
        let exchange_mode = if matches!(mode, "soap" | "soap-burst" | "soap-natural" | "soap-contact" | "soap-macro" | "soap-merge" | "soap-foam" | "soap-ligament") {
            ensure!(id == 5 && args[0] == "study", "soap requires study bubbles");
            soap = Some(soap::Bubbles::from_environment(mode)?);
            "cpu"
        } else {
            mode
        };
        let exchange = Box::new(fields::Exchange::new(gpu, &mut stage, id, exchange_mode)?);
        Ok((
            Self::Standard {
                source,
                stage,
                exchange,
                soap,
            },
            id,
            mode,
        ))
    }

    fn sample(
        &mut self,
        gpu: &Headless,
        seconds: f64,
        f_number: f32,
        focus: Option<f32>,
        readback: &mut u64,
    ) -> Result<ResidentSample> {
        match self {
            Self::TeaLight(set) => {
                let result = set.sample(gpu, seconds, f_number, focus)?;
                *readback += set.take_diagnostic_bytes();
                Ok(result)
            }
            Self::Materials(board) => board.sample(f_number, focus),
            Self::Liquid(study) => study.sample(gpu, seconds, f_number, focus, readback),
            Self::Standard {
                source,
                stage,
                exchange,
                soap,
            } => {
                let id = source.id();
                let burst = soap.as_ref().is_some_and(|set| {
                    set.burst
                });
                let time = match &soap {
                    Some(set) => set.study_time(seconds),
                    None => seconds,
                };
                let (mut sample, state) = source.evaluate(gpu, time, exchange)?;
                if stage.morning {
                    morning::compose(id, &mut sample.camera);
                }
                if stage.twilight {
                    sample.camera.target[2] -= 0.13;
                    sample.camera.height *= 1.12;
                }
                if let fields::Exchange::Burner { view, .. } = exchange.as_ref() {
                    match view {
                        fields::CandleView::Studio => {}
                        fields::CandleView::Pool => {
                            sample.camera.target = [0., 0., 1.39];
                            sample.camera.eye = [0.65, -1.45, 3.46];
                            sample.camera.height = 0.89;
                        }
                        fields::CandleView::Flame => {
                            sample.camera.target = [0., 0., 1.73];
                            sample.camera.eye = [0.48, -3.2, 2.16];
                            sample.camera.height = 1.12;
                        }
                        fields::CandleView::Runoff => {
                            sample.camera.target = [0.08, -0.39, 1.12];
                            sample.camera.eye = [0.99, -2.4, 1.49];
                            sample.camera.height = 0.72;
                        }
                    }
                }
                if soap.as_ref().is_some_and(|set| {
                    set.ligament.is_some()
                }) {
                    sample.camera.target = [0., 0., 1.25];
                    sample.camera.eye = [0., -6., 1.65];
                    sample.camera.height = 1.95;
                } else if soap.as_ref().is_some_and(|set| {
                    set.cluster
                }) {
                    sample.camera.target = [0., 0., 1.24];
                    sample.camera.eye = [0., -5., 1.36];
                    sample.camera.height = 2.7;
                } else if soap.as_ref().is_some_and(|set| {
                    set.close_up
                }) {
                    sample.camera.target = [-0.82, 0.40, 0.78];
                    sample.camera.eye = [-0.82, -5., 0.78];
                    sample.camera.height = 0.54;
                } else if burst {
                    sample.camera.target = [-0.36, 0.1, 1.20];
                    sample.camera.height = 1.84;
                    sample.camera.eye[0] -= 0.055 * seconds as f32;
                } else if soap.as_ref().is_some_and(|set| {
                    set.contact || set.merge
                }) {
                    sample.camera.target = [-0.06, 0., 1.25];
                    sample.camera.eye = [-0.12, -5., 1.25];
                    sample.camera.height = 2.16;
                }
                *readback += state.readback;
                let (mut scene, view) = stage.publish_surface(&sample, state.water)?;
                for stream in &state.meshes {
                    scene.node_mut(stream.node).visible = true;
                }
                let environment = soap.as_ref().and_then(soap::Bubbles::environment);
                let (mut lighting, volume) = study::studio(id, &scene, stage, state.plume, environment, time)?;
                if matches!(exchange.as_ref(), fields::Exchange::Burner { view: fields::CandleView::Flame, .. }) {
                    // A subdued fill keeps the rim legible after the gust.
                    for light in &mut lighting.lights {
                        light.radiance *= 0.14;
                    }
                    // A narrow off-axis strip backlights scattering smoke.
                    lighting.lights.push(Rectangle {
                        center: DVec3::new(1.92, 2.45, 2.24),
                        u: Vec3::X * 0.64,
                        v: Vec3::Z * 1.65,
                        radiance: Vec3::new(12., 15., 20.),
                    });
                    lighting.environment = Environment::new(
                        [1, 1],
                        vec![[0.004, 0.006, 0.014]],
                    )?;
                }
                if let Some(set) = soap {
                    set.update(time, stage, &mut scene, &mut lighting)?;
                }
                let distance = (view.camera.radius * 3.6) as f32;
                let scale = match id {
                    2 | 3 => 1.,
                    4 if stage.fine => 1.43,
                    4 => 0.94,
                    5 => 1.1,
                    7 => 1.05,
                    _ => 0.91,
                };
                Ok(ResidentSample {
                    volume: state.medium,
                    meshes: state.meshes,
                    sample: SceneSample {
                        scene,
                        view,
                        lighting,
                        volume,
                        lens: Some(crate::camera::framed_lens(
                            distance,
                            sample.camera.height,
                            scale,
                            f_number,
                            focus,
                        )),
                    },
                })
            }
        }
    }
}

struct Live {
    shot: Shot,
    fields: Fields,
    time: f64,
    fine: bool,
}

impl Live {
    fn new(id: u32, gpu: &Headless, fine: bool) -> Self {
        Self {
            shot: if fine {
                Shot::fine_splash()
            } else {
                Shot::new(id)
            },
            fine,
            fields: if fine {
                Fields::fine_splash(&gpu.device)
            } else {
                Fields::new(&gpu.device)
            },
            time: 0.,
        }
    }
}

enum Source {
    Cached(cache::Clip),
    Live(u32, Box<Live>),
}

impl Source {
    fn id(&self) -> u32 {
        match self {
            Self::Cached(clip) => clip.shot,
            Self::Live(id, _) => *id,
        }
    }

    fn evaluate(
        &mut self,
        gpu: &Headless,
        time: f64,
        exchange: &mut fields::Exchange,
    ) -> Result<(cache::Sample, fields::State)> {
        match self {
            Self::Cached(clip) => Ok((clip.sample(time)?, fields::State::default())),
            Self::Live(id, live) => {
                if time < live.time {
                    **live = Live::new(*id, gpu, live.fine);
                }
                live.time = time;
                let state = exchange.advance(gpu, &mut live.fields, *id, time as f32)?;
                let mut sample = cache::Sample::capture(&mut live.shot, time as f32, &state.drops)?;
                if matches!(exchange, fields::Exchange::Burner { .. }) {
                    sample.camera.target[2] = 1.76 + 0.12 * (time as f32 - 1.6).clamp(0., 2.);
                    sample.camera.height = 2.5;
                } else if *id == 6 {
                    sample.camera.target[2] = 1.38;
                }
                Ok((sample, state))
            }
        }
    }
}

#[test]
fn tealight_closing_still_is_separate_from_movie() -> Result<()> {
    let mut args = ["study", "tealight", "end"].map(String::from);
    assert_eq!(capture(&args, "")?.frames, 96..97);
    args[2] = "all".into();
    assert_eq!(capture(&args, "")?.frames, 0..96);
    args[2] = "end".into();
    args[1] = "splash".into();
    assert!(capture(&args, "").is_err());
    Ok(())
}

#[test]
fn studio_capture_preserves_the_four_second_duration() -> Result<()> {
    let mut args: Vec<String> = "study splash all 1920 201 film spatial 180 1.25 auto flip"
        .split_whitespace()
        .map(String::from)
        .collect();
    assert_eq!(capture(&args, "")?.frames, 0..96);
    for rate in [24, 48, 60] {
        args.push(rate.to_string());
        args[2] = "all".into();
        assert_eq!(capture(&args, "")?.frames, 0..4 * rate);
        args[2] = (4 * rate).to_string();
        assert!(capture(&args, "").is_err());
        args.pop();
    }
    args[2] = "all".into();
    args.push("0".into());
    assert!(capture(&args, "").is_err());
    Ok(())
}
