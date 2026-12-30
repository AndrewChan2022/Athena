mod studio;
#[cfg(feature = "rt")]
mod film_cli;
use anyhow::{Context, Result, ensure};
use athena_prism::{Renderer, Viewport, capture::Headless};
use std::path::Path;
use studio::{catalog::CATALOG, demo};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut tokens = args.iter();
    while let Some(arg) = tokens.next() {
        match arg.as_str() {
            "--list" | "--help" | "-h" | "--compare" | "--profile" | "--hidden-lines" => {}
            "--photon-radius" | "--photons" | "--caustics" | "--denoise" | "--adaptive" | "--oidn" | "--color-space" |
            "--focal-mm" | "--f-stop" | "--focus-m" | "--hdri" | "--bounces" | "--renderer" | "--rt-pass" | "--spp" | "--inspect" | "--gallery" | "--mesh" | "--scene"
            | "--time" | "--ui-capture" | "--capture" | "--lines" | "--width" | "--crease"
            | "--quality" | "--zoom" | "--aa" | "--frames" | "--size" => {
                ensure!(
                    tokens.next().is_some_and(|value| {
                        !value.starts_with("--")
                    }),
                    "missing value for {arg}"
                );
            }
            _ => anyhow::bail!("unknown option {arg}, try --help"),
        }
    }
    if args.iter().any(|a| {
        a == "--list"
    }) {
        for case in CATALOG {
            println!("{} / {}   {}   {}", case.group, case.id, case.title, case.note);
        }
        return Ok(());
    }
    let get = |name: &str| {
        args.iter()
            .position(|s| {
                s == name
            })
            .and_then(|i| {
                args.get(i + 1)
            })
            .map(String::as_str)
    };
    let id = get("--scene").unwrap_or("coupling");
    if args.iter().any(|s| {
        s == "--help" || s == "-h"
    }) {
        println!(
            "Prism   |   Athena visualization
    prism [--scene ID | --mesh PATH] [--compare] [--time FRACTION]
    Add --lines mesh|features|legacy --width PIXELS [--crease DEGREES] [--hidden-lines]
    Add --quality performance|balanced|quality|ultra or --aa off|fxaa|ssaa4|msaa4|deferred4|selective4
    Add --zoom FACTOR to magnify a scene relative to its initial camera
    Add --renderer rt --rt-pass beauty|normals|ao|shadow|reflection --spp 16 for native RT captures
    prism --renderer pathtrace --scene cornell --spp 256 --bounces 8 --capture FILE --size 640x640
    Path tracing also supports glass, laboratory, product and opaque catalog scenes. Add --hdri FILE.hdr
    Use --capture FILE.exr for layered HDR and --color-space srgb|acescg for EXR primaries
    Add --caustics off|auto|photon|focused|sppm|bdpt|combined (default off)
    Light paths support --photons N and --photon-radius WORLD_UNITS
    Add --adaptive 0.05 or --denoise none|spatial|svgf|oidn. For OIDN also pass --oidn EXECUTABLE
    Add --focal-mm 55 --f-stop 2.8 --focus-m 4.5 for a thin lens with 24 mm sensor height
    prism --list
    prism --scene ID --profile [--size 1280x900]
    prism --scene ID --inspect DIRECTORY [--size 1280x900]
    prism --gallery DIRECTORY
    prism --scene ID --capture FILE [--size 1280x900]
    prism --scene ID --capture DIRECTORY --frames N
    prism --scene ID --ui-capture FILE [--compare]
    prism --scene ID --ui-capture DIRECTORY --frames N [--compare]"
        );
        return Ok(());
    }
    ensure!(get("--mesh").is_none() || get("--scene").is_none(), "choose --mesh or --scene");
    ensure!(
        get("--frames").is_none() || get("--capture").is_some() || get("--ui-capture").is_some(),
        "--frames requires a capture destination"
    );
    let frames: usize = get("--frames").unwrap_or("1").parse()?;
    ensure!(frames > 0, "expected at least one frame");
    let compare = args.iter().any(|s| {
        s == "--compare"
    });
    ensure!(get("--quality").is_none() || get("--aa").is_none(), "choose --quality or --aa");
    let configure = |model: &mut demo::Model| -> Result<()> {
        if let Some(name) = get("--quality") {
            model.quality = name.parse()?;
        }
        if let Some(aa) = get("--aa") {
            model.quality = athena_prism::QualityPreset::Fixed(aa.parse()?);
        }
        if let Some(zoom) = get("--zoom") {
            let factor: f64 = zoom.parse()?;
            ensure!((0.01..=100.).contains(&factor), "zoom must be in 0.01..=100");
            model.view.camera.zoom *= factor;
        }
        model.view.aa = model.quality.sampling(false);
        Ok(())
    };
    let load = || -> Result<demo::Model> {
        let mut model = if let Some(file) = get("--mesh") {
            demo::load(Path::new(file), "input")?
        } else {
            demo::build(id)?
        };
        if let Some(time) = get("--time") {
            let t: f64 = time.parse()?;
            ensure!((0.0..=1.0).contains(&t), "time must be in 0..=1");
            model.seek(t);
        }
        configure(&mut model)?;
        let view = &mut model.view;
        if let Some(mode) = get("--lines") {
            view.lines.mode = mode.parse()?;
            if view.edges == 0. {
                view.edges = 0.6;
            }
        }
        if let Some(width) = get("--width") {
            view.edges = width.parse::<f32>()? * 0.5;
        }
        if let Some(angle) = get("--crease") {
            view.lines.crease_degrees = angle.parse()?;
        }
        if args.iter().any(|arg| {
            arg == "--hidden-lines"
        }) {
            view.lines.hidden = true;
        }
        Ok(model)
    };
    let id = if get("--mesh").is_some() {
        "input"
    } else {
        id
    };
    let profile = args.iter().any(|arg| {
        arg == "--profile"
    });
    let backend = get("--renderer").unwrap_or("raster");
    for option in ["--photons", "--photon-radius", "--caustics", "--denoise", "--adaptive", "--oidn", "--color-space"] {
        ensure!(backend == "pathtrace" || get(option).is_none(), "{option} requires pathtrace");
    }
    let lens_enabled = get("--focal-mm").is_some() || get("--focus-m").is_some() || get("--f-stop").is_some();
    ensure!(backend == "pathtrace" || (!lens_enabled && get("--hdri").is_none() && get("--bounces").is_none()),
        "lens, HDR and bounce controls require --renderer pathtrace");
    ensure!(!lens_enabled || get("--zoom").is_none(), "use focal length instead of zoom with a lens");
    match backend {
        "rt" | "pathtrace" => {
            #[cfg(not(feature = "rt"))]
            anyhow::bail!("rebuild Prism with --features rt for Vulkan ray queries");
            #[cfg(feature = "rt")]
            {
                ensure!(
                    !profile
                        && !compare
                        && get("--inspect").is_none()
                        && get("--gallery").is_none()
                        && get("--ui-capture").is_none()
                        && get("--aa").is_none()
                        && !args.iter().any(|arg| matches!(
                            arg.as_str(),
                            "--lines" | "--width" | "--hidden-lines" | "--crease"
                        )),
                    "RT supports headless captures without raster options"
                );
                let (model, path) = if backend == "pathtrace" {
                    use athena_prism::{raytracing::path, samples::path as studies};
                    ensure!(get("--rt-pass").is_none(), "--rt-pass requires --renderer rt");
                    let (mut model, mut lighting) = match id {
                        "cornell" => studies::cornell(),
                        "caustic" => {
                            let (model, lighting, _) = studies::caustic();
                            (model, lighting)
                        }
                        "glass" => studies::glass()?,
                        "laboratory" => studies::laboratory()?,
                        "product" => studies::product()?,
                        _ => (load()?, path::Lighting {
                            environment: studies::studio_map()?,
                            ..Default::default()
                        }),
                    };
                    if matches!(id, "caustic" | "glass" | "cornell" | "laboratory" | "product") {
                        configure(&mut model)?;
                    }
                    if let Some(file) = get("--hdri") {
                        lighting.environment = path::Environment::load_hdr(Path::new(file))?;
                    }
                    let settings = path::Settings {
                        bounces: get("--bounces").unwrap_or("6").parse()?,
                        ..Default::default()
                    };
                    let lens = if lens_enabled {
                        Some(path::Lens {
                            focal_mm: get("--focal-mm").unwrap_or("50").parse()?,
                            sensor_height_mm: 24.,
                            f_number: get("--f-stop").unwrap_or("2.8").parse()?,
                            focus_m: match get("--focus-m") {
                                Some(value) => value.parse()?,
                                None => (model.view.camera.radius * 3.6) as f32,
                            },
                        })
                    } else {
                        None
                    };
                    let delivery = film_cli::Delivery {
                        adaptive: get("--adaptive").map(str::parse).transpose()?,
                        filter: get("--denoise").unwrap_or("none").to_owned(),
                        oidn: get("--oidn").map(Into::into),
                        space: get("--color-space").map(str::to_owned),
                    };
                    let method = match get("--caustics").unwrap_or("off") {
                        "off" | "auto" => path::LightMethod::Off,
                        "photon" => path::LightMethod::Photon,
                        "focused" => path::LightMethod::Focused,
                        "sppm" => path::LightMethod::Sppm,
                        "bdpt" => path::LightMethod::Bidirectional,
                        "combined" => path::LightMethod::Combined,
                        _ => anyhow::bail!("choose --caustics off, auto, photon, focused, sppm, bdpt or combined"),
                    };
                    let automatic = get("--caustics") == Some("auto");
                    let mut light_paths = path::LightPaths {
                        method,
                        ..Default::default()
                    };
                    if let Some(count) = get("--photons") {
                        ensure!(method != path::LightMethod::Off, "--photons requires a light-path mode");
                        light_paths.paths = count.parse()?;
                    }
                    if let Some(radius) = get("--photon-radius") {
                        ensure!(
                            matches!(method, path::LightMethod::Photon | path::LightMethod::Focused | path::LightMethod::Sppm | path::LightMethod::Combined),
                            "--photon-radius requires photon, focused, sppm or combined"
                        );
                        light_paths.radius = radius.parse()?;
                    }
                    (model, Some(PathCapture {
                        automatic,
                        light_paths,
                        lighting,
                        settings,
                        lens,
                        delivery,
                    }))
                } else {
                    (load()?, None)
                };
                return capture_rt(
                    model,
                    get("--capture").context("ray rendering requires --capture")?,
                    get("--size").unwrap_or("1280x900"),
                    frames,
                    get("--rt-pass").unwrap_or("beauty"),
                    get("--spp").unwrap_or("16").parse()?,
                    path,
                );
            }
        }
        "raster" => {
            ensure!(
                get("--rt-pass").is_none() && get("--spp").is_none(),
                "use --renderer rt with --rt-pass or --spp"
            );
        }
        _ => anyhow::bail!("choose --renderer raster, rt or pathtrace"),
    }
    if get("--inspect").is_some() {
        ensure!(
            !profile && !compare && get("--frames").is_none() && get("--gallery").is_none()
                && get("--capture").is_none() && get("--ui-capture").is_none(),
            "--inspect records one viewport, use --scene or --mesh with optional --time and --size"
        );
    }
    if !profile
        && get("--inspect").is_none()
        && get("--gallery").is_none()
        && get("--capture").is_none()
        && get("--ui-capture").is_none()
    {
        return studio::ui::open(id.to_owned(), load()?, compare);
    }
    let gpu = pollster::block_on(Headless::open())?;
    if let Some(output) = get("--ui-capture") {
        return studio::snapshot::capture(&gpu, id, load()?, compare, output, frames);
    }
    println!("{} / {:?}", gpu.info.name, gpu.info.backend);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut port = Viewport::default();
    if let Some(folder) = get("--gallery") {
        std::fs::create_dir_all(folder)?;
        let mut manifest = String::from("const catalog = [\n");
        for case in CATALOG {
            if !case.available() {
                println!("Skipping {} (no local data)", case.id);
                continue;
            }
            let mut model = demo::build(case.id).with_context(|| {
                format!("building {}", case.id)
            })?;
            configure(&mut model)?;
            model.prepare_frame([800, 600], false);
            renderer.render(&model.scene, &model.view, [800, 600], &mut port)?;
            gpu.read(&port)?.save(Path::new(folder).join(format!("{}.png", case.id)))?;
            println!("{} · {} triangles", case.id, port.upload.triangles);
            manifest.push_str(&format!(
                "    [{:?}, {:?}, {:?}, {:?}, {}],\n",
                case.id, case.group, case.title, case.note, port.upload.triangles
            ));
        }
        manifest.push_str("];\n");
        std::fs::write(Path::new(folder).join("catalog.js"), manifest)?;
        return Ok(());
    }
    let mut model = load()?;
    let size =
        get("--size").unwrap_or("1280x900").split_once('x').context("size should be WIDTHxHEIGHT")?;
    let extent = [size.0.parse()?, size.1.parse()?];
    model.prepare_frame(extent, false);
    if let Some(path) = get("--inspect") {
        let title = match studio::catalog::find(id) {
            Some(entry) => entry.title,
            None => "Imported Hex8 mesh",
        };
        return studio::inspect::export(&gpu, &renderer, &model, title, extent, Path::new(path));
    }
    if profile {
        for (pass, ms) in gpu.profile(&renderer, &model.scene, &model.view, extent, &mut port)? {
            println!("{pass:26}  {ms:.4} ms");
        }
        if get("--capture").is_none() {
            return Ok(());
        }
    }

    let output = get("--capture").unwrap_or("prism.png");
    for frame in 0..frames {
        if frames > 1 && model.animated() {
            model.seek(frame as f64 / frames as f64);
            model.prepare_frame(extent, false);
        }
        renderer.render(&model.scene, &model.view, extent, &mut port)?;
        if frames == 1 {
            gpu.read(&port)?.save(output)?;
        } else {
            std::fs::create_dir_all(output)?;
            gpu.read(&port)?.save(Path::new(output).join(format!("frame-{frame:05}.png")))?;
        }
    }
    println!("{}", port.plan().unwrap().describe());
    println!("{} triangles · {:?}", port.upload.triangles, port.upload);
    Ok(())
}

#[cfg(feature = "rt")]
struct PathCapture {
    automatic: bool,
    light_paths: athena_prism::raytracing::path::LightPaths,
    delivery: film_cli::Delivery,
    lighting: athena_prism::raytracing::path::Lighting,
    settings: athena_prism::raytracing::path::Settings,
    lens: Option<athena_prism::raytracing::path::Lens>,
}

#[cfg(feature = "rt")]
fn capture_rt(
    mut model: demo::Model,
    output: &str,
    size: &str,
    frames: usize,
    pass: &str,
    samples: u32,
    path: Option<PathCapture>,
) -> Result<()> {
    use athena_prism::{capture::read_texture, raytracing};
    let pass = match pass {
        "beauty" => raytracing::Pass::Beauty,
        "normals" => raytracing::Pass::Normals,
        "ao" => raytracing::Pass::Occlusion,
        "shadow" => raytracing::Pass::Shadow,
        "reflection" => raytracing::Pass::Reflection,
        _ => anyhow::bail!("choose beauty, normals, ao, shadow or reflection"),
    };
    let (width, height) = size.split_once('x').context("size should be WIDTHxHEIGHT")?;
    let extent = [width.parse()?, height.parse()?];
    let gpu = pollster::block_on(Headless::open_rt())?;
    let settings = raytracing::Settings {
        pass,
        samples,
        ..Default::default()
    };
    if let Some(ref config) = path
        && config.delivery.enabled(output)
    {
        return film_cli::run(&gpu, model, path.expect("checked path capture"), extent, samples, frames, output);
    }
    type Capture = Box<dyn FnMut(&demo::Model) -> Result<raytracing::Output>>;
    let mut render: Capture =
        if let Some(PathCapture { lighting, settings: path_settings, lens, automatic, light_paths, .. }) = path {
            let mut tracer = raytracing::path::PathTracer::new(&gpu.device, &gpu.queue, lighting)?;
            tracer.set_automatic_caustics(automatic);
            tracer.set_light_paths(light_paths)?;
            tracer.set_lens(lens)?;
            println!("Prism path tracing on {} · {} bounces · {samples} spp",
                gpu.info.name, path_settings.bounces);
            Box::new(move |model| {
                tracer.render(&model.scene, &model.view, extent, path_settings, samples)
            })
        } else {
            let mut renderer = raytracing::Renderer::new(&gpu.device, &gpu.queue)?;
            println!("Prism RT on {} · {pass:?} · {samples} spp", gpu.info.name);
            Box::new(move |model| {
                renderer.render(&model.scene, &model.view, extent, settings)
            })
        };
    model.view.shadows = true;
    model.view.ao = true;
    if frames > 1 {
        std::fs::create_dir_all(output)?;
    }
    for frame in 0..frames {
        if frames > 1 && model.animated() {
            model.seek(frame as f64 / frames as f64);
        }
        model.prepare_frame(extent, false);
        let result = render(&model)?;
        let image = read_texture(&gpu.device, &gpu.queue, &result.image)?;
        if frames == 1 {
            image.save(output)?;
        } else {
            image.save(Path::new(output).join(format!("frame-{frame:05}.png")))?;
        }
        println!("frame {frame} · {:?}", result.stats);
    }
    Ok(())
}
