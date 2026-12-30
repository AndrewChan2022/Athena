//! Native sampling experiment. The view changes but geometry and shading settings stay fixed.
use anyhow::Result;
use glam::{DMat4, DVec3};
use athena_prism::{
    AntiAliasing, Camera, Renderer, Viewport, capture::Headless,
    samples::{catalog, demo},
};
use std::{fs, fmt::Write};

fn scene(id: &str) -> Result<demo::Model> {
    if let Some(suffix) = id.strip_prefix("assembly") {
        let copies = if suffix.is_empty() {
            64
        } else {
            suffix.parse::<usize>()?
        };
        let mut model = demo::build("coupling")?;
        let parts = model.scene.draws();
        // Couplings share their original meshes and overlap in screen space.
        for i in 1..copies {
            let offset = DVec3::new((i % 4) as f64, ((i / 4) % 4) as f64, (i / 16) as f64);
            let placement = DMat4::from_translation(offset * DVec3::new(3.2, 3.2, 2.0));
            for draw in &parts {
                model.scene.add(
                    "Copy", Some(draw.mesh), None, placement * draw.transform, draw.material,
                );
            }
        }
        model.view.camera = Camera::fit(model.scene.bounds());
        return Ok(model);
    }
    demo::build(id)
}

fn measure(
    gpu: &Headless,
    renderer: &Renderer,
    id: &str,
    size: [u32; 2],
    views: usize,
    moving: bool,
    table: &mut String,
) -> Result<()> {
    let model = scene(id)?;
    let camera = model.view.camera;
    let mut view = model.view;
    let mut ports: Vec<_> = (0..views).map(|_| {
        Viewport::default()
    }).collect();
    let methods: &[&str] = if id.starts_with("assembly") && id != "assembly" {
        &["msaa4", "selective4"]
    } else {
        &["fxaa", "ssaa4", "msaa4", "deferred4", "selective4"]
    };
    for &aa in methods {
        view.aa = aa.parse::<AntiAliasing>()?;
        let mut times = Vec::new();
        let mut pass_sums = Vec::new();
        for frame in 0..26 {
            let mut elapsed = 0.;
            for (lane, port) in ports.iter_mut().enumerate() {
                view.camera = camera;
                view.camera.azimuth += lane as f64 * 0.55;
                if moving {
                    view.camera.azimuth += (frame as f64 - 13.) * 0.015;
                }
                let rows = gpu.profile(renderer, &model.scene, &view, size, port)?;
                if frame >= 5 {
                    if pass_sums.is_empty() {
                        pass_sums = rows.clone();
                        for (_, time) in &mut pass_sums {
                            *time = 0.;
                        }
                    }
                    for ((_, acc), (_, ms)) in pass_sums.iter_mut().zip(rows) {
                        *acc += ms;
                        elapsed += ms;
                    }
                }
            }
            if frame >= 5 {
                times.push(elapsed);
            }
        }
        times.sort_by(f64::total_cmp);
        let bytes: u64 = ports.iter().flat_map(|port| {
            port.plan().unwrap().slots.iter()
        }).map(|slot| {
            slot.bytes()
        }).sum();
        let mut detail = String::new();
        for (key, total) in pass_sums {
            write!(detail, "{key} {:.4} / ", total / times.len() as f64)?;
        }
        let triangles = ports[0].upload.triangles;
        let mib = bytes as f64 / 1048576.;
        writeln!(table, "{id},{triangles},{}x{},{views},{moving},{aa},{:.4},{:.4},{mib:.2},{}",
            size[0], size[1], times[10], times[18], detail.trim_end_matches(" / "))?;
        println!("{id} {aa} {views}x {size:?} motion={moving} {:.3}ms {mib:.1}MiB", times[10]);
    }
    Ok(())
}

fn main() -> Result<()> {
    let gpu = pollster::block_on(Headless::open())?;
    println!("{} {:?}", gpu.info.name, gpu.info.backend);
    let renderer = Renderer::new(&gpu.device, &gpu.queue);
    let mut table = String::from("scene,triangles_per_view,size,views,orbit,aa,median_ms,p90_ms,slots_MiB,mean_pass_sums_ms\n");
    for id in ["coupling", "contours", "ghost", "beam", "assembly"] {
        if catalog::find(id).is_some_and(|entry| {
            !entry.available()
        }) {
            println!("Skipping unavailable {id}");
            continue;
        }
        measure(&gpu, &renderer, id, [960, 720], 1, false, &mut table)?;
    }
    for id in ["coupling", "assembly"] {
        measure(&gpu, &renderer, id, [960, 720], 1, true, &mut table)?;
    }
    measure(&gpu, &renderer, "coupling", [1920, 1080], 1, false, &mut table)?;
    measure(&gpu, &renderer, "coupling", [960, 540], 4, false, &mut table)?;
    for count in [4, 8, 12, 16, 24, 32, 48, 64] {
        for size in [[960, 720], [1920, 1080]] {
            measure(&gpu, &renderer, &format!("assembly{count}"), size, 1, false, &mut table)?;
        }
    }
    fs::write("target/bench-msaa.csv", table)?;
    Ok(())
}
