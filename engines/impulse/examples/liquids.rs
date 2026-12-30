//! Headless benchmarks. Export meshes under target/liquids for inspection in any OBJ viewer.
use athena_impulse::{DVec3, GRAVITY, RigidBody, Settings, World, fluid::*};
use std::{
    fs,
    io::{self, BufWriter},
};

mod replay;
use replay::Recorder;

const SPACING: f64 = 0.05;

fn snapshot(name: &str, tick: usize, tank: Tank, markers: &[Marker]) -> io::Result<()> {
    let target = markers.len() as f64 * SPACING.powi(3);
    let mesh = Surface::reconstruct_volume(markers, tank, SPACING, 0.025, target);
    let relative_error = (mesh.volume() / target - 1.0).abs();
    println!(
        "{name} {tick} volume={} target={target} relative_error={relative_error:.6}",
        mesh.volume()
    );
    assert!(relative_error < 0.001);
    let path = format!("target/liquids/{name}-{tick:04}.obj");
    let file = fs::File::create(&path)?;
    mesh.write_obj(BufWriter::new(file))?;
    println!("{path} markers={} triangles={}", markers.len(), mesh.triangles.len());
    Ok(())
}

fn dam_break() -> io::Result<Recorder> {
    let tank = Tank::new(DVec3::ZERO, DVec3::new(1.6, 0.3, 1.0));
    let mut liquid = Sph::new(tank, SPACING, 1000.0, Pressure::default());
    liquid.particles = Tank::new(tank.min, DVec3::new(0.45, 0.3, 0.8)).block(SPACING);
    let mut max_compression = 0.0f64;
    let mut speed = 0.0f64;
    let mut replay = Recorder::default();
    replay.capture(&liquid.particles, None);
    snapshot("dam", 0, tank, &liquid.particles)?;
    for tick in 1..=320 {
        let r = liquid.step(0.002, GRAVITY);
        max_compression = max_compression.max(r.corrected_compression);
        speed = speed.max(r.max_speed);
        if tick % 10 == 0 {
            replay.capture(&liquid.particles, None);
        }
        if tick % 80 == 0 {
            snapshot("dam", tick, tank, &liquid.particles)?;
        }
    }
    let front = liquid.particles.iter().map(|p| p.position.x).fold(0.0, f64::max);
    println!(
        "dam front={front:.5} max predicted compression after correction={max_compression:.5} peak speed={speed:.4}"
    );
    assert!(front > 1.3 && speed.is_finite());
    Ok(replay)
}

fn float() -> Recorder {
    let tank = Tank::new(DVec3::ZERO, DVec3::new(0.8, 0.6, 1.0));
    let mut liquid = Sph::new(tank, SPACING, 1000.0, Pressure::default());
    liquid.particles = Tank::new(tank.min, DVec3::new(0.8, 0.6, 0.55)).block(SPACING);
    let mut world = World::new(Settings {
        dt: 0.002,
        ..Settings::default()
    });
    let sphere = world.add(RigidBody::new(DVec3::new(0.4, 0.3, 0.71), 0.13, 4.0));
    let mut low = 1.0f64;
    let mut peak_after_low = 0.0f64;
    let mut replay = Recorder::default();
    replay.capture(&liquid.particles, Some(world.bodies()[sphere].center));
    for tick in 1..=500 {
        world.step_coupled(&mut liquid, &[sphere], None, 4).unwrap();
        let body = &world.bodies()[sphere];
        if tick % 10 == 0 {
            replay.capture(&liquid.particles, Some(body.center));
        }
        if body.center.z < low {
            low = body.center.z;
            peak_after_low = low;
        }
        peak_after_low = peak_after_low.max(body.center.z);
        if tick % 100 == 0 {
            println!(
                "sphere tick={tick} center={:?} vertical speed={:.4}",
                body.center, body.velocity.z
            );
        }
    }
    println!("sphere lowest={low:.5} subsequent high={peak_after_low:.5}");
    assert!(low > 0.2 && peak_after_low > low + 0.01);
    replay
}

fn wave() -> io::Result<Recorder> {
    let tank = Tank::new(DVec3::ZERO, DVec3::new(2.0, 0.4, 1.4));
    let mut liquid = Flip::new(tank, 0.1, 1000.0, Transfer::Apic);
    liquid.particles = Tank::new(tank.min, DVec3::new(0.6, 0.4, 0.9)).block(SPACING);
    liquid.particles.extend(Tank::new(DVec3::X * 0.6, DVec3::new(2.0, 0.4, 0.2)).block(SPACING));
    for p in &mut liquid.particles {
        p.velocity.x = 2.5 * (p.position.z - 0.2).max(0.0);
    }
    let mut peak = 0.0f64;
    let mut cfl = 0.0f64;
    let mut replay = Recorder::default();
    replay.capture(&liquid.particles, None);
    snapshot("wave", 0, tank, &liquid.particles)?;
    for tick in 1..=240 {
        let r = liquid.step(1.0 / 240.0).unwrap();
        peak = peak.max(r.projection.divergence_after);
        cfl = cfl.max(r.courant);
        if tick % 5 == 0 {
            replay.capture(&liquid.particles, None);
        }
        if tick % 40 == 0 {
            snapshot("wave", tick, tank, &liquid.particles)?;
        }
    }
    println!("wave peak divergence after projection={peak:.4e} peak Courant={cfl:.5}");
    assert!(peak < 1e-4 && cfl < 1.0);
    Ok(replay)
}

fn main() -> io::Result<()> {
    fs::create_dir_all("target/liquids")?;
    replay::save(dam_break()?, wave()?, float())
}
