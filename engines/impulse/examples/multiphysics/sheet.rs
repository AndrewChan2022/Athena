#[path = "../../benchmarks/water_sheet.rs"]
mod water_sheet;
use super::record::Recording;
use athena_impulse::{DVec3, Settings, World, core::scheduler::Sheet};
use std::time::Instant;
use water_sheet::sheet;

pub fn run(refinement: usize) -> Recording {
    let mut cloth = sheet();
    let mut control = sheet();
    let (mut fluid, mut surface, step) = water_sheet::setup(refinement);
    let mut world = World::new(Settings {
        dt: step.dt,
        ..Settings::default()
    });
    world.gravity = step.gravity;
    let mut recording = Recording::new("Water on fabric");
    recording.triangles = cloth.triangles.clone();
    let mut total = DVec3::ZERO;
    let mut drift = 0.0_f64;
    let mut max_sag = 0.0_f64;
    let mut max_extra = 0.0_f64;
    let mut peak_overlap = 0.0_f64;
    let mut contact_count = 0;
    let start = Instant::now();
    for tick in 0..=360 * refinement {
        let sag = 0.48 - cloth.body.points[84].z;
        let dry = 0.48 - control.body.points[84].z;
        max_sag = max_sag.max(sag);
        max_extra = max_extra.max(sag - dry);
        if tick % (5 * refinement) == 0 {
            recording.sheet(tick as f64 * step.dt, &cloth, &fluid, [sag, dry, total.z]);
        }
        if tick == 360 * refinement {
            break;
        }
        control.body.advance(step, &[]);
        let sheet = Sheet {
            cloth: &mut cloth,
            interface: &mut surface,
            step,
            obstacles: &[],
        };
        let r = world.step_coupled(&mut fluid, &[], Some(sheet), 4).unwrap().exchange;
        total += r.fluid_impulse;
        drift = drift.max((r.fluid_impulse + r.solid_impulse + r.support_impulse).length());
        peak_overlap = peak_overlap.max(r.max_overlap);
        contact_count += r.contacts;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let below = fluid.particles.iter().filter(|p| p.position.z < 0.48 - max_sag - 0.022).count();
    println!(
        "sheet dt={} seconds={elapsed:.3} contacts={contact_count} max_sag={max_sag:.6} extra_sag={max_extra:.6} fluid_impulse={total:.5} imbalance={drift:.3e} max_overlap={peak_overlap:.6} below={below}",
        step.dt
    );
    assert!(drift < 1e-10 && total.z > 0.0 && max_extra > 0.001);
    recording
}
