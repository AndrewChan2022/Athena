//! A single three-dimensional specimen fractures, melts locally and refreezes.
//! Heat pulses are prescribed inputs. No bond or fragment is scripted.
mod record;
use athena_impulse::{
    DVec3,
    coupling::phase::{Material, Point, System},
    fracture::cohesive::Cohesion,
    thermal::phase::Curve,
};
use record::Trace;

const DT: f64 = 0.0001;
const STEPS: usize = 300;
const NX: usize = 12;
const SIDE: usize = 6;

fn specimen() -> (Material, Vec<Point>) {
    let material = Material {
        curve: Curve {
            melting_point: 273.15,
            solid_capacity: 2100.0,
            liquid_capacity: 4180.0,
            latent_heat: 334000.0,
        },
        cohesion: Cohesion {
            stiffness: 4000.0,
            contact_stiffness: 1000.0,
            onset: 0.008,
            failure: 0.03,
        },
        spacing: 0.025,
        density: 1000.0,
        horizon: 0.036,
        conductance: 0.5,
        fracture_heat_fraction: 0.5,
        sound_speed: 8.0,
        viscosity: 0.001,
    };
    let mut points = Vec::new();
    for z in 0..SIDE {
        for y in 0..SIDE {
            for x in 0..NX {
                let offset = DVec3::new(x as f64 - 5.5, y as f64 - 2.5, z as f64 - 2.5);
                points.push(Point {
                    position: material.spacing * offset,
                    velocity: DVec3::X * offset.x.signum() * 0.6,
                    enthalpy: -10500.0,
                });
            }
        }
    }
    (material, points)
}

fn main() -> std::io::Result<()> {
    let (m, points) = specimen();
    let mut expected = points.iter().map(|p| p.enthalpy * m.mass()).sum::<f64>();
    let mut heat = vec![0.0; points.len()];
    let mut system = System::new(m, points).unwrap();
    let mut trace = Trace::new()?;
    let mut work = 0.0;
    let mut peak_melt = 0.0_f64;
    let mut drift = 0.0_f64;
    let mut imbalance = 0.0_f64;
    let mut broken = 0;
    let mut formed = 0;
    let mut dissolved = 0;
    let mut separated = false;
    for step in 0..STEPS {
        let energy = match step {
            40..100 => 360000.0 / 60.0,
            160..240 => -360000.0 / 80.0,
            _ => 0.0,
        };
        for (i, q) in heat.iter_mut().enumerate() {
            if (4..8).contains(&(i % NX)) {
                *q = energy * m.mass();
            }
        }
        let r = system.step(DT, DVec3::ZERO, &[], &heat).unwrap();
        work += r.fracture_work;
        broken += r.broken;
        formed += r.formed;
        dissolved += r.dissolved;
        expected += r.external_heat + r.fracture_heat + r.balance.viscous_heat - r.balance.phase_work;
        imbalance = imbalance.max((expected - r.thermal_energy).abs());
        peak_melt = peak_melt.max(r.liquid_mass);
        let momentum = system.particles().iter().map(|p| p.velocity * m.mass()).sum::<DVec3>();
        drift = drift.max(momentum.length());
        let groups = system.fragments().len();
        if step < 40 && groups > 1 {
            separated = true;
        }
        if step == 39 {
            let positions: Vec<_> = system.particles().iter().map(|p| p.position).collect();
            let surface = athena_impulse::fracture::surface::Surface::reconstruct(
                [NX, SIDE, SIDE],
                m.spacing,
                &positions,
                system.bonds(),
            )
            .unwrap();
            println!(
                "crack skins: {} vertices, {} triangles",
                surface.vertices.len(),
                surface.triangles.len()
            );
            surface.write_obj(std::fs::File::create("target/phase_change/crack.obj")?)?;
        }
        trace.push(step + 1, &system, &r, groups)?;
    }
    trace.finish()?;
    let mass = m.mass() * system.particles().len() as f64;
    println!(
        "{} particles, {mass:.6} kg, {} final fragments",
        system.particles().len(),
        system.fragments().len()
    );
    println!("{broken} fractured, {dissolved} dissolved, {formed} new links, work={work:.9} J");
    println!(
        "peak melt={peak_melt:.6} kg, peak momentum drift={drift:e} kg m/s, thermal imbalance={imbalance:e} J"
    );
    assert!(separated && broken > 0 && dissolved > 0 && formed > 0);
    assert!(peak_melt > 0.3 * mass && drift < 1e-10 && imbalance < 1e-6);
    assert!(system.states().iter().all(|s| s.liquid_fraction == 0.0));
    Ok(())
}
