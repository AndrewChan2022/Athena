use super::record::Recording;
use glam::IVec3;
use athena_impulse::{
    coupling::heat::{Contact, exchange},
    gas::{Cell, Gas, Medium, Reaction},
    thermal::Body,
};
use std::time::Instant;

pub fn run(burner: bool) -> Recording {
    let size = IVec3::new(18, 12, 30);
    let h: f64 = 0.032;
    let dt = 0.006;
    let steps = 240;
    let medium = Medium {
        ambient: 300.0,
        thermal_diffusivity: 0.00018,
        mixing: 0.00012,
        ..Medium::default()
    };
    let mut gas = Gas::new(size, h, medium, Cell::air(medium.ambient, 0.27)).unwrap();
    let law = Reaction {
        ignition: 435.0,
        rate: 38.0,
        oxidizer_ratio: 2.0,
        smoke_yield: 0.15,
        heat_release: 5.0e6,
    };
    let mut plate = Body::new(
        950.0,
        if burner {
            4.0
        } else {
            1.5
        },
    )
    .unwrap();
    let mut contacts = Vec::new();
    for x in 7..11 {
        for y in 5..7 {
            contacts.push(Contact {
                cell: IVec3::new(x, y, 0),
                conductance: 0.85,
            });
        }
    }
    let mut recording = Recording::new(if burner {
        "Fire and smoke"
    } else {
        "Cooling plate"
    });
    recording.size = size.to_array();
    let start = Instant::now();
    let mut added = 0.0;
    let mut consumed = 0.0;
    let mut peak = 0.0_f64;
    let mut div0 = 0.0_f64;
    let mut div1 = 0.0_f64;
    let mut transferred = 0.0;
    let mut iterations = 0;
    let initial = gas.totals();
    for tick in 0..=steps {
        let time = tick as f64 * dt;
        if tick % 4 == 0 {
            recording.gas(time, &gas, plate.temperature(), consumed, transferred);
        }
        if tick == steps {
            break;
        }
        if burner && time < 0.8 {
            for contact in &contacts {
                let mut c = gas.cell(contact.cell).unwrap();
                let injection = (0.11 - c.fuel).clamp(0.0, 0.015);
                c.fuel += injection;
                added += injection * h.powi(3);
                gas.set_cell(contact.cell, c).unwrap();
            }
        }
        transferred += exchange(&mut plate, &mut gas, &contacts, dt).unwrap();
        let report = gas.step(dt, burner.then_some(law)).unwrap();
        peak = peak.max(report.peak_temperature);
        div0 = div0.max(report.projection.divergence_before);
        div1 = div1.max(report.projection.divergence_after);
        iterations += report.projection.iterations;
        consumed += report.fuel_burned;
    }
    let elapsed = start.elapsed().as_secs_f64();
    let end = gas.totals();
    let energy = consumed * law.heat_release + (950.0 - plate.temperature()) * plate.capacity();
    let mass_error =
        (initial.oxidizer + added - end.fuel - end.oxidizer - end.smoke - end.products).abs();
    let heat_error = (end.heat / energy - 1.0).abs();
    println!(
        "burner={burner} cells={} steps={steps} seconds={elapsed:.3} peak={peak:.3}K plate={:.3}K heat={transferred:.5}J fuel={added:.7}kg reacted={consumed:.7}kg soot={:.7}kg drift={mass_error:.3e}kg relative_heat_error={heat_error:.3e} max_div={div0:.3e}->{div1:.3e} pcg_steps={iterations}",
        size.element_product(),
        plate.temperature(),
        end.smoke
    );
    assert!(mass_error < 1e-10 && heat_error < 1e-9 && div1 < 1e-4);
    assert!(plate.temperature() < 950.0);
    if burner {
        assert!(consumed > 0.0 && end.smoke > 0.0);
    }
    recording
}
