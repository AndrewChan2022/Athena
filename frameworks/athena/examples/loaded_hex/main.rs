//! Loaded Hex8 example. Provide mesh, meters per unit, E in Pa, Poisson ratio and total force in N.
mod load;
mod output;
mod render;
use anyhow::{Context, Result, anyhow, ensure};
use glam::DVec3;
use athena_impulse::fem::{Elastic, Newton};
use load::Case;
use std::time::Instant;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("mesh path required")?;
    let scale = args.next().context("meters per unit required")?.parse()?;
    let young = args.next().context("Young modulus in Pa required")?.parse()?;
    let poisson = args.next().context("Poisson ratio required")?.parse()?;
    let force = args.next().context("compression in N required")?.parse()?;
    let case = Case::read(
        &path,
        scale,
        Elastic {
            young,
            poisson,
            density: 1000.0,
        },
        force,
    )?;
    let n = case.model.nodes().len();
    println!(
        "nodes={n} cells={} supports={} faces={} loaded={} area={} m^2 groups={:?}",
        case.model.cells().len(),
        case.fixed.len() / 3,
        case.faces,
        case.loads.iter().filter(|v| v.z < 0.0).count(),
        case.area,
        case.groups
    );
    let start = Instant::now();
    let result = case
        .model
        .solve_nonlinear(&case.loads, &case.fixed, &vec![DVec3::ZERO; n], Newton::default())
        .map_err(|e| anyhow!("Newton failed {e:?}"))?;
    println!(
        "time={:?} residuals={:?} inner={:?} cuts={} energy={} Jmin={}",
        start.elapsed(),
        result.residuals,
        result.linear_iterations,
        result.backtracks,
        result.state.energy,
        result.state.min_j
    );
    let mut balance = DVec3::ZERO;
    let mut moment = DVec3::ZERO;
    let mut peak = 0.0_f64;
    for i in 0..n {
        let f = case.loads[i] + result.reactions[i];
        let position = case.model.nodes()[i] + result.displacement[i];
        balance += f;
        moment += (position - case.model.nodes()[0]).cross(f);
        peak = peak.max(result.displacement[i].length());
    }
    let stresses = result.state.von_mises();
    let max_stress = stresses.iter().copied().fold(0.0, f64::max);
    println!(
        "reaction={} N imbalance={balance:?} N moment={moment:?} Nm displacement={peak} m max_stress={max_stress} Pa",
        result.reactions.iter().sum::<DVec3>()
    );
    ensure!(
        balance.length() < force * 1e-5
            && moment.length()
                < force
                    * case
                        .volume
                        .points
                        .iter()
                        .map(|p| p.distance(case.volume.points[0]))
                        .fold(0.0, f64::max)
                    * 1e-5,
        "force or moment imbalance"
    );
    output::save(&case, &result, &stresses)?;
    let mut deformed = case.volume;
    for (p, u) in deformed.points.iter_mut().zip(&result.displacement) {
        *p += *u;
    }
    render::stress(&deformed, &stresses)?;
    output::summary(young, poisson, force, peak, max_stress)
}
