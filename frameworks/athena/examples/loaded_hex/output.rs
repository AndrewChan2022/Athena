use super::Case;
use anyhow::Result;
use athena_impulse::fem::Equilibrium;
use std::fs::File;
use std::io::{BufWriter, Write};

pub fn save(case: &Case, result: &Equilibrium, stresses: &[f64]) -> Result<()> {
    std::fs::create_dir_all("target/loaded_hex")?;
    let mut nodes = BufWriter::new(File::create("target/loaded_hex/nodes.csv")?);
    writeln!(nodes, "node,ux_m,uy_m,uz_m,fx_N,fy_N,fz_N,rx_N,ry_N,rz_N,fixed")?;
    let mut fixed = vec![false; case.volume.points.len()];
    for b in &case.fixed {
        fixed[b.node] = true;
    }
    for (i, id) in case.volume.labels.iter().enumerate() {
        let u = result.displacement[i];
        let f = case.loads[i];
        let r = result.reactions[i];
        writeln!(
            nodes,
            "{id},{},{},{},{},{},{},{},{},{},{}",
            u.x, u.y, u.z, f.x, f.y, f.z, r.x, r.y, r.z, fixed[i]
        )?;
    }
    nodes.flush()?;
    let mut elements = BufWriter::new(File::create("target/loaded_hex/elements.csv")?);
    writeln!(elements, "element,group,von_mises_Pa")?;
    for (cell, s) in case.volume.cells.iter().zip(stresses) {
        writeln!(elements, "{},{},{s}", cell.id, cell.group)?;
    }
    elements.flush()?;
    Ok(())
}

pub fn summary(young: f64, poisson: f64, force: f64, peak: f64, maximum: f64) -> Result<()> {
    let colors = athena_prism::view::RAMP.map(|[r, g, b]| format!("rgb({r},{g},{b})"));
    let page = include_str!("report.html")
        .replace("@palette", &colors.join(","))
        .replace("@force", &format!("{force:.2}"))
        .replace("@young", &format!("{:.3}", young * 1e-6))
        .replace("@nu", &format!("{poisson:.3}"))
        .replace("@peak", &format!("{:.4}", peak * 1000.0))
        .replace("@max", &format!("{:.2}", maximum * 0.001))
        .replace("@mid", &format!("{:.2}", maximum * 0.0005));
    std::fs::write("target/loaded_hex/index.html", page)?;
    Ok(())
}
