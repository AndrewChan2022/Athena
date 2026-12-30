//! Read the same binary MSH 2.2 file as Prism and check the affine patch
//! response using Impulse. No mesh edits, reordering or graphics device.
use anyhow::{Context, Result, anyhow, ensure};
use athena_impulse::{
    DVec3,
    fem::{Elastic, Element, Model},
};
use athena_prism::geometry::hex::Volume;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().context("expected a Athena binary structured.msh")?;
    let scale =
        args.next().context("specify meters per coordinate unit, e.g. 0.001 for mm")?.parse::<f64>()?;
    ensure!(scale.is_finite() && scale > 0.0, "invalid scale");
    let volume = Volume::read(&std::fs::read(path)?)?;
    let points = volume.points.iter().map(|&p| p * scale).collect();
    let cells = volume.cells.iter().map(|cell| Element::Hex8(cell.nodes.map(|n| n as usize))).collect();
    let material = Elastic {
        young: 1.0e6,
        poisson: 0.25,
        density: 1000.0,
    };
    let model = Model::new(points, cells, material).map_err(|err| {
        if let athena_impulse::fem::Error::InvalidJacobian(id) = err {
            return anyhow!("invalid Jacobian in Gmsh element {}", volume.cells[id].id);
        }
        anyhow!("mesh validation failed {err:?}")
    })?;
    let strain = 1e-4;
    let origin = model.nodes()[0];
    let displacement: Vec<_> = model
        .nodes()
        .iter()
        .map(|p| (*p - origin) * DVec3::new(1.0, -material.poisson, -material.poisson) * strain)
        .collect();
    let expected = material.young * strain;
    let response = model.response(&displacement).map_err(|err| anyhow!("response failed {err:?}"))?;
    let mut error = 0.0f64;
    for r in response {
        let delta = r.stress - glam::DMat3::from_diagonal(DVec3::X * expected);
        for x in delta.to_cols_array() {
            ensure!(x.is_finite(), "nonfinite stress");
            error = error.max(x.abs() / expected);
        }
    }
    let internal =
        model.internal_forces(&displacement).map_err(|err| anyhow!("internal forces {err:?}"))?;
    let energy = 0.5 * internal.iter().zip(&displacement).map(|(f, u)| f.dot(*u)).sum::<f64>();
    let reference = 0.5 * model.volume() * strain * expected;
    println!(
        "nodes={} Hex8={} volume={:.9e} m^3 stress_relative_error={:.4e} energy_relative_error={:.4e}",
        model.nodes().len(),
        model.cells().len(),
        model.volume(),
        error,
        (energy / reference - 1.0).abs()
    );
    ensure!(error < 1e-7 && (energy / reference - 1.0).abs() < 1e-7, "affine field verification failed");
    Ok(())
}
