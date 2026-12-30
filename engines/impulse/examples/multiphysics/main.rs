//! Headless multiphysics experiments. All display units are handled by the viewer.
mod plume;
mod record;
mod sheet;

fn main() -> std::io::Result<()> {
    if std::env::args().any(|arg| arg == "--sheet-refinement") {
        sheet::run(1);
        sheet::run(2);
        return Ok(());
    }
    let recordings = [plume::run(true), plume::run(false), sheet::run(1)];
    record::save(&recordings)
}
