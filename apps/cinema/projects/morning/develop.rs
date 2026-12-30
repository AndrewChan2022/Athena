//! Parse Morning shot settings and develop the linear masters.
use anyhow::{Result, ensure};
use std::{fs, path::Path};

pub(super) fn run(args: &[String]) -> Result<()> {
    ensure!(args.len() == 6, "cinema develop <source> <shot> <target> <stride> <exposures.txt>");
    let shot = &args[2];
    ensure!(crate::NAMES.contains(&shot.as_str()), "invalid shot");
    let input = Path::new(&args[1]);
    let output = Path::new(&args[3]);
    let stride: usize = args[4].parse()?;
    let exposures =
        fs::read_to_string(&args[5])?.lines().map(str::parse::<f32>).collect::<Result<Vec<_>, _>>()?;
    ensure!(
        matches!(stride, 1 | 2) && !exposures.is_empty() && exposures.len().is_multiple_of(stride),
        "expected complete single or paired exposures"
    );
    let grade = super::look::grade("develop")?;
    athena::pipeline::develop(input, output, shot, stride, &exposures, grade.as_ref())
}
