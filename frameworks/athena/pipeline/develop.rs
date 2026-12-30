//! Develop verified linear masters without opening a GPU or advancing a solver.
use anyhow::{Result, ensure};
use crate::compositing::Look;
use glam::Vec3;
use athena_prism::raytracing::path::{read_linear_beauty, write_display};
use std::{fs, path::Path};

fn accumulate(sum: &mut [Vec3], pixels: &[Vec3], weight: f32) -> Result<()> {
    ensure!(sum.len() == pixels.len(), "incompatible exposure sizes");
    ensure!(weight.is_finite() && weight >= 0., "invalid exposure weight");
    for (out, pixel) in sum.iter_mut().zip(pixels) {
        *out += *pixel * weight;
    }
    Ok(())
}

/// Integrate consecutive EXR exposures before applying a display look.
/// Every output frame uses its first exposure as the common camera scale.
pub fn develop(
    input: &Path,
    output: &Path,
    shot: &str,
    stride: usize,
    exposures: &[f32],
    grade: Option<&Look>,
) -> Result<()> {
    ensure!(
        !shot.is_empty() && !shot.contains(['/', '\\', ':']),
        "expected a file stem"
    );
    ensure!(
        stride > 0 && !exposures.is_empty() && exposures.len().is_multiple_of(stride),
        "incomplete exposure group"
    );
    fs::create_dir_all(output)?;
    let mut dimensions = None;
    for (frame, group) in exposures.chunks_exact(stride).enumerate() {
        let mut rgb = Vec::new();
        let exposure = group[0];
        ensure!(exposure.is_finite() && exposure > 0., "invalid exposure");
        for (i, &scale) in group.iter().enumerate() {
            let index = frame * stride + i;
            let file = input.join(format!("{shot}-{index:03}.exr"));
            let (size, pixels) = read_linear_beauty(&file)?;
            ensure!(*dimensions.get_or_insert(size) == size, "master dimensions changed");
            rgb.resize(pixels.len(), Vec3::ZERO);
            // Keep the common camera scale after grading, matching normal delivery.
            accumulate(&mut rgb, &pixels, scale / exposure / stride as f32)?;
        }
        let size = dimensions.unwrap();
        if let Some(grade) = grade {
            rgb = grade.apply(&rgb, size)?;
        }
        let path = output.join(format!("{shot}-{frame:03}.png"));
        write_display(&path, &rgb, size, exposure)?;
    }
    Ok(())
}

#[test]
fn integrate_hdr_before_display() -> Result<()> {
    let mut sum = [Vec3::ZERO];
    accumulate(&mut sum, &[Vec3::new(0., 1., 12.)], 0.5)?;
    accumulate(&mut sum, &[Vec3::new(1., 1., 0.)], 0.5)?;
    assert_eq!(sum[0], Vec3::new(0.5, 1., 6.));
    assert!(accumulate(&mut sum, &[], 1.).is_err());
    assert!(accumulate(&mut sum, &[Vec3::ZERO], f32::NAN).is_err());
    Ok(())
}
