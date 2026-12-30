use anyhow::{Result, ensure};
use athena_prism::{
    raytracing::path::{Film, PathTracer, Settings},
    samples::demo::Model,
};

#[derive(Default)]
pub struct Error {
    pub pixels: usize,
    pub energy: f64,
    pub reference: f64,
    pub squared: f64,
    pub variance: f64,
}

impl Error {
    pub fn measure(&mut self, image: &Film, reference: &Film, floor: u32, crop: bool) {
        let width = image.size()[0] as usize;
        for (i, (a, b)) in image.pixels().iter().zip(reference.pixels()).enumerate() {
            if crop {
                if !(184..236).contains(&(i % width)) || !(280..311).contains(&(i / width)) {
                    continue;
                }
            } else if b.object != floor {
                continue;
            }
            self.pixels += 1;
            self.energy += a.beauty.as_dvec3().element_sum();
            self.reference += b.beauty.as_dvec3().element_sum();
            self.squared += (a.beauty.as_dvec3() - b.beauty.as_dvec3()).length_squared();
            self.variance += f64::from(a.variance);
        }
    }
}

pub fn timed(
    tracer: &mut PathTracer,
    model: &Model,
    size: [u32; 2],
    settings: Settings,
    batch: u32,
) -> Result<f64> {
    const BUDGET_MS: f64 = 120.;
    tracer.reset();
    let mut elapsed = 0.;
    while elapsed < BUDGET_MS {
        let mut count = batch;
        if tracer.samples() > 0 {
            let remaining = (BUDGET_MS - elapsed) * f64::from(tracer.samples()) / elapsed;
            if remaining < 0.5 {
                break;
            }
            count = count.min(remaining.round() as u32);
        }
        let (_, ms) = tracer.profile_batch(&model.scene, &model.view, size, settings, count)?;
        ensure!(ms.is_finite() && ms > 0.);
        elapsed += ms;
    }
    Ok(elapsed)
}
