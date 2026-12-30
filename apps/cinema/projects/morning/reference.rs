//! Replay one exposure with a separate random stream and the exact same
//! GPU vertex buffers. Keep only one exposure's shutter samples alive.
use super::{PathTracer, ResidentSample, Result, SceneSample, Settings, Shutter, delivery, ensure};
use athena_prism::capture::Headless;
use std::path::{Path, PathBuf};

pub(super) struct Reference {
    output: delivery::Output,
    folder: PathBuf,
    samples: u32,
    snapshots: Vec<(f64, ResidentSample)>,
}

impl Reference {
    pub fn open(
        folder: &Path,
        liquid: bool,
        mode: &str,
        samples: u32,
        times: u32,
    ) -> Result<Option<Self>> {
        let Some(value) = std::env::var_os("PRISM_REFERENCE_SPP") else {
            return Ok(None);
        };
        let budget = value.to_string_lossy().parse::<u32>()?;
        ensure!(liquid && mode == "spatial", "paired study requires spatial FLIP or APIC");
        ensure!(budget > samples && budget.is_multiple_of(times), "invalid reference budget");
        let folder = folder.join("reference");
        std::fs::create_dir(&folder)?;
        Ok(Some(Self {
            output: delivery::Output::reference_beauty(mode)?,
            folder,
            samples: budget,
            snapshots: Vec::new(),
        }))
    }

    pub fn record(&mut self, seconds: f64, step: &ResidentSample) -> Result<()> {
        ensure!(step.volume.is_none() && step.sample.volume.is_none(), "unexpected volume");
        self.snapshots.push((
            seconds,
            ResidentSample {
                meshes: step.meshes.clone(),
                volume: None,
                sample: SceneSample {
                    scene: step.sample.scene.clone(),
                    view: step.sample.view,
                    lens: step.sample.lens,
                    lighting: step.sample.lighting.clone(),
                    volume: None,
                },
            },
        ));
        Ok(())
    }

    pub fn replay(
        &mut self,
        gpu: &Headless,
        tracer: &mut PathTracer,
        delivery: &mut delivery::Delivery,
        index: u32,
        width: u32,
        mut settings: Settings,
        shutter: Shutter,
        exposure: f32,
    ) -> Result<()> {
        let mut snapshots = self.snapshots.drain(..);
        settings.seed = settings.seed.wrapping_add(1_000_003);
        let frame = tracer.render_resident_exposure(
            [width, width * 9 / 16],
            settings,
            self.samples,
            shutter,
            |time| {
                let Some((expected, sample)) = snapshots.next() else {
                    anyhow::bail!("missing reference geometry");
                };
                ensure!(time == expected, "reference shutter time changed");
                Ok(sample)
            },
        )?;
        ensure!(snapshots.len() == 0, "unused shutter geometry");
        let file = self.folder.join(format!("splash-{index:03}.png"));
        delivery.write(gpu, tracer, &frame.image, &file, exposure, &mut self.output)?;
        println!("reference frame={index} spp={} triangles={}", self.samples, frame.stats.triangles);
        Ok(())
    }
}
