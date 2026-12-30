//! GPU timestamps bracket transport, queue maintenance and display mapping.
//! Exposure profiling additionally times accelerator builds and device copies.
use super::*;

impl PathTracer {
    /// Optionally include accelerator and transport timings for all submissions
    /// in an exposure. Call finish_profile before starting another recording.
    pub fn begin_profile(&mut self) -> Result<()> {
        ensure!(self.timings.is_none(), "a timing recording is already active");
        ensure!(
            self.device.features().contains(Features::TIMESTAMP_QUERY),
            "GPU timestamps unavailable"
        );
        self.timings = Some(Vec::new());
        Ok(())
    }

    /// Return GPU milliseconds for scene copies/builds and transport/display.
    pub fn finish_profile(&mut self) -> Result<[f64; 2]> {
        let pending =
            self.timings.take().ok_or_else(|| {
                anyhow::anyhow!("no timing recording in progress")
            })?;
        let mut totals = [0.; 2];
        let factor = f64::from(self.queue.get_timestamp_period()) / 1e6;
        for buffer in pending {
            let times = self.download::<u64>(&buffer)?;
            for i in 0..2 {
                totals[i] += times[i + 1].wrapping_sub(times[i]) as f64 * factor;
            }
        }
        Ok(totals)
    }

    /// Accumulate one batch and synchronously read its GPU duration in milliseconds.
    pub fn profile_batch(
        &mut self,
        scene: &Scene,
        view: &View,
        size: [u32; 2],
        settings: Settings,
        samples: u32,
    ) -> Result<(Output, f64)> {
        ensure!(
            self.device.features().contains(Features::TIMESTAMP_QUERY),
            "GPU timestamps unavailable"
        );
        let queries = self.device.create_query_set(&QuerySetDescriptor {
            label: Some("Transport duration"),
            ty: QueryType::Timestamp,
            count: 2,
        });
        self.timer = Some(queries.clone());
        let result = self.accumulate(scene, view, size, settings, samples);
        self.timer = None;
        let output = result?;
        let target = self.device.create_buffer(&BufferDescriptor {
            label: Some("Path timing"),
            size: 16,
            usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.resolve_query_set(&queries, 0..2, &target, 0);
        self.queue.submit([encoder.finish()]);
        let times = self.download::<u64>(&target)?;
        let ticks = times[1].wrapping_sub(times[0]);
        Ok((output, ticks as f64 * f64::from(self.queue.get_timestamp_period()) / 1e6))
    }
}

pub(super) fn mark(encoder: &mut CommandEncoder, timer: Option<&QuerySet>, index: u32) {
    if let Some(query_set) = timer {
        let _marker = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("Path timing boundary"),
            timestamp_writes: Some(ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: None,
            }),
        });
    }
}
