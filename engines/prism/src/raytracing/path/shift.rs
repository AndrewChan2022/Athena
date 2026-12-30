use super::{PathTracer, Resampling};
use anyhow::{Context, Result, ensure};

/// Spatial proposals in the last iteration. Counts precede reservoir selection.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShiftStats {
    pub attempted: u64,
    pub reconnected: u64,
    pub half_vector: u64,
    pub after_delta: u64,
}

impl PathTracer {
    pub fn read_shift_stats(&self) -> Result<ShiftStats> {
        ensure!(
            matches!(self.resampling, Resampling::Reconnect | Resampling::Hybrid),
            "requires path shifts"
        );
        let history = self.history.as_ref().context("render before inspecting shifts")?;
        ensure!(history.samples > 0, "empty shift history");
        let stride = history.sum.size() / self.sum_banks();
        let bank = 1 + u64::from((history.samples - 1) & 1);
        let records = self.download_range::<[f32; 4]>(&history.sum, bank * stride, stride)?;
        let mut stats = ShiftStats::default();
        for record in records {
            let flags = (record[3] as u32) >> 16;
            stats.attempted += u64::from(flags & 1);
            stats.reconnected += u64::from((flags >> 1) & 1);
            stats.half_vector += u64::from((flags >> 2) & 1);
            stats.after_delta += u64::from((flags >> 3) & 1);
        }
        Ok(stats)
    }
}
