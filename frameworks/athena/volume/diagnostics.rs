//! Off-line measurements at the end of a submitted simulation step.
use super::*;
use impulse_fields::compute::download;

pub struct MistSnapshot {
    pub readback_bytes: u64,
    pub shape: [u32; 3],
    /// Slot, XYZ, age, mass, liquid fraction, excess heat and drift XYZ.
    pub markers: Vec<[f32; 11]>,
    /// Linear voxel index, deposited signal and mist extinction per scene unit.
    pub voxels: Vec<[f32; 3]>,
}

fn active_marker(slot: usize, m: &[f32; 28]) -> Option<[f32; 11]> {
    if m[7] <= 0. {
        return None;
    }
    Some([slot as f32, m[4], m[5], m[6], m[3], m[7], m[9], m[10], m[23], m[27], m[15]])
}

// Match the mist-only contribution in mist.wgsl::pack before adding soot.
fn sparse_voxels(channels: &[u32], count: usize, extinction: f32) -> Vec<[f32; 3]> {
    const FIXED: f32 = 2097152.;
    let mut samples = Vec::new();
    for i in 0..count {
        let peak = channels[count + i].max(channels[2 * count + i]).max(channels[3 * count + i]);
        if channels[i] > 0 || peak > 0 {
            let sigma = (peak as f32 * (extinction / FIXED)).min(210.);
            samples.push([i as f32, channels[i] as f32 / FIXED, sigma]);
        }
    }
    samples
}

impl Mist {
    /// Diagnostic only. Deposit at the exact tick boundary. The next shutter
    /// reconstruction clears the scratch grid before depositing its own sample.
    pub fn snapshot(&self, device: &Device, queue: &Queue, extinction: f32) -> Result<MistSnapshot> {
        ensure!(extinction.is_finite() && extinction > 0.);
        let mut encoder = device.create_command_encoder(&Default::default());
        let constants = self.constants(device, 1., extinction);
        self.deposit_at(device, &mut encoder, &constants)?;
        queue.submit([encoder.finish()]);
        let count = CELLS_OUT as usize;
        let density = download::<u32>(device, queue, &self.density, 4 * count);
        let voxels = sparse_voxels(&density, count, extinction);
        drop(density);
        let rows = download::<[f32; 28]>(device, queue, &self.markers, SLOTS as usize);
        let markers = rows.iter().enumerate().filter_map(|(i, row)| active_marker(i, row)).collect();
        Ok(MistSnapshot {
            readback_bytes: self.markers.size() + (4 * count * size_of::<u32>()) as u64,
            shape: SHAPE,
            markers,
            voxels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_keeps_current_fraction_and_persistent_drift() {
        let mut row = std::array::from_fn(|i| i as f32);
        let sample = active_marker(5, &row).unwrap();
        assert_eq!(sample, [5., 4., 5., 6., 3., 7., 9., 10., 23., 27., 15.]);
        row[7] = 0.;
        assert!(active_marker(5, &row).is_none());
    }

    #[test]
    fn capture_preserves_concentration_and_clamps_only_extinction() {
        let n = 2097152;
        let grid = [n, n / 2, 0, 0, n, 0, n / 8, n / 4, 0, n / 2, 0, 0];
        let rows = sparse_voxels(&grid, 3, 300.);
        assert_eq!(rows, [[0., 1., 150.], [1., 0.5, 210.]]);
    }
}
