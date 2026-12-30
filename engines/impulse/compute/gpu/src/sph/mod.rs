//! GPU WCSPH and DFSPH. The particle pool remains resident and keeps
//! its stable indices. Lifetime and radius are metadata during a liquid tick.
mod dfsph;
use crate::compute::{Kernel, uniform};
use crate::particles::ParticlePool;
use crate::sort::RadixSort;
use crate::storage;
pub use dfsph::{Dfsph, DfsphReport, ProjectionReport, Sphere};
use wgpu::{Buffer, CommandEncoder, Device};

#[derive(Clone, Copy)]
pub struct Liquid {
    pub origin: [f32; 3],
    pub cells: [u32; 3],
    pub spacing: f32,
    pub sound_speed: f32,
    pub viscosity: f32,
}

pub struct Wcsph {
    liquid: Liquid,
    scale: f32,
    capacity: u32,
    index: RadixSort,
    keys: Buffer,
    coefficients: Buffer,
    next: Buffer,
    density: Kernel,
    integrate: Kernel,
}

pub(crate) fn normalization() -> f32 {
    let mut sum = 0.0;
    for z in -2..=2 {
        for y in -2..=2 {
            for x in -2..=2 {
                let q = ((x * x + y * y + z * z) as f32).sqrt() / 1.15;
                if q < 1.0 {
                    sum += 1.0 - 1.5 * q * q + 0.75 * q * q * q;
                } else if q < 2.0 {
                    sum += 0.25 * (2.0 - q).powi(3);
                }
            }
        }
    }
    sum.recip()
}

impl Wcsph {
    pub fn new(device: &Device, pool: &ParticlePool, liquid: Liquid) -> Self {
        let capacity = (pool.state().size() / 32) as u32;
        assert!(liquid.spacing.is_finite() && liquid.spacing > 0.0);
        assert!(liquid.sound_speed.is_finite() && liquid.sound_speed > 0.0);
        assert!(liquid.viscosity.is_finite() && liquid.viscosity >= 0.0);
        assert!(liquid.origin.iter().all(|x| x.is_finite()));
        assert!(liquid.cells.iter().all(|&n| n > 0 && (n as f32) <= 1024.0 * 2.3));
        let source = concat!(
            include_str!("../morton.wgsl"),
            "\n",
            include_str!("spline.wgsl"),
            "\n",
            include_str!("wcsph.wgsl")
        );
        Self {
            capacity,
            liquid,
            scale: normalization(),
            index: RadixSort::new(device, capacity),
            keys: storage(device, u64::from(capacity) * 8),
            coefficients: storage(device, u64::from(capacity) * 16),
            next: storage(device, pool.state().size()),
            density: Kernel::new(device, source, "compute_density"),
            integrate: Kernel::new(device, source, "advance_liquid"),
        }
    }

    /// Call instead of the ballistic pool update. The same pool may be
    /// rendered immediately after this command stream finishes.
    pub fn step(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        pool: &ParticlePool,
        dt: f32,
        gravity: [f32; 3],
    ) {
        assert!(dt > 0.0 && dt.is_finite() && gravity.iter().all(|v| v.is_finite()));
        let liquid = self.liquid;
        let [x, y, z] = liquid.origin;
        let [nx, ny, nz] = liquid.cells.map(|n| n as f32);
        let [gx, gy, gz] = gravity;
        let h = 1.15 * liquid.spacing;
        let params = uniform(
            device,
            &[
                x,
                y,
                z,
                liquid.spacing,
                nx,
                ny,
                nz,
                h,
                gx,
                gy,
                gz,
                dt,
                self.scale,
                liquid.sound_speed,
                liquid.viscosity,
                0.0,
            ],
        );
        self.index.spatial_index(device, encoder, pool, liquid.origin, 2.0 * h, &self.keys);
        let args = [
            (0, pool.state()),
            (1, pool.indirect()),
            (2, &self.keys),
            (3, &self.coefficients),
            (4, &params),
            (5, &self.next),
        ];
        self.density.dispatch(device, encoder, self.capacity, &args[..5]);
        self.integrate.dispatch(device, encoder, self.capacity, &args);
        encoder.copy_buffer_to_buffer(&self.next, 0, pool.state(), 0, pool.state().size());
    }
}
