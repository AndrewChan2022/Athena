//! Adaptive subcycling. The GPU reduces stability bounds and validates each
//! trial. The host reads only scalars and diagnostics, then advances time.
use crate::{
    compute::{Kernel, download},
    grid::Grid,
    particles::ParticlePool,
    sph::Dfsph,
    storage,
};
use wgpu::{Buffer, CommandEncoder, Device, Queue};

pub struct Adaptive {
    pub min_dt: f32,
    pub max_dt: f32,
    pub max_steps: u32,
    peak: Buffer,
    grid: Kernel,
    liquid: Kernel,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Progress {
    pub elapsed: f64,
    pub steps: u32,
    pub retries: u32,
    pub smallest: f32,
    pub largest: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    StepBudget,
    StabilityLimit,
    InvalidState,
    Rejected,
}

/// Accepted earlier substeps remain committed. Resume from progress.elapsed.
#[derive(Debug)]
pub struct Failure {
    pub progress: Progress,
    pub reason: Stop,
}

enum Trial {
    Accept,
    Retry,
    Invalid,
}

struct Limits {
    travel: f32,
    diffusion: f32,
}

impl Adaptive {
    pub fn new(d: &Device, min_dt: f32, max_dt: f32) -> Self {
        assert!(min_dt > 0.0 && min_dt <= max_dt && max_dt.is_finite());
        let src = concat!(
            include_str!("bins.wgsl"),
            "\n",
            include_str!("grid/common.wgsl"),
            "\n",
            include_str!("adaptive.wgsl")
        );
        Self {
            min_dt,
            max_dt,
            max_steps: 4096,
            peak: storage(d, 8),
            grid: Kernel::new(d, src, "grid_speed"),
            liquid: Kernel::new(d, src, "liquid_speed"),
        }
    }

    pub fn advance_grid(
        &self,
        d: &Device,
        q: &Queue,
        grid: &Grid,
        span: f32,
        gravity: [f32; 3],
    ) -> Result<Progress, Failure> {
        self.run(
            d,
            q,
            span,
            gravity,
            |e| {
                let cfl = grid.step_limits(d, e, &self.grid, &self.peak);
                Limits {
                    travel: cfl * grid.spacing,
                    diffusion: f32::INFINITY,
                }
            },
            |dt| {
                let mut e = d.create_command_encoder(&Default::default());
                grid.step(d, &mut e, dt, gravity);
                q.submit([e.finish()]);
                let r = grid.report(d, q);
                if r.accepted() {
                    Trial::Accept
                } else {
                    Trial::Retry
                }
            },
        )
    }

    pub fn advance_liquid(
        &self,
        d: &Device,
        q: &Queue,
        s: &Dfsph,
        pool: &ParticlePool,
        span: f32,
        gravity: [f32; 3],
    ) -> Result<Progress, Failure> {
        self.run(
            d,
            q,
            span,
            gravity,
            |e| {
                let l = s.step_limits(d, e, pool, &self.liquid, &self.peak);
                let h = 1.15 * l.spacing;
                Limits {
                    travel: 0.25 * h,
                    diffusion: 0.1 * h * h / l.viscosity.max(1e-12),
                }
            },
            |dt| {
                let mut e = d.create_command_encoder(&Default::default());
                s.step(d, &mut e, pool, dt, gravity);
                q.submit([e.finish()]);
                let r = s.report(d, q);
                if r.accepted() {
                    Trial::Accept
                } else if r.density.invalid() || r.divergence.invalid() {
                    Trial::Invalid
                } else {
                    Trial::Retry
                }
            },
        )
    }

    fn run(
        &self,
        d: &Device,
        q: &Queue,
        span: f32,
        gravity: [f32; 3],
        limits: impl Fn(&mut CommandEncoder) -> Limits,
        trial: impl Fn(f32) -> Trial,
    ) -> Result<Progress, Failure> {
        assert!(self.min_dt > 0.0 && self.min_dt <= self.max_dt && self.max_dt.is_finite());
        assert!(span > 0.0 && span.is_finite() && gravity.iter().all(|x| x.is_finite()));
        let acceleration = gravity.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut progress = Progress::default();
        let mut ceiling = self.max_dt;
        while progress.elapsed < f64::from(span) {
            if progress.steps >= self.max_steps {
                return Err(Failure {
                    progress,
                    reason: Stop::StepBudget,
                });
            }
            let mut e = d.create_command_encoder(&Default::default());
            e.clear_buffer(&self.peak, 0, None);
            let bounds = limits(&mut e);
            q.submit([e.finish()]);
            let peak = download::<f32>(d, q, &self.peak, 2);
            let speed = peak[0] + peak[1];
            if !speed.is_finite() {
                return Err(Failure {
                    progress,
                    reason: Stop::InvalidState,
                });
            }
            // Positive root of (speed + acceleration * dt) * dt = travel.
            let denom = speed + (speed * speed + 4.0 * acceleration * bounds.travel).sqrt();
            let stable = (2.0 * bounds.travel / denom.max(1e-20)).min(bounds.diffusion);
            let remaining = (f64::from(span) - progress.elapsed) as f32;
            let minimum = self.min_dt.min(remaining);
            let mut dt = remaining.min(stable).min(ceiling);
            if dt < minimum {
                return Err(Failure {
                    progress,
                    reason: Stop::StabilityLimit,
                });
            }
            loop {
                match trial(dt) {
                    Trial::Invalid => {
                        return Err(Failure {
                            progress,
                            reason: Stop::InvalidState,
                        });
                    }
                    Trial::Accept => {
                        break;
                    }
                    Trial::Retry => {
                        if dt <= minimum {
                            return Err(Failure {
                                progress,
                                reason: Stop::Rejected,
                            });
                        }
                        progress.retries += 1;
                        dt = (dt * 0.5).max(minimum);
                    }
                }
            }
            if progress.steps == 0 {
                progress.smallest = dt;
            }
            progress.smallest = progress.smallest.min(dt);
            progress.largest = progress.largest.max(dt);
            progress.steps += 1;
            if dt == remaining {
                progress.elapsed = f64::from(span);
            } else {
                progress.elapsed += f64::from(dt);
            }
            ceiling = (dt * 1.5).min(self.max_dt);
        }
        Ok(progress)
    }
}
