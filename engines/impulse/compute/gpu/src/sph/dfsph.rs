//! Equal-mass DFSPH with fixed tank walls. Projection decisions remain on the GPU.
use super::{Liquid, normalization};
use crate::{
    bins::Bins,
    compute::{Kernel, download, uniform, upload},
    particles::ParticlePool,
    storage,
};
use wgpu::{Buffer, CommandEncoder, Device, Queue};

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ProjectionReport {
    /// Both errors are dimensionless (rate times dt for divergence).
    pub initial: f32,
    pub residual: f32,
    pub iterations: u32,
    stop: u32,
}

impl ProjectionReport {
    /// Input outside the tank or arithmetic outside the supported range.
    pub fn invalid(self) -> bool {
        self.stop == 3
    }

    pub fn converged(self) -> bool {
        self.stop == 1
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DfsphReport {
    pub density: ProjectionReport,
    pub divergence: ProjectionReport,
    peak: u32,
    /// 1 for invalid state or tank escape, 2 for overlapping spheres.
    pub invalid_solid: u32,
}

impl DfsphReport {
    pub fn accepted(self) -> bool {
        self.density.converged() && self.divergence.converged() && self.invalid_solid == 0
    }
}

/// Frictionless translating boundary. Zero inverse mass prescribes a velocity.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Sphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub inverse_mass: f32,
}

pub struct Dfsph {
    bodies: Buffer,
    count: u32,
    mass: f32,
    exchange: Buffer,
    partial: Buffer,
    trial: Buffer,
    reaction: Kernel,
    integrate: Kernel,
    commit_bodies: Kernel,
    liquid: Liquid,
    iterations: u32,
    tolerance: f32,
    bins: Bins,
    n: u32,
    basis: Buffer,
    velocity: Buffer,
    control: Buffer,
    predicted: Buffer,
    rebuild: Kernel,
    measure: Kernel,
    decide: Kernel,
    correct: Kernel,
    advect: Kernel,
    commit: Kernel,
}

impl Dfsph {
    /// Liquid.sound_speed applies only to WCSPH.
    pub fn new(
        d: &Device,
        pool: &ParticlePool,
        liquid: Liquid,
        iterations: u32,
        tolerance: f32,
    ) -> Self {
        assert!(iterations > 0 && tolerance > 0.0 && tolerance.is_finite());
        assert!(liquid.viscosity >= 0.0 && liquid.viscosity.is_finite());
        let n = (pool.state().size() / 32) as u32;
        assert!(u64::from(n) * 48 <= u64::from(d.limits().max_storage_buffer_binding_size));
        let dims = liquid.cells.map(|size| (size as f64 / 2.3).ceil() as u32);
        let bins = Bins::new(d, n, liquid.origin, 2.3 * liquid.spacing, dims);
        let src = concat!(
            include_str!("../bins.wgsl"),
            "\n",
            include_str!("spline.wgsl"),
            "\n",
            include_str!("dfsph.wgsl"),
            "\n",
            include_str!("coupling.wgsl")
        );
        Self {
            bodies: storage(d, 32),
            count: 0,
            mass: 0.0,
            exchange: storage(d, 16),
            partial: storage(d, 16),
            trial: storage(d, 32),
            reaction: Kernel::new(d, src, "reaction"),
            integrate: Kernel::new(d, src, "integrate_bodies"),
            commit_bodies: Kernel::new(d, src, "commit_bodies"),
            liquid,
            iterations,
            tolerance,
            bins,
            n,
            basis: storage(d, u64::from(n) * 48),
            velocity: storage(d, u64::from(n) * 16),
            control: storage(d, 40),
            predicted: storage(d, pool.state().size()),
            rebuild: Kernel::new(d, src, "rebuild"),
            measure: Kernel::new(d, src, "measure"),
            decide: Kernel::new(d, src, "decide"),
            correct: Kernel::new(d, src, "correct"),
            advect: Kernel::new(d, src, "advect"),
            commit: Kernel::new(d, src, "commit"),
        }
    }

    /// Add a small set of disjoint moving boundaries. Particle mass is
    /// density times rest spacing cubed, as in the CPU liquid solver.
    pub fn with_spheres(mut self, d: &Device, density: f32, spheres: &[Sphere]) -> Self {
        let l = self.liquid;
        self.mass = density * l.spacing.powi(3);
        assert!(self.mass > 0.0 && self.mass.is_finite() && !spheres.is_empty());
        for (i, b) in spheres.iter().enumerate() {
            assert!(b.radius > 0.0 && b.inverse_mass >= 0.0 && b.inverse_mass.is_finite());
            for a in 0..3 {
                let x = b.center[a] - l.origin[a];
                assert!(
                    b.velocity[a].is_finite()
                        && x >= b.radius
                        && x <= l.cells[a] as f32 * l.spacing - b.radius
                );
            }
            for other in &spheres[..i] {
                let mut squared = 0.0;
                for a in 0..3 {
                    squared += (other.center[a] - b.center[a]).powi(2);
                }
                assert!(squared >= (other.radius + b.radius).powi(2));
            }
        }
        self.count = u32::try_from(spheres.len()).unwrap();
        let groups = u64::from(self.count) * u64::from(self.n.div_ceil(256));
        let bytes = 16 * u64::from(self.n) * u64::from(self.count);
        assert!(groups <= u64::from(d.limits().max_compute_workgroups_per_dimension));
        assert!(bytes <= u64::from(d.limits().max_storage_buffer_binding_size));
        self.bodies = upload(d, spheres);
        self.exchange = storage(d, bytes);
        self.partial = storage(d, 16 * groups);
        self.trial = storage(d, self.bodies.size());
        self
    }

    pub fn spheres(&self, d: &Device, q: &Queue) -> Vec<Sphere> {
        download(d, q, &self.bodies, self.count as usize)
    }

    pub fn sphere_buffer(&self) -> (&Buffer, u32) {
        (&self.bodies, self.count)
    }

    pub(crate) fn step_limits(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        pool: &ParticlePool,
        kernel: &Kernel,
        peak: &Buffer,
    ) -> Liquid {
        assert_eq!(pool.state().size(), self.predicted.size());
        let count = uniform(d, &[self.count, 0, 0, 0]);
        kernel.dispatch(
            d,
            e,
            self.n.max(self.count),
            &[(1, pool.indirect()), (2, pool.state()), (10, peak), (11, &self.bodies), (12, &count)],
        );
        self.liquid
    }

    /// A rejected attempt leaves the pool untouched. Report the last attempt
    /// after submission before advancing a host-owned clock.
    pub fn step(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        pool: &ParticlePool,
        dt: f32,
        gravity: [f32; 3],
    ) {
        assert!(dt > 0.0 && dt.is_finite() && gravity.iter().all(|v| v.is_finite()));
        e.clear_buffer(&self.control, 0, None);
        let l = self.liquid;
        let [x, y, z] = l.origin;
        let [nx, ny, nz] = l.cells.map(|v| v as f32);
        let [gx, gy, gz] = gravity;
        for stage in 0..2 {
            let (src, dst, tol) = if stage == 0 {
                (pool.state(), &self.predicted, self.tolerance)
            } else {
                (&self.predicted, pool.state(), self.tolerance * 0.1)
            };
            self.bins.build(d, e, src, pool.indirect());
            let params = uniform(
                d,
                &[
                    x,
                    y,
                    z,
                    l.spacing,
                    nx,
                    ny,
                    nz,
                    l.spacing * 1.15,
                    gx,
                    gy,
                    gz,
                    dt,
                    normalization(),
                    l.viscosity,
                    tol,
                    self.mass,
                    f32::from_bits(stage),
                    f32::from_bits(self.iterations),
                    f32::from_bits(self.count),
                    0.0,
                ],
            );
            let args = [
                (0, &self.bins.geometry),
                (1, pool.indirect()),
                (2, src),
                (3, &self.bins.offsets),
                (4, &self.bins.ids),
                (5, &params),
                (6, &self.basis),
                (7, &self.velocity),
                (8, &self.control),
            ];
            let bodies = (10, &self.bodies);
            let exchange = (11, &self.exchange);
            let partial = (12, &self.partial);
            let trial = (13, &self.trial);
            self.rebuild.dispatch(
                d,
                e,
                self.n,
                &[args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], bodies],
            );
            let measure = self.measure.bind(d, &args);
            let correct = self.correct.bind(d, &args);
            let decide = self.decide.bind(d, &[args[5], args[8]]);
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                for iteration in 0..=self.iterations {
                    self.measure.run(&mut pass, &measure, self.n);
                    self.decide.run(&mut pass, &decide, 1);
                    if iteration < self.iterations {
                        self.correct.run(&mut pass, &correct, self.n);
                    }
                }
            }
            if stage == 0 {
                self.advect.dispatch(
                    d,
                    e,
                    self.n,
                    &[args[1], args[2], args[5], args[6], args[7], (9, dst), bodies, exchange],
                );
            } else {
                if self.count > 0 {
                    self.reaction.dispatch(
                        d,
                        e,
                        self.n.div_ceil(256) * self.count * 256,
                        &[args[1], args[2], args[5], args[6], bodies, exchange, partial],
                    );
                    self.integrate.dispatch(
                        d,
                        e,
                        self.count * 256,
                        &[args[5], args[8], bodies, partial, trial],
                    );
                    self.commit_bodies.dispatch(d, e, self.count, &[args[5], args[8], bodies, trial]);
                }
                self.commit.dispatch(d, e, self.n, &[args[1], args[2], args[7], args[8], (9, dst)]);
            }
        }
    }

    pub fn report(&self, d: &Device, q: &Queue) -> DfsphReport {
        download(d, q, &self.control, 1)[0]
    }
}
