//! GPU particle/grid transfers on bounded 3D grids. The solver owns a
//! stable-order particle pool. Do not compact or reorder it between steps.
mod hierarchy;
mod pressure;
pub mod spray;
use crate::{
    bins::Bins,
    compute::{Kernel, download, uniform},
    particles::ParticlePool,
    pcg, storage,
};
use athena_impulse::fracture::damage;
use pressure::Projection;
use wgpu::{Buffer, CommandEncoder, Device, Queue};

#[derive(Clone, Copy, Debug)]
pub struct Domain {
    pub origin: [f32; 3],
    pub cells: [u32; 3],
    pub spacing: f32,
}

/// Prescribed, translating liquid boundary. Centre is at the start of the step.
#[derive(Clone, Copy, Debug)]
pub struct MovingSphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Floor {
    pub height: f32,
    pub friction: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub young: f32,
    pub poisson: f32,
    pub density: f32,
    pub rest_volume: f32,
    pub floor: Option<Floor>,
}

/// Compatibility name for the original elastic material.
pub type Rubber = Material;

#[derive(Clone, Copy, Debug)]
pub enum Plasticity {
    Snow {
        compression: f32,
        tension: f32,
        hardening: f32,
    },
    Sand {
        /// Internal friction angle in radians.
        friction_angle: f32,
    },
    Clay {
        /// Von Mises yield stress in pascals.
        yield_stress: f32,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum Method {
    Pic,
    /// Fraction of the FLIP velocity, with the remainder from PIC.
    Flip(f32),
    Apic,
    /// Equal-volume compressible neo-Hookean material.
    MlsMpm(Rubber),
    /// Equal-volume MLS-MPM with principal logarithmic strain return mapping.
    Plastic(Material, Plasticity),
}

#[derive(Clone, Copy)]
pub struct PressureSettings {
    /// Rebuild an aggregation V-cycle from this step's active cells.
    pub multigrid: bool,
    pub iterations: u32,
    pub relative: f32,
    pub absolute: f32,
}

impl Default for PressureSettings {
    fn default() -> Self {
        Self {
            multigrid: false,
            iterations: 64,
            relative: 1e-5,
            absolute: 1e-7,
        }
    }
}

#[derive(Debug)]
pub struct Report {
    /// Liquid cells or occupied MPM grid nodes.
    pub active: u32,
    /// Bit mask: 1 domain, 2 CFL, 4 deformation, 8 nonfinite, 16 PCG.
    pub failure: u32,
    pub divergence_before: f32,
    pub divergence_after: f32,
    pub courant: f32,
    /// Markers returned to the yield surface in the last trial.
    pub yielded: u32,
    /// Pressure impulse on the moving boundary divided by fluid density.
    /// Only consume on accepted steps.
    pub wall_impulse: [f32; 3],
    /// Coarse parents split into eight MAC cells in the last attempt.
    pub refined: u32,
    /// Local pressure solves at h/2, h/4 and h/8.
    pub patches: [u32; 3],
    /// Patches per depth with a nonzero projected capillary correction.
    pub capillary_patches: [u32; 3],
    pub fine_divergence_before: f32,
    pub fine_divergence_after: f32,
    pub pressure: Option<pcg::Report>,
}

impl Report {
    pub fn accepted(&self) -> bool {
        self.failure == 0
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    cells: [u32; 3],
    mode: u32,
    gravity_dt: [f32; 4],
    material: [f32; 4],
    floor_data: [f32; 4],
    law: [f32; 4],
    damage: [f32; 4],
    sphere: [f32; 4],
    wall_velocity: [f32; 4],
}

impl Params {
    fn new(domain: Domain, method: Method) -> Self {
        let mut params = Self {
            cells: domain.cells,
            mode: 0,
            gravity_dt: [0.0; 4],
            material: [0.0; 4],
            floor_data: [0.0; 4],
            law: [0.0; 4],
            damage: [0.0; 4],
            sphere: [0.; 4],
            wall_velocity: [0.; 4],
        };
        match method {
            Method::Pic => {}
            Method::Flip(blend) => {
                assert!((0.0..=1.0).contains(&blend));
                params.mode = 1;
                params.material[3] = blend;
            }
            Method::Apic => {
                params.mode = 2;
            }
            Method::MlsMpm(m) | Method::Plastic(m, _) => {
                assert!(m.poisson > -1.0 && m.poisson < 0.5);
                for v in [m.young, m.density, m.rest_volume] {
                    assert!(v.is_finite() && v > 0.0);
                }
                let mu = m.young / (2.0 * (1.0 + m.poisson) * m.density);
                let lambda = 2.0 * mu * m.poisson / (1.0 - 2.0 * m.poisson);
                let speed = (lambda + 2.0 * mu).sqrt();
                let mass = m.density * m.rest_volume;
                assert!(mass.is_finite() && mass > 0.0 && speed.is_finite());
                params.mode = 3;
                params.material = [mass, mu, lambda, 0.0];
                params.floor_data[3] = speed;
                if let Method::Plastic(_, law) = method {
                    match law {
                        Plasticity::Snow {
                            compression,
                            tension,
                            hardening,
                        } => {
                            assert!(
                                compression > 0.0
                                    && compression < 1.0
                                    && tension > 0.0
                                    && hardening >= 0.0
                            );
                            params.mode = 4;
                            params.law = [(-compression).ln_1p(), tension.ln_1p(), hardening, 0.0];
                        }
                        Plasticity::Sand {
                            friction_angle,
                        } => {
                            assert!((0.0..std::f32::consts::FRAC_PI_2).contains(&friction_angle));
                            let sin = friction_angle.sin();
                            let alpha = (2.0_f32 / 3.0).sqrt() * 2.0 * sin / (3.0 - sin);
                            params.mode = 5;
                            params.law[0] = (3.0 * lambda + 2.0 * mu) * alpha / (2.0 * mu);
                        }
                        Plasticity::Clay {
                            yield_stress,
                        } => {
                            assert!(yield_stress > 0.0);
                            params.mode = 6;
                            params.law[0] = yield_stress / (6.0_f32.sqrt() * mu * m.density);
                        }
                    }
                    assert!(params.law.iter().all(|x| { x.is_finite() }));
                }
                if let Some(f) = m.floor {
                    assert!(f.height.is_finite() && f.friction.is_finite() && f.friction >= 0.0);
                    params.floor_data = [f.height, f.friction, 1.0, speed];
                }
            }
        }
        params
    }
}

struct StrandPass {
    degree: Buffer,
    support: Kernel,
    damp: Kernel,
}

pub struct Grid {
    pub pressure: PressureSettings,
    /// Liquid surface tension divided by density, in m³/s².
    pub surface_tension_over_density: f32,
    /// Rest volume of one equal-volume liquid marker, in m³. Set this to
    /// estimate curvature from the particle field instead of binary cell flags.
    pub capillary_marker_volume: Option<f32>,
    /// Project curvature-driven velocity variations inside active sheet patches.
    /// Requires marker volume and sheet refinement.
    pub refine_capillarity: bool,
    /// Rebuild 2:1 pressure patches at exposed liquid sheets each step.
    pub refine_sheets: bool,
    /// Maximum subdivision depth (1..=3) when sheet refinement is enabled.
    pub sheet_levels: u32,
    /// Radial damping rate in inverse seconds for exposed liquid sheets.
    /// Zero disables both neighbour passes.
    pub strand_damping: f32,
    /// Reject liquid trials exceeding this cell displacement before commit.
    /// Zero retains diagnostic-only Courant reporting.
    pub liquid_cfl_limit: f32,
    strands: std::sync::OnceLock<StrandPass>,
    refine: std::sync::OnceLock<Kernel>,
    pool: ParticlePool,
    params: Params,
    bins: Bins,
    count: u32,
    capacity: u32,
    origin: [f32; 3],
    pub(crate) spacing: f32,
    nodes: Buffer,
    previous: Buffer,
    history: Buffer,
    trial: Buffer,
    coefficient: Buffer,
    candidate: Buffer,
    status: Buffer,
    prepare: Kernel,
    scatter: Kernel,
    gather: Kernel,
    commit: Kernel,
    projection: Option<Projection>,
}

impl Grid {
    pub fn new(d: &Device, pool: ParticlePool, domain: Domain, method: Method) -> Self {
        let params = Params::new(domain, method);
        let capacity = (pool.state().size() / 32) as u32;
        let mut count = 1u32;
        for size in domain.cells {
            assert!(size > 0 && size < 1 << 24);
            count = count.checked_mul(size + 1).expect("grid size overflow");
        }
        let bytes = u64::from(count) * 16;
        let limit = u64::from(d.limits().max_storage_buffer_binding_size);
        assert!(bytes <= limit && u64::from(capacity) * 112 <= limit);
        let dims = domain.cells.map(|n| {
            n.div_ceil(2)
        });
        let bins = Bins::new(d, capacity, domain.origin, 2.0 * domain.spacing, dims);
        let src = concat!(
            include_str!("../bins.wgsl"),
            "\n",
            include_str!("common.wgsl"),
            "\n",
            include_str!("plastic.wgsl"),
            "\n",
            include_str!("transfer.wgsl")
        );
        let projection = if params.mode >= 3 {
            None
        } else {
            Some(Projection::new(d, count))
        };
        Self {
            pressure: PressureSettings::default(),
            surface_tension_over_density: 0.,
            capillary_marker_volume: None,
            refine_capillarity: false,
            refine_sheets: false,
            sheet_levels: 1,
            strand_damping: 0.,
            liquid_cfl_limit: 0.,
            strands: std::sync::OnceLock::new(),
            refine: std::sync::OnceLock::new(),
            params,
            pool,
            bins,
            count,
            capacity,
            origin: domain.origin,
            spacing: domain.spacing,
            nodes: storage(d, bytes),
            previous: storage(d, bytes),
            history: storage(d, u64::from(capacity) * 112),
            trial: storage(d, u64::from(capacity) * 112),
            coefficient: storage(d, u64::from(capacity) * 48),
            candidate: storage(d, u64::from(capacity) * 32),
            status: storage(d, 68),
            prepare: Kernel::new(d, src, "prepare"),
            scatter: Kernel::new(d, src, "scatter"),
            gather: Kernel::new(d, src, "gather"),
            commit: Kernel::new(d, src, "commit"),
            projection,
        }
    }

    pub(crate) fn step_limits(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        kernel: &Kernel,
        peak: &Buffer,
    ) -> f32 {
        let p = uniform(d, &self.params);
        kernel.dispatch(
            d,
            e,
            self.capacity,
            &[
                (0, &self.bins.geometry),
                (1, self.pool.indirect()),
                (2, self.pool.state()),
                (5, &p),
                (6, &self.history),
                (10, peak),
            ],
        );
        if self.params.mode >= 3 {
            0.32
        } else {
            0.45
        }
    }

    /// Enable irreversible degradation before the first MLS-MPM step.
    pub fn with_damage(mut self, law: damage::Law) -> Self {
        assert!(self.params.mode >= 3 && self.params.damage[3] == 0.0 && law.valid());
        let [a, b, c] = [law.onset, law.failure, law.residual].map(|x| {
            x as f32
        });
        assert!(a > 0.0 && b > a && b.is_finite() && c < 1.0);
        self.params.damage = [a, b, c, 1.0];
        self
    }

    pub fn damage(&self, d: &Device, q: &Queue, count: usize) -> Vec<damage::History> {
        assert!(self.params.damage[3] > 0.0 && count <= self.capacity as usize);
        download::<[f32; 28]>(d, q, &self.history, count)
            .iter()
            .map(|record| damage::History {
                peak_strain: f64::from(record[25]),
                damage: f64::from(record[26]),
                released: f64::from(record[27]),
            })
            .collect()
    }

    /// Largest step that keeps the deepest requested sheet patch
    /// inside the explicit surface tension bound in refine.wgsl.
    pub fn sheet_step_limit(&self) -> f32 {
        if !self.refine_sheets || !self.refine_capillarity || self.surface_tension_over_density == 0. {
            return f32::INFINITY;
        }
        assert!((1..=3).contains(&self.sheet_levels));
        let dx = self.spacing / (1u32 << self.sheet_levels) as f32;
        0.5 * (dx.powi(3) / self.surface_tension_over_density).sqrt()
    }

    /// Read-only by convention. Expose live particle positions for Prism instancing.
    pub fn pool(&self) -> &ParticlePool {
        &self.pool
    }

    /// Padded (nx+1)*(ny+1)*(nz+1) vec4 rows, x varies fastest.
    /// XYZ are MAC face speeds or collocated grid velocities. W is MPM mass
    /// or the spline liquid fraction when marker capillarity is active.
    /// Scratch data for the most recent attempt, including rejected attempts.
    pub fn nodes(&self) -> &Buffer {
        &self.nodes
    }

    /// Last liquid trial's cell pressure times dt / (density * spacing).
    /// Same padded indexing as nodes. Read only after an accepted projection.
    pub fn pressure_potential(&self) -> Option<&Buffer> {
        self.projection.as_ref().map(|projection| {
            &projection.potential
        })
    }

    /// Encode P2G, grid forces, optional projection and G2P. GPU-side commit
    /// guards both the particle pool and affine/deformation history.
    pub fn step(&self, d: &Device, e: &mut CommandEncoder, dt: f32, gravity: [f32; 3]) {
        self.step_with_boundary(d, e, dt, gravity, None);
    }

    /// Liquid pressure uses the prescribed normal flux at solid MAC faces.
    /// The sphere must remain clear of the tank walls. Use substeps so it
    /// moves at most half a cell and the velocity is resolved in time.
    pub fn step_with_boundary(
        &self,
        d: &Device,
        e: &mut CommandEncoder,
        dt: f32,
        gravity: [f32; 3],
        boundary: Option<MovingSphere>,
    ) {
        assert!(dt > 0.0 && dt.is_finite() && gravity.into_iter().all(f32::is_finite));
        let mut params = self.params;
        if self.refine_capillarity {
            assert!(self.refine_sheets && self.capillary_marker_volume.is_some());
            params.law[1] = 1.;
        }
        if let Some(volume) = self.capillary_marker_volume {
            assert!(params.mode < 3);
            let fraction = volume / self.spacing.powi(3);
            assert!(fraction.is_finite() && fraction > 0.);
            if self.surface_tension_over_density > 0. {
                params.law[0] = fraction;
            }
        }
        if params.mode < 3 {
            let sigma = self.surface_tension_over_density;
            assert!(sigma.is_finite() && sigma >= 0.);
            params.material[0] = sigma;
        }
        params.gravity_dt = [gravity[0], gravity[1], gravity[2], dt];
        assert!((0.0..=1.0).contains(&self.liquid_cfl_limit));
        if self.liquid_cfl_limit > 0. {
            assert!(params.mode < 3);
            params.material[2] = self.liquid_cfl_limit;
        }
        assert!(self.strand_damping.is_finite() && self.strand_damping >= 0.);
        if self.strand_damping > 0. {
            assert!(params.mode < 3);
            params.material[1] = self.strand_damping;
        }
        if self.refine_sheets {
            assert!(params.mode < 3 && (1..=3).contains(&self.sheet_levels));
            params.wall_velocity[3] = self.sheet_levels as f32;
        }
        if let Some(sphere) = boundary {
            assert!(params.mode < 3 && sphere.radius > 0. && sphere.radius.is_finite());
            let mut speed_squared = 0.;
            for a in 0..3 {
                let v = sphere.velocity[a];
                speed_squared += v * v;
                params.sphere[a] = sphere.center[a] + 0.5 * dt * v;
                assert!(params.sphere[a].is_finite());
                params.wall_velocity[a] = v;
            }
            assert!(dt * speed_squared.sqrt() <= 0.5 * self.spacing);
            params.sphere[3] = sphere.radius;
        }
        let p = uniform(d, &params);
        let points = self.pool.state();
        let draw = self.pool.indirect();
        self.bins.build(d, e, points, draw);
        e.clear_buffer(&self.status, 0, None);
        let geometry = (0, &self.bins.geometry);
        let live = (1, draw);
        let input = (2, points);
        let config = (5, &p);
        let attributes = (6, &self.history);
        let grid = (7, &self.nodes);
        let old = (8, &self.previous);
        let status = (9, &self.status);
        let candidate = (10, &self.candidate);
        let trial = (11, &self.trial);
        let affine = (12, &self.coefficient);
        self.prepare.dispatch(
            d,
            e,
            self.capacity,
            &[geometry, live, input, config, attributes, status, affine],
        );
        self.scatter.dispatch(
            d,
            e,
            self.count,
            &[
                geometry,
                input,
                (3, &self.bins.offsets),
                (4, &self.bins.ids),
                config,
                grid,
                old,
                status,
                affine,
            ],
        );
        if let Some(projection) = &self.projection {
            if self.surface_tension_over_density > 0. {
                projection.capillary(d, e, self, &p);
            }
            projection.solve(d, e, self, &p);
            if boundary.is_some() {
                projection.extend(d, e, self, &p);
            }
        }
        self.gather.dispatch(
            d,
            e,
            self.capacity,
            &[geometry, live, input, config, attributes, grid, old, status, candidate, trial],
        );
        if self.refine_sheets {
            assert!(params.mode < 3);
            let refine = self.refine.get_or_init(|| {
                let source = concat!(
                    include_str!("../bins.wgsl"),
                    "\n",
                    include_str!("common.wgsl"),
                    "\n",
                    include_str!("refine.wgsl")
                );
                Kernel::new(d, source, "refine")
            });
            refine.dispatch(
                d,
                e,
                self.count,
                &[
                    geometry,
                    input,
                    (3, &self.bins.offsets),
                    (4, &self.bins.ids),
                    config,
                    grid,
                    old,
                    status,
                    candidate,
                    trial,
                ],
            );
        }
        if self.strand_damping > 0. {
            let strands = self.strands.get_or_init(|| {
                let source = concat!(
                    include_str!("../bins.wgsl"),
                    "\n",
                    include_str!("common.wgsl"),
                    "\n",
                    include_str!("refine.wgsl"),
                    "\n",
                    include_str!("strand.wgsl")
                );
                StrandPass {
                    degree: storage(d, u64::from(self.capacity) * 4),
                    support: Kernel::new(d, source, "support"),
                    damp: Kernel::new(d, source, "damp_strands"),
                }
            });
            let offsets = (3, &self.bins.offsets);
            let ids = (4, &self.bins.ids);
            let degree = (13, &strands.degree);
            strands.support.dispatch(
                d,
                e,
                self.capacity,
                &[geometry, live, input, offsets, ids, config, old, candidate, degree],
            );
            // Scatter no longer needs the coefficient scratch. Reuse it for
            // the Jacobi impulse, keeping the trial state read-only.
            strands.damp.dispatch(
                d,
                e,
                self.capacity,
                &[geometry, live, input, offsets, ids, config, status, candidate, affine, degree],
            );
        }
        self.commit.dispatch(
            d,
            e,
            self.capacity,
            &[live, config, attributes, status, candidate, trial, affine, (13, points)],
        );
    }

    /// Explicit readback for constitutive validation and exports.
    pub fn plastic_volumes(&self, d: &Device, q: &Queue, count: usize) -> Vec<f32> {
        assert!(self.params.mode > 3 && count <= self.capacity as usize);
        let records = download::<[f32; 28]>(d, q, &self.history, count);
        records
            .into_iter()
            .map(|r| {
                if r[24] == 0.0 {
                    1.0
                } else {
                    r[24]
                }
            })
            .collect()
    }

    /// Optional blocking diagnostics for the most recent attempt.
    pub fn report(&self, d: &Device, q: &Queue) -> Report {
        let data = download::<u32>(d, q, &self.status, 17);
        Report {
            active: data[0],
            yielded: data[5],
            refined: data[9],
            patches: [data[9], data[12], data[13]],
            capillary_patches: [data[14], data[15], data[16]],
            fine_divergence_before: f32::from_bits(data[10]),
            fine_divergence_after: f32::from_bits(data[11]),
            wall_impulse: std::array::from_fn(|a| {
                data[6 + a] as i32 as f32 * self.spacing.powi(3) / 65536.
            }),
            failure: data[1],
            divergence_before: f32::from_bits(data[2]),
            divergence_after: f32::from_bits(data[3]),
            courant: f32::from_bits(data[4]),
            pressure: self.projection.as_ref().map(|p| {
                p.pcg.report(d, q)
            }),
        }
    }
}
