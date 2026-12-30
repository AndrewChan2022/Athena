//! GPU thermo-cohesive particles. Seed from a CPU system once. Time integration,
//! phase equilibrium, contact, fracture and rebonding execute on the device.
use crate::{
    bins::Bins,
    compute::{Kernel, download, uniform, upload},
    sph, storage,
};
use bytemuck::{Pod, Zeroable};
use athena_impulse::coupling::phase::System;
use wgpu::{Buffer, CommandEncoder, Device, Queue};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Point {
    pub position: [f32; 3],
    pub enthalpy: f32,
    pub velocity: [f32; 3],
    padding: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Pod, Zeroable)]
pub struct Link {
    /// One-based neighbor index. Zero terminates a row.
    pub peer: u32,
    pub rest: f32,
    pub damage: f32,
    pub work: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    cells_h: [f32; 4],
    material: [f32; 4],
    melt: [f32; 4],
    vapor: [f32; 4],
    ratios: [f32; 4],
    law: [f32; 4],
    step: [f32; 4],
    gravity: [f32; 4],
    config: [u32; 4],
}

#[derive(Debug)]
pub struct Report {
    /// Flags for invalid thermal state (1), timestep (2), equilibrium (4),
    /// bond capacity (8), coincidence (16), or domain escape (32).
    pub failure: u32,
    pub broken: u32,
    pub formed: u32,
}

impl Report {
    pub fn accepted(&self) -> bool {
        self.failure == 0
    }
}

#[derive(Debug, Default)]
pub struct Balance {
    pub kinetic_change: f64,
    pub potential_change: f64,
    pub thermal_change: f64,
    pub external_heat: f64,
    pub external_work: f64,
    pub phase_work: f64,
    pub fracture_work: f64,
    pub fracture_heat: f64,
    pub viscous_heat: f64,
    pub residual: f64,
}

pub struct Solver {
    n: u32,
    params: Params,
    bins: Bins,
    draw: Buffer,
    points: Buffer,
    links: Buffer,
    trial: Buffer,
    next_links: Buffer,
    phase: Buffer,
    rows: Buffer,
    status: Buffer,
    decode: Kernel,
    prepare: Kernel,
    update: Kernel,
    relax: Kernel,
    check: Kernel,
    finish: Kernel,
    forces: Kernel,
    advance: Kernel,
    commit: Kernel,
}

impl Solver {
    /// Bounds are rounded up to whole spatial bins. Each point has a fixed
    /// number of directed links. Overflow during refreezing rejects the step.
    pub fn new(
        d: &Device,
        seed: &System,
        origin: [f32; 3],
        extent: [f32; 3],
        slots: u32,
    ) -> Result<Self, &'static str> {
        let n = u32::try_from(seed.particles().len()).map_err(|_| "particle count")?;
        let limit = u64::from(d.limits().max_storage_buffer_binding_size);
        if slots == 0 || u64::from(n) * 32 > limit || u64::from(n) * u64::from(slots) > limit / 16 {
            return Err("particle or link capacity");
        }
        let m = seed.material();
        let c = m.curve;
        let k = m.cohesion;
        let pitch = m.horizon.max(2.3 * m.spacing) as f32;
        let dims = extent.map(|v| (v / pitch).ceil() as u32);
        let mut bins_count = 1_u64;
        for a in 0..3 {
            if !origin[a].is_finite() || !extent[a].is_finite() || dims[a] == 0 || !pitch.is_normal() {
                return Err("invalid domain");
            }
            bins_count = bins_count.saturating_mul(u64::from(dims[a]));
        }
        if bins_count >= u64::from(d.limits().max_compute_workgroups_per_dimension) * 256
            || bins_count >= limit / 4
        {
            return Err("domain too large");
        }
        let mut points = Vec::with_capacity(n as usize);
        for p in seed.particles() {
            let position = p.position.as_vec3().to_array();
            for a in 0..3 {
                let t = (position[a] - origin[a]) / pitch;
                if !(0.0..dims[a] as f32).contains(&t) {
                    return Err("outside domain");
                }
            }
            points.push(Point {
                position,
                velocity: p.velocity.as_vec3().to_array(),
                enthalpy: p.enthalpy as f32,
                padding: 0.0,
            });
        }
        let mut links = vec![Link::default(); (n * slots) as usize];
        let mut degree = vec![0; n as usize];
        for b in seed.bonds() {
            let [a, z] = b.ends;
            for (i, j) in [(a, z), (z, a)] {
                if degree[i] >= slots {
                    return Err("insufficient bond slots");
                }
                links[i * slots as usize + degree[i] as usize] = Link {
                    peer: j as u32 + 1,
                    rest: b.rest as f32,
                    damage: b.damage as f32,
                    work: b.dissipated as f32,
                };
                degree[i] += 1;
            }
        }
        let mut params = Params {
            cells_h: [0.0, 0.0, 0.0, (m.spacing * 1.15) as f32],
            material: [sph::normalization(), m.mass() as f32, m.spacing as f32, m.sound_speed as f32],
            melt: [c.melting_point, c.solid_capacity, c.liquid_capacity, c.latent_heat]
                .map(|v| v as f32),
            vapor: [f32::MAX, 1.0, 1.0, f32::MAX],
            ratios: [1.0, 1.0, m.conductance as f32, m.viscosity as f32],
            law: [k.stiffness, k.onset, k.failure, k.contact_stiffness].map(|v| v as f32),
            step: [
                m.horizon as f32,
                m.fracture_heat_fraction as f32,
                c.solid_capacity.min(c.liquid_capacity) as f32,
                0.0,
            ],
            gravity: [0.0; 4],
            config: [slots, 0, 0, 0],
        };
        if let Some(v) = seed.vapor() {
            let start = c.latent_heat + (v.boiling_point - c.melting_point) * c.liquid_capacity;
            params.vapor = [start, v.latent_heat, v.gas_capacity, v.boiling_point].map(|x| x as f32);
            params.ratios[0] = (m.density / v.liquid_density) as f32;
            params.ratios[1] = (m.density / v.gas_density) as f32;
            params.step[2] = params.step[2].min(v.gas_capacity as f32);
        }
        let src = concat!(
            include_str!("../bins.wgsl"),
            "\n",
            include_str!("../sph/spline.wgsl"),
            "\n",
            include_str!("transport.wgsl"),
            "\n",
            include_str!("mechanics.wgsl")
        );
        Ok(Self {
            n,
            params,
            bins: Bins::new(d, n, origin, pitch, dims),
            draw: upload(d, &[6, n, 0, 0]),
            points: upload(d, &points),
            links: upload(d, &links),
            trial: storage(d, u64::from(n) * 32),
            next_links: storage(d, u64::from(n) * u64::from(slots) * 16),
            phase: storage(d, u64::from(n) * 16),
            rows: storage(d, u64::from(n) * 80),
            status: storage(d, 20),
            decode: Kernel::new(d, src, "decode"),
            prepare: Kernel::new(d, src, "prepare"),
            update: Kernel::new(d, src, "update_phase"),
            relax: Kernel::new(d, src, "relax"),
            check: Kernel::new(d, src, "check"),
            finish: Kernel::new(d, src, "finish"),
            forces: Kernel::new(d, src, "forces"),
            advance: Kernel::new(d, src, "move_points"),
            commit: Kernel::new(d, src, "commit_phase"),
        })
    }

    /// Supply one f32 heat increment in joules per particle. The buffer can
    /// be reused or written by an earlier compute pass. No readback here.
    pub fn step(&self, d: &Device, e: &mut CommandEncoder, dt: f32, gravity: [f32; 3], heat: &Buffer) {
        assert!(dt > 0.0 && dt.is_finite() && gravity.iter().all(|x| x.is_finite()));
        assert_eq!(heat.size(), u64::from(self.n) * 4);
        e.clear_buffer(&self.status, 0, None);
        let mut params = self.params;
        params.step[3] = dt;
        params.gravity[..3].copy_from_slice(&gravity);
        for stage in 0..2 {
            params.config[1] = stage;
            let cfg = uniform(d, &params);
            let (points, links) = if stage == 0 {
                (&self.points, &self.links)
            } else {
                (&self.trial, &self.next_links)
            };
            self.bins.build(d, e, points, &self.draw);
            let geometry = (0, &self.bins.geometry);
            let src = (2, points);
            let offsets = (3, &self.bins.offsets);
            let ids = (4, &self.bins.ids);
            let config = (5, &cfg);
            let edges = (6, links);
            let phase = (7, &self.phase);
            let rows = (8, &self.rows);
            let status = (9, &self.status);
            self.decode.dispatch(d, e, self.n, &[src, config, phase, status]);
            self.prepare.dispatch(
                d,
                e,
                self.n,
                &[geometry, src, offsets, ids, config, edges, phase, rows, status, (10, heat)],
            );
            let update = self.update.bind(d, &[config, phase, rows, status]);
            let relax =
                self.relax.bind(d, &[geometry, src, offsets, ids, config, edges, phase, rows, status]);
            let check = self.check.bind(d, &[status]);
            {
                let mut pass = e.begin_compute_pass(&Default::default());
                for _ in 0..12 {
                    self.update.run(&mut pass, &update, self.n);
                    self.relax.run(&mut pass, &relax, self.n);
                    self.check.run(&mut pass, &check, 1);
                }
            }
            self.finish.dispatch(d, e, 1, &[status]);
            if stage == 0 {
                self.forces.dispatch(
                    d,
                    e,
                    self.n,
                    &[
                        geometry,
                        src,
                        offsets,
                        ids,
                        config,
                        edges,
                        phase,
                        rows,
                        status,
                        (11, &self.next_links),
                    ],
                );
                self.advance.dispatch(
                    d,
                    e,
                    self.n,
                    &[geometry, src, config, rows, status, (12, &self.trial)],
                );
            } else {
                self.commit.dispatch(
                    d,
                    e,
                    self.n,
                    &[src, config, edges, phase, rows, status, (12, &self.points), (13, &self.links)],
                );
            }
        }
    }

    pub fn state(&self) -> &Buffer {
        &self.points
    }

    pub fn points(&self, d: &Device, q: &Queue) -> Vec<Point> {
        download(d, q, &self.points, self.n as usize)
    }

    pub fn links(&self, d: &Device, q: &Queue) -> Vec<Link> {
        download(d, q, &self.links, (self.n * self.params.config[0]) as usize)
    }

    /// Optional blocking diagnostic for a committed trial. The shader
    /// computes the energy terms per particle. Sum in double precision here.
    pub fn balance(&self, d: &Device, q: &Queue) -> Option<Balance> {
        if !self.report(d, q).accepted() {
            return None;
        }
        let mut b = Balance::default();
        let mass = f64::from(self.params.material[1]);
        for row in download::<[f32; 20]>(d, q, &self.rows, self.n as usize) {
            let r = row.map(f64::from);
            b.kinetic_change += r[12] - r[8];
            b.potential_change += r[13] - r[9];
            b.thermal_change += mass * (r[14] - r[10]);
            b.external_heat += r[11];
            b.external_work += r[15];
            b.phase_work += r[16] + r[17];
            b.fracture_work += r[18];
            b.viscous_heat += r[19];
        }
        b.fracture_heat = b.fracture_work * f64::from(self.params.step[1]);
        b.residual =
            b.kinetic_change + b.potential_change + b.thermal_change - b.external_heat - b.external_work
                + b.fracture_work
                - b.fracture_heat;
        Some(b)
    }

    pub fn report(&self, d: &Device, q: &Queue) -> Report {
        let r = download::<u32>(d, q, &self.status, 5);
        Report {
            failure: r[0],
            broken: r[3],
            formed: r[4],
        }
    }
}
