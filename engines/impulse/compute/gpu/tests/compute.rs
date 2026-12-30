use athena_impulse::linear::{Operator, Poisson3};
use impulse_fields::compute::{Dot, Scan, download, headless, upload};
use impulse_fields::particles::{Particle, ParticlePool, Step};
use impulse_fields::sort::RadixSort;
use impulse_fields::sparse::{GpuCsr, GpuOperator, GpuPoisson3};
use wgpu::{Device, Queue};

fn gpu() -> &'static (Device, Queue) {
    static CONTEXT: std::sync::OnceLock<(Device, Queue)> = std::sync::OnceLock::new();
    CONTEXT.get_or_init(|| {
        let (device, queue, info) = pollster::block_on(headless()).unwrap();
        eprintln!("adapter {} {:?}", info.name, info.backend);
        (device, queue)
    })
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn hierarchical_scan_and_dot_match_reference() {
    let (d, q) = gpu();
    for n in [1, 255, 256, 257, 65539] {
        let scan = Scan::new(d, n);
        let data: Vec<_> = (0..n).map(|i| {
            i % 11
        }).collect();
        let src = upload(d, &data);
        let dst = upload(d, &vec![0u32; n as usize]);
        let a = upload(d, &vec![2.0f32; n as usize]);
        let b = upload(d, &vec![0.5f32; n as usize]);
        let scalar = upload(d, &[0.0f32]);
        let mut encoder = d.create_command_encoder(&Default::default());
        scan.encode(d, &mut encoder, &src, &dst);
        Dot::new(d, n).encode(d, &mut encoder, &a, &b, &scalar);
        q.submit([encoder.finish()]);
        let mut expected = 0;
        for (prefix, value) in download::<u32>(d, q, &dst, n as usize).into_iter().zip(data) {
            assert_eq!(prefix, expected);
            expected += value;
        }
        assert_eq!(download::<f32>(d, q, &scalar, 1), [n as f32]);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn stable_sort_preserves_equal_keys_and_high_bits() {
    let (d, q) = gpu();
    let mut pairs: Vec<[u32; 2]> =
        (0..1027u32).map(|i| {
            [(i % 19).wrapping_mul(0x9e3779b9), i]
        }).collect();
    let data = upload(d, &pairs);
    let sort = RadixSort::new(d, pairs.len() as u32);
    let mut encoder = d.create_command_encoder(&Default::default());
    sort.encode(d, &mut encoder, &data);
    q.submit([encoder.finish()]);
    pairs.sort_by_key(|p| {
        p[0]
    });
    assert_eq!(download::<[u32; 2]>(d, q, &data, pairs.len()), pairs);
}

fn particle(x: f32) -> Particle {
    Particle {
        position: [x, 0.0, 0.1],
        velocity: [0.0, 0.0, -1.0],
        radius: 0.1,
        lifetime: 1.0,
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn emission_compaction_reuse_and_morton_order() {
    let (d, q) = gpu();
    let pool = ParticlePool::new(d, 5);
    let mut encoder = d.create_command_encoder(&Default::default());
    let mut expired = particle(3.0);
    expired.lifetime = 0.001;
    let step = Step {
        dt: 0.1,
        acceleration: [0.0; 3],
        ..Step::default()
    };
    pool.emit(
        d,
        &mut encoder,
        &[particle(2.0), expired, particle(1.0), expired, expired, particle(6.0)],
    );
    pool.step(d, &mut encoder, step);
    pool.emit(d, &mut encoder, &[particle(0.0)]);
    let pairs = upload(d, &[[0u32; 2]; 5]);
    RadixSort::new(d, 5).spatial_index(d, &mut encoder, &pool, [0.0; 3], 1.0, &pairs);
    q.submit([encoder.finish()]);
    assert_eq!(download::<u32>(d, q, pool.indirect(), 4), [6, 3, 0, 0]);
    let data = download::<Particle>(d, q, pool.state(), 3);
    assert_eq!(data[0].position, [2.0, 0.0, 0.1]);
    assert_eq!(data[0].velocity, [0.0, 0.0, 0.35]);
    assert_eq!(data[1].position[0], 1.0);
    assert_eq!(data[2], particle(0.0));
    assert_eq!(
        download::<[u32; 2]>(d, q, &pairs, 5),
        [[0, 2], [1, 1], [8, 0], [u32::MAX, 3], [u32::MAX, 4]]
    );
    let mut encoder = d.create_command_encoder(&Default::default());
    pool.step(
        d,
        &mut encoder,
        Step {
            dt: 2.0,
            ..step
        },
    );
    q.submit([encoder.finish()]);
    assert_eq!(download::<u32>(d, q, pool.indirect(), 4)[1], 0);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn csr_and_stencil_match_cpu() {
    let (d, q) = gpu();
    let mut encoder = d.create_command_encoder(&Default::default());
    let csr = GpuCsr::new(d, &[0, 2, 2, 3], &[0, 2, 1], &[2.0, -1.0, 4.0]);
    let out = upload(d, &[0.0f32; 3]);
    csr.apply(d, &mut encoder, &upload(d, &[2.0f32, 3.0, 1.0]), &out);
    let op = GpuPoisson3::new(d, 15);
    let v: Vec<_> = (0..op.dimension()).map(|i| {
        (i % 17) as f32
    }).collect();
    let y = upload(d, &vec![0f32; v.len()]);
    op.apply(d, &mut encoder, &upload(d, &v), &y);
    q.submit([encoder.finish()]);
    assert_eq!(download::<f32>(d, q, &out, 3), [3.0, 0.0, 12.0]);
    let mut expected = vec![0.0; v.len()];
    let x: Vec<_> = v.iter().map(|&a| {
        f64::from(a)
    }).collect();
    Poisson3::new(15).unwrap().apply(&x, &mut expected);
    for (a, b) in download::<f32>(d, q, &y, v.len()).into_iter().zip(expected) {
        assert_eq!(f64::from(a), b);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn gpu_v_cycle_and_mgpcg_match_double_precision_reference() {
    use athena_impulse::linear::{Multigrid, Preconditioner, Tolerance, pcg};
    use impulse_fields::multigrid::GpuMultigrid;
    use impulse_fields::pcg::{GpuPcg, System};
    let (d, q) = gpu();
    let op = GpuPoisson3::new(d, 31);
    let mg = GpuMultigrid::new(d, 31);
    let solver = GpuPcg::new(d, op.dimension());
    let n = op.dimension() as usize;
    let rhs: Vec<_> = (0..n).map(|i| {
        1.0 + ((i * 31) % 97) as f32 / 97.0
    }).collect();
    let b = upload(d, &rhs);
    let x = upload(d, &vec![0.0f32; n]);
    let one = upload(d, &vec![0.0f32; n]);
    let mut e = d.create_command_encoder(&Default::default());
    mg.apply(d, &mut e, &b, &one);
    solver.encode(
        d,
        &mut e,
        System {
            operator: &op,
            inverse: Some(&mg),
            rhs: &b,
            solution: &x,
        },
        15,
        1e-4,
        1e-7,
    );
    q.submit([e.finish()]);
    let report = solver.report(d, q);
    eprintln!("GPU MGPCG {report:?}");
    assert!(report.converged && report.iterations < 15);
    let cpu = Poisson3::new(31).unwrap();
    let mut hierarchy = Multigrid::new(cpu).unwrap();
    let mut reference = vec![0.0; n];
    let rhs64: Vec<_> = rhs.into_iter().map(f64::from).collect();
    hierarchy.apply_inverse(&rhs64, &mut reference);
    for (a, b) in download::<f32>(d, q, &one, n).into_iter().zip(&reference) {
        assert!((f64::from(a) - b).abs() < 3e-7);
    }
    let r = pcg(&cpu, &mut hierarchy, &rhs64, &mut reference, Tolerance::default()).unwrap();
    assert!(r.converged);
    let mut max_err = 0.0f64;
    for (a, b) in download::<f32>(d, q, &x, n).into_iter().zip(&reference) {
        assert!(a.is_finite());
        max_err = max_err.max((f64::from(a) - b).abs());
    }
    eprintln!("peak solution error {max_err:e}");
    assert!(max_err < 2e-5);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn gpu_cg_handles_warm_start_and_indefinite_breakdown() {
    use impulse_fields::pcg::{GpuPcg, System};
    let (d, q) = gpu();
    let solver = GpuPcg::new(d, 2);
    let x = upload(d, &[0.0f32; 2]);
    let b = upload(d, &[1.0f32, 2.0]);
    for (diag, expected) in [(2.0, 2), (2.0, 0), (-4.0, 0)] {
        let a = GpuCsr::new(d, &[0, 1, 2], &[0, 1], &[diag, 1.0]);
        let mut e = d.create_command_encoder(&Default::default());
        solver.encode(
            d,
            &mut e,
            System {
                operator: &a,
                inverse: None,
                rhs: &b,
                solution: &x,
            },
            4,
            1e-5,
            1e-7,
        );
        q.submit([e.finish()]);
        let r = solver.report(d, q);
        assert_eq!(r.iterations, expected);
        assert_eq!(r.breakdown, diag < 0.0);
        assert_eq!(r.converged, diag > 0.0);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn compressed_wcsph_matches_cpu_near_walls() {
    use athena_impulse::{
        DVec3, GRAVITY,
        fluid::{Pressure, Sph, Tank},
    };
    use impulse_fields::sph::{Liquid, Wcsph};
    let (d, q) = gpu();
    let tank = Tank::new(DVec3::ZERO, DVec3::splat(1.0));
    let mut cpu = Sph::new(
        tank,
        0.1,
        1000.0,
        Pressure::WeaklyCompressible {
            sound_speed: 8.0,
        },
    );
    cpu.particles = Tank::new(DVec3::ZERO, DVec3::splat(0.7)).block(0.1);
    cpu.viscosity = 0.001;
    let mut batch = Vec::new();
    for p in &mut cpu.particles {
        p.position = DVec3::splat(0.05).lerp(p.position, 0.97);
        p.velocity.x = 0.1 * p.position.y;
        batch.push(Particle {
            position: p.position.as_vec3().to_array(),
            velocity: p.velocity.as_vec3().to_array(),
            radius: 0.05,
            lifetime: 1.0,
        });
    }
    let pool = ParticlePool::new(d, 400);
    let solver = Wcsph::new(
        d,
        &pool,
        Liquid {
            origin: [0.0; 3],
            cells: [10; 3],
            spacing: 0.1,
            sound_speed: 8.0,
            viscosity: 0.001,
        },
    );
    let mut e = d.create_command_encoder(&Default::default());
    pool.emit(d, &mut e, &batch);
    for _ in 0..4 {
        cpu.step(0.0005, GRAVITY);
        solver.step(d, &mut e, &pool, 0.0005, [0.0, 0.0, -9.81]);
    }
    q.submit([e.finish()]);
    let mut speed_error = 0.0f64;
    let mut position_error = 0.0f64;
    for (p, reference) in download::<Particle>(d, q, pool.state(), batch.len()).iter().zip(cpu.particles)
    {
        let position = DVec3::from_array(p.position.map(f64::from));
        let velocity = DVec3::from_array(p.velocity.map(f64::from));
        assert!(position.is_finite() && velocity.is_finite());
        position_error = position_error.max(position.distance(reference.position));
        speed_error = speed_error.max(velocity.distance(reference.velocity));
    }
    eprintln!("WCSPH peak position error {position_error:e}, velocity error {speed_error:e}");
    assert!(position_error < 2e-6 && speed_error < 2e-5);
}

fn emit(d: &Device, q: &Queue, particles: &[Particle]) -> ParticlePool {
    let pool = ParticlePool::new(d, particles.len() as u32 + 11);
    let mut encoder = d.create_command_encoder(&Default::default());
    pool.emit(d, &mut encoder, particles);
    q.submit([encoder.finish()]);
    pool
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn dfsph_matches_projection_limits_and_rejects_without_commit() {
    use athena_impulse::{
        DVec3,
        fluid::{Pressure, Sph, Tank},
    };
    use impulse_fields::sph::{Dfsph, Liquid};
    let (d, q) = gpu();
    for tolerance in [0.001, 0.00001] {
        let tank = Tank::new(DVec3::ZERO, DVec3::splat(1.4));
        let mut cpu = Sph::new(
            tank,
            0.1,
            1000.0,
            Pressure::Dfsph {
                iterations: 60,
                tolerance,
            },
        );
        cpu.particles = Tank::new(DVec3::splat(0.3), DVec3::splat(1.1)).block(0.1);
        let mut batch = Vec::new();
        for p in &mut cpu.particles {
            p.velocity = (DVec3::splat(0.7) - p.position) * 2.0;
            batch.push(Particle {
                position: p.position.as_vec3().to_array(),
                velocity: p.velocity.as_vec3().to_array(),
                radius: 0.05,
                lifetime: 2.0,
            });
        }
        let pool = emit(d, q, &batch);
        let liquid = Liquid {
            origin: [0.0; 3],
            cells: [14; 3],
            spacing: 0.1,
            sound_speed: 0.0,
            viscosity: cpu.viscosity as f32,
        };
        let solver = Dfsph::new(d, &pool, liquid, 60, tolerance as f32);
        let mut e = d.create_command_encoder(&Default::default());
        solver.step(d, &mut e, &pool, 0.003, [0.0; 3]);
        q.submit([e.finish()]);
        let r = solver.report(d, q);
        let reference = cpu.step(0.003, DVec3::ZERO);
        eprintln!("DFSPH {r:?}, reference {reference:?}");
        assert_eq!(r.accepted(), reference.density_converged && reference.divergence_converged);
        assert_eq!(r.accepted(), tolerance > 0.0001);
        assert!(r.density.initial > 0.01 && r.density.residual < tolerance as f32);
        assert!(r.divergence.initial > r.divergence.residual);
        let computed = download::<Particle>(d, q, pool.state(), batch.len());
        if !r.accepted() {
            assert_eq!(batch, computed);
            assert_eq!(r.divergence.iterations, 60);
            continue;
        }
        let mut momentum = DVec3::ZERO;
        let mut dx = 0.0_f64;
        let mut dv = 0.0_f64;
        for (m, p) in computed.iter().zip(cpu.particles) {
            let v = DVec3::from_array(m.velocity.map(f64::from));
            momentum += v;
            dx = dx.max(p.position.distance(DVec3::from_array(m.position.map(f64::from))));
            dv = dv.max(p.velocity.distance(v));
            assert_eq!(m.lifetime, 2.0);
        }
        eprintln!("peak dx={dx:e} dv={dv:e} net={momentum:?}");
        assert!(dx < 1e-5 && dv < 0.001 && momentum.length() < 0.001);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn masked_mac_matches_cpu_flip_and_apic() {
    use athena_impulse::{
        DVec3,
        fluid::{Flip, Tank, Transfer},
    };
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    for (method, transfer) in [
        (Method::Apic, Transfer::Apic),
        (Method::Flip(0.92), Transfer::Flip(0.92)),
        (Method::Pic, Transfer::Pic),
    ] {
        let mut cpu =
            Flip::new(Tank::new(DVec3::ZERO, DVec3::new(0.8, 0.6, 0.9)), 0.1, 1000.0, transfer);
        let mut batch = Vec::new();
        cpu.particles = Tank::new(DVec3::ZERO, DVec3::new(0.5, 0.6, 0.4)).block(0.05);
        for p in &mut cpu.particles {
            p.velocity = DVec3::new(1.2 * p.position.z, -0.2 * p.position.x, 0.1 * p.position.y);
            batch.push(Particle {
                position: p.position.as_vec3().to_array(),
                velocity: p.velocity.as_vec3().to_array(),
                lifetime: 1.0,
                radius: 0.025,
            });
        }
        let domain = Domain {
            origin: [0.0; 3],
            cells: [8, 6, 9],
            spacing: 0.1,
        };
        let mut grid = Grid::new(d, emit(d, q, &batch), domain, method);
        grid.pressure.iterations = 0;
        let mut e = d.create_command_encoder(&Default::default());
        grid.step(d, &mut e, 0.002, [0.0, 0.0, -9.81]);
        q.submit([e.finish()]);
        assert_eq!(grid.report(d, q).failure, 16);
        assert_eq!(download::<Particle>(d, q, grid.pool().state(), batch.len()), batch);
        grid.pressure.iterations = 64;
        for _ in 0..4 {
            let mut e = d.create_command_encoder(&Default::default());
            grid.step(d, &mut e, 0.002, [0.0, 0.0, -9.81]);
            q.submit([e.finish()]);
            let gpu = grid.report(d, q);
            eprintln!("{method:?} {gpu:?}");
            assert!(gpu.accepted() && gpu.divergence_after < 0.001);
            let reference = cpu.step(0.002).unwrap();
            assert_eq!(gpu.active as usize, reference.projection.liquid_cells);
        }
        let mut dx = 0.0_f64;
        let mut dv = 0.0_f64;
        for (p, m) in
            download::<Particle>(d, q, grid.pool().state(), batch.len()).iter().zip(cpu.particles)
        {
            dx = dx.max(m.position.distance(DVec3::from_array(p.position.map(f64::from))));
            dv = dv.max(m.velocity.distance(DVec3::from_array(p.velocity.map(f64::from))));
        }
        eprintln!("{method:?} dx={dx:e} dv={dv:e}");
        assert!(dx < 1e-5 && dv < 0.001);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn rubber_transfer_matches_cpu_deformation_and_mass() {
    use athena_impulse::{DVec3, mpm};
    use impulse_fields::grid::{Domain, Grid, Method, Rubber};
    let (d, q) = gpu();
    let material = mpm::Material {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        law: mpm::Law::Rubber,
    };
    let mut cpu = mpm::Solver::new(0.05).unwrap();
    let mut points = Vec::new();
    let mut batch = Vec::new();
    for i in 0..512 {
        let x = DVec3::new((i % 8) as f64, ((i / 8) % 8) as f64, (i / 64) as f64) * 0.025 - 0.0875;
        let v = DVec3::new(-x.x * 2.5, x.z, x.y);
        points.push(mpm::Point::new(x, v, 0.025_f64.powi(3), material).unwrap());
        batch.push(Particle {
            position: x.as_vec3().to_array(),
            velocity: v.as_vec3().to_array(),
            lifetime: 1.0,
            radius: 0.0125,
        });
    }
    let domain = Domain {
        origin: [-0.4; 3],
        cells: [16; 3],
        spacing: 0.05,
    };
    let rubber = Rubber {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        rest_volume: 0.025_f32.powi(3),
        floor: None,
    };
    let g = Grid::new(d, emit(d, q, &batch), domain, Method::MlsMpm(rubber));
    let mut e = d.create_command_encoder(&Default::default());
    g.step(d, &mut e, 0.1, [0.0; 3]);
    q.submit([e.finish()]);
    assert_ne!(g.report(d, q).failure & 2, 0);
    assert_eq!(download::<Particle>(d, q, g.pool().state(), batch.len()), batch);
    for _ in 0..16 {
        let mut e = d.create_command_encoder(&Default::default());
        g.step(d, &mut e, 0.0005, [0.0, 0.0, -9.81]);
        q.submit([e.finish()]);
        assert!(g.report(d, q).accepted());
        cpu.step(&mut points, 0.0005, athena_impulse::GRAVITY, None).unwrap();
    }
    let grid = download::<[f32; 4]>(d, q, g.nodes(), 17 * 17 * 17);
    let mass = grid.iter().map(|v| {
        f64::from(v[3])
    }).sum::<f64>();
    let mut dx = 0.0_f64;
    let mut dv = 0.0_f64;
    for (p, m) in download::<Particle>(d, q, g.pool().state(), batch.len()).iter().zip(points) {
        dx = dx.max(m.position.distance(DVec3::from_array(p.position.map(f64::from))));
        dv = dv.max(m.velocity.distance(DVec3::from_array(p.velocity.map(f64::from))));
    }
    eprintln!("rubber dx={dx:e} dv={dv:e} mass={mass}");
    assert!((mass - 8.0).abs() < 1e-5 && dx < 1e-5 && dv < 0.001);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn closed_mac_balances_gravity() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let batch: Vec<_> = (0..216)
        .map(|i| {
            let position = [i % 6, (i / 6) % 6, i / 36].map(|n| {
                (n as f32 + 0.5) * 0.1
            });
            Particle {
                position,
                velocity: [0.0; 3],
                radius: 0.025,
                lifetime: 1.0,
            }
        })
        .collect();
    let domain = Domain {
        origin: [0.0; 3],
        cells: [6; 3],
        spacing: 0.1,
    };
    let mut grid = Grid::new(d, emit(d, q, &batch), domain, Method::Apic);
    grid.pressure.multigrid = true;
    grid.pressure.iterations = 128;
    let mut e = d.create_command_encoder(&Default::default());
    grid.step(d, &mut e, 0.002, [0.0, 0.0, -9.81]);
    q.submit([e.finish()]);
    let r = grid.report(d, q);
    eprintln!("sealed tank {r:?}");
    assert!(r.accepted());
    assert_eq!(r.active, 216);
    assert!(r.divergence_before > 0.19 && r.divergence_after < 1e-4);
    for particle in download::<Particle>(d, q, grid.pool().state(), batch.len()) {
        assert!(particle.velocity.iter().all(|x| { x.abs() < 1e-5 }));
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn dfsph_resting_corner_matches_cpu() {
    use athena_impulse::{
        DVec3, GRAVITY,
        fluid::{Pressure, Sph, Tank},
    };
    use impulse_fields::sph::{Dfsph, Liquid};
    let (d, q) = gpu();
    let tank = Tank::new(DVec3::ZERO, DVec3::ONE);
    let mut cpu = Sph::new(
        tank,
        0.1,
        1000.0,
        Pressure::Dfsph {
            iterations: 60,
            tolerance: 0.001,
        },
    );
    cpu.particles = Tank::new(DVec3::ZERO, DVec3::splat(0.7)).block(0.1);
    let batch: Vec<_> = cpu
        .particles
        .iter()
        .map(|p| Particle {
            position: p.position.as_vec3().to_array(),
            velocity: [0.0; 3],
            radius: 0.05,
            lifetime: 1.0,
        })
        .collect();
    let pool = emit(d, q, &batch);
    let solver = Dfsph::new(
        d,
        &pool,
        Liquid {
            origin: [0.0; 3],
            cells: [10; 3],
            spacing: 0.1,
            sound_speed: 0.0,
            viscosity: cpu.viscosity as f32,
        },
        60,
        0.001,
    );
    for _ in 0..12 {
        let mut e = d.create_command_encoder(&Default::default());
        solver.step(d, &mut e, &pool, 0.001, [0.0, 0.0, -9.81]);
        q.submit([e.finish()]);
        let r = solver.report(d, q);
        let cpu_result = cpu.step(0.001, GRAVITY);
        assert!(cpu_result.density_converged && cpu_result.divergence_converged && r.accepted());
    }
    let mut dx = 0.0_f64;
    let mut dv = 0.0_f64;
    for (p, m) in download::<Particle>(d, q, pool.state(), batch.len()).iter().zip(cpu.particles) {
        assert!(p.position[2] >= 0.05);
        dx = dx.max(m.position.distance(DVec3::from_array(p.position.map(f64::from))));
        dv = dv.max(m.velocity.distance(DVec3::from_array(p.velocity.map(f64::from))));
    }
    eprintln!("DFSPH corner dx={dx:e} dv={dv:e}");
    assert!(dx < 1e-5 && dv < 0.001);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn outside_marker_rejects_entire_batch() {
    use impulse_fields::grid::{Domain, Grid, Method};
    use impulse_fields::sph::{Dfsph, Liquid};
    let (d, q) = gpu();
    let mut batch = [Particle {
        position: [0.4; 3],
        velocity: [0.0; 3],
        radius: 0.05,
        lifetime: 1.0,
    }; 2];
    batch[1].position[2] = -0.1;
    let pool = emit(d, q, &batch);
    let liquid = Liquid {
        origin: [0.0; 3],
        cells: [10; 3],
        spacing: 0.1,
        sound_speed: 0.0,
        viscosity: 0.0,
    };
    let solver = Dfsph::new(d, &pool, liquid, 10, 0.001);
    let mut e = d.create_command_encoder(&Default::default());
    solver.step(d, &mut e, &pool, 0.001, [0.0, 0.0, -9.81]);
    q.submit([e.finish()]);
    let r = solver.report(d, q);
    assert!(r.density.invalid() && !r.accepted());
    assert_eq!(download::<Particle>(d, q, pool.state(), 2), batch);
    let grid = Grid::new(
        d,
        pool,
        Domain {
            origin: [0.0; 3],
            cells: [10; 3],
            spacing: 0.1,
        },
        Method::Apic,
    );
    let mut e = d.create_command_encoder(&Default::default());
    grid.step(d, &mut e, 0.001, [0.0, 0.0, -9.81]);
    q.submit([e.finish()]);
    assert_ne!(grid.report(d, q).failure & 1, 0);
    assert_eq!(download::<Particle>(d, q, grid.pool().state(), 2), batch);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn dense_bin_preserves_mass_and_applies_floor_friction() {
    use impulse_fields::grid::{Domain, Floor, Grid, Method, Rubber};
    let (d, q) = gpu();
    // Deliberately exceed two thread blocks in a single bin.
    let batch = [Particle {
        position: [0.0; 3],
        velocity: [1.0, 0.0, -1.0],
        radius: 0.001,
        lifetime: 1.0,
    }; 513];
    let domain = Domain {
        origin: [-0.5; 3],
        cells: [8; 3],
        spacing: 0.125,
    };
    let material = Rubber {
        young: 24000.0,
        poisson: 0.2,
        density: 1000.0,
        rest_volume: 0.000125,
        floor: Some(Floor {
            height: 0.0,
            friction: 0.4,
        }),
    };
    let grid = Grid::new(d, emit(d, q, &batch), domain, Method::MlsMpm(material));
    let mut e = d.create_command_encoder(&Default::default());
    grid.step(d, &mut e, 0.001, [0.0; 3]);
    q.submit([e.finish()]);
    let report = grid.report(d, q);
    assert!(report.accepted());
    assert_eq!(report.active, 27);
    let nodes = download::<[f32; 4]>(d, q, grid.nodes(), 9 * 9 * 9);
    let mass = nodes.iter().map(|v| {
        f64::from(v[3])
    }).sum::<f64>();
    assert!((mass - 64.125).abs() < 1e-4);
    // At the floor 7/8 of the quadratic weight sees the contact impulse.
    for particle in download::<Particle>(d, q, grid.pool().state(), batch.len()) {
        assert!((particle.velocity[0] - 0.65).abs() < 1e-5);
        assert_eq!(particle.position[2], 0.0);
        assert_eq!(particle.velocity[2], 0.0);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn plastic_return_matches_cpu_under_compression_and_shear() {
    use athena_impulse::{DVec3, mpm};
    use impulse_fields::grid::{Domain, Grid, Material, Method, Plasticity};
    let (d, q) = gpu();
    let domain = Domain {
        origin: [-0.5; 3],
        cells: [16; 3],
        spacing: 0.0625,
    };
    let material = Material {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        rest_volume: 0.03125_f32.powi(3),
        floor: None,
    };
    let cases = [
        (
            Plasticity::Snow {
                compression: 0.01,
                tension: 0.004,
                hardening: 7.0,
            },
            mpm::Law::Snow {
                compression: 0.01,
                tension: 0.004,
                hardening: 7.0,
            },
        ),
        (
            Plasticity::Sand {
                friction_angle: 0.34,
            },
            mpm::Law::Sand {
                friction_angle: 0.34,
            },
        ),
        (
            Plasticity::Clay {
                yield_stress: 110.0,
            },
            mpm::Law::Clay {
                yield_stress: 110.0,
            },
        ),
    ];
    for (model, law) in cases {
        let cpu_material = mpm::Material {
            young: 24000.0,
            density: 1000.0,
            poisson: 0.2,
            law,
        };
        let mut cpu = mpm::Solver::new(0.0625).unwrap();
        let mut markers = Vec::new();
        let mut batch = Vec::new();
        for i in 0..512 {
            let x = (DVec3::new((i % 8) as f64, ((i / 8) % 8) as f64, (i / 64) as f64) - 3.5) * 0.03125;
            let v = DVec3::new(-4.0 * x.x + 6.0 * x.z, 1.5 * x.y, -x.z);
            markers.push(mpm::Point::new(x, v, 0.03125_f64.powi(3), cpu_material).unwrap());
            batch.push(Particle {
                position: x.as_vec3().to_array(),
                velocity: v.as_vec3().to_array(),
                lifetime: 1.0,
                radius: 0.015625,
            });
        }
        let g = Grid::new(d, emit(d, q, &batch), domain, Method::Plastic(material, model));
        let mut yielded = 0;
        for _ in 0..12 {
            let mut e = d.create_command_encoder(&Default::default());
            g.step(d, &mut e, 0.001, [0.0; 3]);
            q.submit([e.finish()]);
            let r = g.report(d, q);
            assert!(r.accepted(), "{model:?} {r:?}");
            yielded += r.yielded;
            cpu.step(&mut markers, 0.001, DVec3::ZERO, None).unwrap();
        }
        let volumes = g.plastic_volumes(d, q, batch.len());
        let mut dj = 0.0_f64;
        let mut dv = 0.0_f64;
        for (i, p) in download::<Particle>(d, q, g.pool().state(), batch.len()).iter().enumerate() {
            dj = dj.max((f64::from(volumes[i]) - markers[i].state().plastic_j).abs());
            dv = dv.max(markers[i].velocity.distance(DVec3::from_array(p.velocity.map(f64::from))));
        }
        eprintln!("{model:?} yielded {yielded} dj={dj:e} dv={dv:e}");
        assert!(yielded > 0 && dj < 1e-4 && dv < 1e-3);
        let mut e = d.create_command_encoder(&Default::default());
        g.step(d, &mut e, 0.1, [0.0; 3]);
        q.submit([e.finish()]);
        assert!(!g.report(d, q).accepted());
        assert_eq!(volumes, g.plastic_volumes(d, q, batch.len()));
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn multigrid_tracks_changing_free_surface() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let domain = Domain {
        origin: [0.0; 3],
        cells: [19, 13, 15],
        spacing: 0.05,
    };
    let mut batch = Vec::new();
    for z in 0..18 {
        for y in 0..20 {
            for x in 0..24 {
                let p = [x, y, z].map(|a| {
                    (a as f32 + 0.5) * 0.025
                });
                batch.push(Particle {
                    position: p,
                    velocity: [0.2 + 1.8 * p[2], -0.4 * p[1], 0.4 * p[0]],
                    radius: 0.0125,
                    lifetime: 1.0,
                });
            }
        }
    }
    let mut mg = Grid::new(d, emit(d, q, &batch), domain, Method::Apic);
    let mut diag = Grid::new(d, emit(d, q, &batch), domain, Method::Apic);
    mg.pressure.multigrid = true;
    mg.pressure.iterations = 96;
    diag.pressure.iterations = 96;
    diag.pressure.multigrid = false;
    let mut active = std::collections::BTreeSet::new();
    let mut it = [0; 2];
    for _ in 0..7 {
        let mut e = d.create_command_encoder(&Default::default());
        for grid in [&mg, &diag] {
            grid.step(d, &mut e, 0.006, [0.0, 0.0, -9.81]);
        }
        q.submit([e.finish()]);
        let a = mg.report(d, q);
        let b = diag.report(d, q);
        assert!(a.accepted() && b.accepted(), "{a:?} {b:?}");
        assert_eq!(a.active, b.active);
        active.insert(a.active);
        assert!(a.divergence_after < 0.002);
        it[0] += a.pressure.unwrap().iterations;
        it[1] += b.pressure.unwrap().iterations;
    }
    let a = download::<Particle>(d, q, mg.pool().state(), batch.len());
    let b = download::<Particle>(d, q, diag.pool().state(), batch.len());
    let mut peak = 0.0_f32;
    for (p, m) in a.iter().zip(b) {
        for k in 0..3 {
            peak = peak.max((p.velocity[k] - m.velocity[k]).abs());
        }
    }
    eprintln!("changing mask {active:?} iterations MG vs Jacobi {it:?}, peak dv {peak:e}");
    assert!(active.len() > 1 && it[0] < it[1] && peak < 1e-3);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn sphere_reaction_matches_cpu_and_rolls_back() {
    use athena_impulse::{
        DVec3, RigidBody, Settings, World,
        fluid::{Marker, Pressure, Sph, Tank},
    };
    use impulse_fields::sph::{Dfsph, Liquid, Sphere};
    let (d, q) = gpu();
    let mut w = World::new(Settings {
        dt: 0.001,
        floor: None,
        ..Settings::default()
    });
    w.gravity = DVec3::ZERO;
    let center = DVec3::splat(0.5);
    let id = w.add(RigidBody::new(center, 0.1, 2.0));
    let mut cpu = Sph::new(Tank::new(DVec3::ZERO, DVec3::ONE), 0.05, 1000.0, Pressure::default());
    cpu.particles.push(Marker::new(center - DVec3::X * 0.125, DVec3::X));
    cpu.step_with_balls(&mut w, &[id]);
    w.step();
    let liquid = Liquid {
        origin: [0.0; 3],
        cells: [20; 3],
        spacing: 0.05,
        sound_speed: 0.0,
        viscosity: 1e-6,
    };
    let batch = [Particle {
        position: [0.375, 0.5, 0.5],
        velocity: [1.0, 0.0, 0.0],
        radius: 0.025,
        lifetime: 1.0,
    }];
    let mut bodies = [
        Sphere {
            center: [0.5; 3],
            radius: 0.1,
            velocity: [0.0; 3],
            inverse_mass: 0.5,
        },
        Sphere {
            center: [0.8; 3],
            radius: 0.1,
            velocity: [0.0; 3],
            inverse_mass: 0.5,
        },
    ];
    for reject in [false, true] {
        if reject {
            bodies[1].velocity[0] = 120.0;
        }
        let pool = emit(d, q, &batch);
        let s = Dfsph::new(d, &pool, liquid, 30, 0.001).with_spheres(d, 1000.0, &bodies);
        let mut e = d.create_command_encoder(&Default::default());
        s.step(d, &mut e, &pool, 0.001, [0.0; 3]);
        q.submit([e.finish()]);
        let r = s.report(d, q);
        let result = s.spheres(d, q);
        let p = download::<Particle>(d, q, pool.state(), 1);
        if reject {
            assert_ne!(r.invalid_solid, 0);
            assert!(!r.accepted());
            assert_eq!(p, batch);
            assert_eq!(result, bodies);
        } else {
            assert!(r.accepted(), "{r:?}");
            assert_eq!(result[1], bodies[1]);
            let v = result[0].velocity[0];
            assert!(v > 0.0 && (f64::from(v) - w.bodies()[id].velocity.x).abs() < 1e-6);
            assert!((2.0 * v + 0.125 * p[0].velocity[0] - 0.125).abs() < 1e-6);
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn adaptive_limits_retries_and_partial_time() {
    use impulse_fields::{
        adaptive::{Adaptive, Stop},
        grid::{Domain, Grid, Method, Rubber},
        sph::{Dfsph, Liquid, Sphere},
    };
    let (d, q) = gpu();
    let batch = [Particle {
        position: [0.5; 3],
        velocity: [2.0, 0.0, 0.0],
        radius: 0.01,
        lifetime: 1.0,
    }];
    let mut schedule = Adaptive::new(d, 0.00025, 0.02);
    let material = Rubber {
        young: 24000.0,
        density: 1000.0,
        poisson: 0.2,
        rest_volume: 0.000125,
        floor: None,
    };
    let grid = Grid::new(
        d,
        emit(d, q, &batch),
        Domain {
            origin: [0.0; 3],
            cells: [20; 3],
            spacing: 0.05,
        },
        Method::MlsMpm(material),
    );
    let p = schedule.advance_grid(d, q, &grid, 0.01, [0.0; 3]).unwrap();
    assert!(p.steps >= 4 && p.largest < 0.0025 && p.elapsed == f64::from(0.01_f32));
    assert!((download::<Particle>(d, q, grid.pool().state(), 1)[0].position[0] - 0.52).abs() < 1e-5);
    let pool = emit(d, q, &batch);
    let mut l = Liquid {
        origin: [0.0; 3],
        cells: [20; 3],
        spacing: 0.05,
        sound_speed: 0.0,
        viscosity: 0.1,
    };
    let viscous = Dfsph::new(d, &pool, l, 8, 0.001);
    let p = schedule.advance_liquid(d, q, &viscous, &pool, 0.01, [0.0; 3]).unwrap();
    assert!(p.steps == 4 && p.largest <= 0.003307);
    schedule.min_dt = 0.005;
    let err = schedule.advance_liquid(d, q, &viscous, &pool, 0.01, [0.0; 3]).unwrap_err();
    assert_eq!(err.reason, Stop::StabilityLimit);
    assert_eq!(err.progress.elapsed, 0.0);
    // An oversized trial would leave the tank. A half step succeeds, then
    // the next step fails at the configured minimum without losing progress.
    schedule.min_dt = 0.001;
    l.viscosity = 0.0;
    let pool = emit(
        d,
        q,
        &[Particle {
            velocity: [0.0; 3],
            ..batch[0]
        }],
    );
    let sphere = Sphere {
        center: [0.891, 0.3, 0.3],
        radius: 0.1,
        velocity: [1.0, 0.0, 0.0],
        inverse_mass: 1.0,
    };
    let s = Dfsph::new(d, &pool, l, 8, 0.001).with_spheres(d, 1000.0, &[sphere]);
    let err = schedule.advance_liquid(d, q, &s, &pool, 0.012, [0.0; 3]).unwrap_err();
    eprintln!("partial {err:?}");
    assert_eq!(err.reason, Stop::Rejected);
    assert!(err.progress.retries > 0 && err.progress.elapsed > 0.0 && err.progress.elapsed < 0.01);
    let final_x = s.spheres(d, q)[0].center[0];
    assert!((final_x - 0.891 - err.progress.elapsed as f32).abs() < 1e-6);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn pressure_exchange_conserves_momentum_across_workgroups() {
    use impulse_fields::sph::{Dfsph, Liquid, Sphere};
    let (d, q) = gpu();
    let dx = 0.0625_f32;
    let liquid = Liquid {
        origin: [-0.5; 3],
        cells: [32; 3],
        spacing: dx,
        sound_speed: 0.0,
        viscosity: 1e-6,
    };
    let mut batch = Vec::new();
    for i in 0..4096 {
        let position = [i % 16, (i / 16) % 16, i / 256].map(|v| {
            (v as f32 + 0.5) * dx
        });
        batch.push(Particle {
            position,
            velocity: [0.0; 3],
            radius: 0.5 * dx,
            lifetime: 1.0,
        });
    }
    let body = Sphere {
        center: [0.53125, 0.53125, 1.125],
        radius: 0.125,
        velocity: [0.0, 0.0, -1.0],
        inverse_mass: 0.125,
    };
    for limit in [1, 80] {
        let pool = emit(d, q, &batch);
        let solver = Dfsph::new(d, &pool, liquid, limit, 0.001).with_spheres(d, 1000.0, &[body]);
        let mut e = d.create_command_encoder(&Default::default());
        solver.step(d, &mut e, &pool, 0.001, [0.0; 3]);
        q.submit([e.finish()]);
        let r = solver.report(d, q);
        let result = solver.spheres(d, q)[0];
        let points = download::<Particle>(d, q, pool.state(), batch.len());
        if limit == 1 {
            assert!(!r.accepted());
            assert_eq!(points, batch);
            assert_eq!(result, body);
            continue;
        }
        assert!(r.accepted() && r.density.iterations > 0 && r.divergence.iterations > 0, "{r:?}");
        assert!(result.velocity[2] > body.velocity[2]);
        for a in 0..3 {
            let change = f64::from(result.velocity[a] - body.velocity[a]) * 8.0;
            let liquid_momentum = points.iter().map(|p| {
                f64::from(p.velocity[a])
            }).sum::<f64>()
                * f64::from(1000.0 * dx.powi(3));
            assert!((liquid_momentum + change).abs() < 1e-5);
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn sphere_flux_moves_quiescent_liquid_and_preserves_solid_face_speeds() {
    use athena_impulse::{DVec3, fluid::Tank};
    use impulse_fields::grid::{Domain, Grid, Method, MovingSphere};

    let (device, queue) = gpu();
    let tank = Tank::new(DVec3::ZERO, DVec3::new(1., 1., 0.5));
    let mut markers = Vec::new();
    for marker in tank.block(0.05) {
        markers.push(Particle {
            position: marker.position.as_vec3().to_array(),
            velocity: [0.; 3],
            radius: 0.025,
            lifetime: 1.,
        });
    }
    let domain = Domain {
        origin: [0.; 3],
        spacing: 0.1,
        cells: [10; 3],
    };
    for multigrid in [true, false] {
        let mut grid = Grid::new(device, emit(device, queue, &markers), domain, Method::Apic);
        grid.pressure.multigrid = multigrid;
        let wall = MovingSphere {
            center: [0.5, 0.5, 0.624],
            radius: 0.2,
            velocity: [0., 0., -1.],
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        grid.step_with_boundary(device, &mut encoder, 0.012, [0.; 3], Some(wall));
        queue.submit([encoder.finish()]);
        let report = grid.report(device, queue);
        assert!(report.accepted(), "{report:?}");
        assert!(report.divergence_before > 1.);
        assert!(report.divergence_after < 0.001);
        let nodes = download::<[f32; 4]>(device, queue, grid.nodes(), 11 * 11 * 11);
        assert_eq!(nodes[4 + 11 * (4 + 11 * 4)][2], -1.);
        assert!(report.wall_impulse[2] > 0.);
        assert!(report.wall_impulse[0].abs() < 1e-5);
        assert!(report.wall_impulse[1].abs() < 1e-5);
        let mut upward = 0.;
        for p in download::<Particle>(device, queue, grid.pool().state(), markers.len()) {
            let x = DVec3::from_array(p.position.map(f64::from));
            assert!(x.distance(DVec3::new(0.5, 0.5, 0.612)) >= 0.19999);
            upward += p.velocity[2].max(0.);
        }
        assert!(upward > 0.);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn density_preserves_translation_and_separates_folded_labels() {
    use impulse_fields::density::Density;

    let (d, q) = gpu();
    let mut a = particle(0.08);
    a.position = [0.08, 0.08, 0.08];
    let mut b = a;
    b.position[0] = 0.10;
    let pool = emit(d, q, &[a, b]);
    for fold in [0., 0.8] {
        let mut reference = [[0.; 4]; 13];
        reference[0] = [0.18, 0.08, 0.08, 0.];
        reference[1] = [0.20 + fold, 0.08, 0.08, 0.];
        let density = Density::new(d, &reference, [0.; 3], [17; 3], 0.01, 0.02);
        let mut encoder = d.create_command_encoder(&Default::default());
        let field = density.encode(d, &mut encoder, &pool);
        q.submit([encoder.finish()]);
        let samples = download::<[f32; 4]>(d, q, field, 17 * 17 * 17);
        let center = 8 + 17 * (8 + 17 * 8);
        assert!(samples[center][3] > 0.5);
        assert!(samples[center + 2][3] > 0.5);
        assert!((samples[center][0] - 0.1).abs() < 0.0001);
        assert!((samples[center + 2][0] - 0.1 - fold).abs() < 0.0001);
        assert_eq!(samples[center - 8][3], 0.);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn surface_tension_contracts_an_elongated_drop() {
    use athena_impulse::{DVec3, fluid::Tank};
    use impulse_fields::grid::{Domain, Grid, Method};

    let (d, q) = gpu();
    let tank = Tank::new(DVec3::new(0.2, 0.4, 0.4), DVec3::new(1., 0.8, 0.8));
    let mut markers = Vec::new();
    for p in tank.block(0.05) {
        markers.push(Particle {
            position: p.position.as_vec3().to_array(),
            velocity: [0.; 3],
            radius: 0.025,
            lifetime: 1.,
        });
    }
    for (tension, volume) in [(0., None), (0.006, None), (0.006, Some(0.05_f32.powi(3)))] {
        let domain = Domain {
            origin: [0.; 3],
            spacing: 0.1,
            cells: [12; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &markers), domain, Method::Apic);
        grid.surface_tension_over_density = tension;
        grid.capillary_marker_volume = volume;
        let mut encoder = d.create_command_encoder(&Default::default());
        grid.step(d, &mut encoder, 0.01, [0.; 3]);
        q.submit([encoder.finish()]);
        let report = grid.report(d, q);
        assert!(report.accepted(), "{report:?}");
        assert!(report.divergence_after < 0.001);
        let mut stretch = 0.;
        for p in download::<Particle>(d, q, grid.pool().state(), markers.len()) {
            stretch += (p.position[0] - 0.6) * p.velocity[0];
        }
        println!("elongated drop tension {tension}, marker volume {volume:?}, axial moment {stretch}");
        if tension > 0. {
            assert!(stretch < -1e-5, "{stretch}");
        } else {
            assert_eq!(stretch, 0.);
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn thin_sheet_refines_and_coarsens_with_constrained_flux() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let mut sheet = Vec::new();
    for i in 0..4 {
        let x = (i & 1) as f32;
        let y = (i >> 1) as f32;
        sheet.push(Particle {
            position: [0.425 + x * 0.05, 0.425 + y * 0.05, 0.425],
            velocity: [y - 0.5, 0., 0.4 * x],
            radius: 0.025,
            lifetime: 1.,
        });
    }
    let domain = Domain {
        cells: [10; 3],
        spacing: 0.1,
        origin: [0.; 3],
    };
    let mut grid = Grid::new(d, emit(d, q, &sheet), domain, Method::Flip(0.94));
    let step = |grid: &Grid| {
        let mut encoder = d.create_command_encoder(&Default::default());
        grid.step(d, &mut encoder, 0.002, [0.; 3]);
        q.submit([encoder.finish()]);
        grid.report(d, q)
    };
    let baseline = step(&grid);
    assert!(baseline.accepted());
    assert_eq!(baseline.refined, 0);
    let coarse = download::<Particle>(d, q, grid.pool().state(), sheet.len());
    let faces = download::<[f32; 4]>(d, q, grid.nodes(), 1331);
    q.write_buffer(grid.pool().state(), 0, bytemuck::cast_slice(&sheet));
    grid.refine_sheets = true;
    let report = step(&grid);
    assert!(report.accepted());
    assert_eq!(report.refined, 1);
    assert!(report.fine_divergence_before > 0.1);
    assert!(report.fine_divergence_after < 0.001);
    let fine = download::<Particle>(d, q, grid.pool().state(), sheet.len());
    assert_ne!(coarse[0].position, fine[0].position);
    let after = download::<[f32; 4]>(d, q, grid.nodes(), 1331);
    for (a, b) in faces.into_iter().zip(after) {
        for k in 0..3 {
            assert!((a[k] - b[k]).abs() < 1e-5);
        }
    }
    // Move the subcells away from one another. No old patch may survive.
    for (k, marker) in sheet.iter_mut().enumerate() {
        marker.position[0] = 0.125 + 0.2 * k as f32;
    }
    q.write_buffer(grid.pool().state(), 0, bytemuck::cast_slice(&sheet));
    let detached = step(&grid);
    assert!(detached.accepted());
    assert_eq!(detached.refined, 0);
    assert_eq!(detached.fine_divergence_after, 0.);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn spray_withdrawal_and_reentry_conserve_mass_linear_and_angular_momentum() {
    use athena_impulse::DVec3;
    use impulse_fields::density::Density;
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Request},
    };

    let (d, q) = gpu();
    let mut markers = Vec::new();
    for i in 0..8 {
        markers.push(Particle {
            position: [0.21 + i as f32 * 0.02, 0.3, 0.25],
            velocity: [0.33 * i as f32, 1. - i as f32, -0.2],
            radius: 0.01,
            lifetime: 1.,
        });
    }
    let domain = Domain {
        cells: [10; 3],
        spacing: 0.1,
        origin: [0.; 3],
    };
    let grid = Grid::new(d, emit(d, q, &markers), domain, Method::Apic);
    let mut exchange = Exchange::new(d, &grid);
    let request = |n| Request {
        source: [0.21, 0.3, 0.25],
        support: 0.2,
        markers: n,
        velocity: [-0.7, 0.1, 1.],
    };
    let read = || {
        download::<Particle>(d, q, grid.pool().state(), markers.len())
    };
    let momentum = |points: &[Particle]| {
        let mut sum = DVec3::ZERO;
        for p in points {
            if p.radius > 0. {
                sum += DVec3::from_array(p.velocity.map(f64::from));
            }
        }
        sum
    };
    let angular = |points: &[Particle]| {
        let mut sum = DVec3::ZERO;
        for p in points {
            if p.radius > 0. {
                let position = DVec3::from_array(p.position.map(f64::from));
                sum += position.cross(DVec3::from_array(p.velocity.map(f64::from)));
            }
        }
        sum
    };
    let initial = angular(&read());
    let before = momentum(&read());
    let refused = exchange.emit_if(d, q, &grid, &[request(3)], |center| {
        assert!((center[0] - 0.23).abs() < 1e-6);
        false
    });
    assert!(refused[0].is_none());
    for (current, initial) in read().iter().zip(&markers) {
        assert_eq!(current.position, initial.position);
        assert_eq!(current.velocity, initial.velocity);
        assert_eq!(current.radius, initial.radius);
    }
    let mut result = exchange.emit(d, q, &grid, &[request(3), request(6), request(2)]);
    let mut second = result.pop().unwrap().unwrap();
    assert!(result.pop().unwrap().is_none());
    let first = result.pop().unwrap().unwrap();
    let bulk = read();
    let airborne = first.count() + second.count();
    let mut unique = std::collections::BTreeSet::new();
    for slot in first.indices().chain(second.indices()) {
        assert!(unique.insert(slot));
        assert!(bulk[slot as usize].radius < 0.);
    }
    assert_eq!(unique.len(), 5);
    let active = bulk.iter().filter(|p| {
        p.radius > 0.
    }).count();
    assert_eq!(active + airborne, markers.len());
    let first_p = DVec3::from_array(first.velocity.map(f64::from)) * first.count() as f64;
    let second_p = DVec3::from_array(second.velocity.map(f64::from)) * second.count() as f64;
    let error = (momentum(&bulk) + first_p + second_p - before).length();
    assert!(error < 2e-6, "launch error {error}");
    let launch =
        angular(&bulk) + exchange.bulk_spin() + first.angular_momentum() + second.angular_momentum();
    let launch_spin_error = (launch - initial).length();
    assert!(launch_spin_error < 2e-6);
    let region = [[0.21, 0.3, 0.25, 0.2]];
    assert_eq!(exchange.contacts(d, q, &grid, &region), [3]);

    let reference = [[0.; 4]; 19];
    let density = Density::new(d, &reference, [0.13, 0.22, 0.17], [17; 3], 0.01, 0.02);
    let mut encoder = d.create_command_encoder(&Default::default());
    let field = density.encode(d, &mut encoder, grid.pool());
    q.submit([encoder.finish()]);
    let values = download::<[f32; 4]>(d, q, field, 17 * 17 * 17);
    assert_eq!(values[8 + 17 * (8 + 17 * 8)][3], 0.);

    // Apply a known external impulse in flight and verify the new momentum
    // is carried by the original slots on return.
    second.velocity = [0.1, -0.5, -2.5];
    let landing_p = DVec3::from_array(second.velocity.map(f64::from)) * second.count() as f64;
    let expected = initial + DVec3::from_array(second.center.map(f64::from)).cross(landing_p - second_p);
    for parcel in [first, second] {
        let positions: Vec<_> = parcel.indices().map(|slot| {
            markers[slot as usize].position
        }).collect();
        exchange.deposit(d, q, &grid, parcel, &positions);
    }
    let restored = read();
    let landing_error = (momentum(&restored) - before - landing_p + second_p).length();
    eprintln!("launch error {error:e}, landing error {landing_error:e}");
    assert!(landing_error < 2e-6);
    let spin_error = (angular(&restored) + exchange.bulk_spin() - expected).length();
    eprintln!("angular launch {launch_spin_error:e}, angular landing {spin_error:e}");
    assert!(spin_error < 2e-6);
    for (i, p) in restored.iter().enumerate() {
        assert_eq!(p.position, markers[i].position);
        assert_eq!(p.radius, markers[i].radius);
    }
    assert_eq!(exchange.contacts(d, q, &grid, &region), [8]);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn a_fold_crossing_the_kernel_midpoint_does_not_flip_the_grain() {
    use impulse_fields::density::Density;
    let (d, q) = gpu();
    let mut a = particle(0.);
    a.position = [0.07, 0.08, 0.08];
    let mut b = a;
    b.position[0] = 0.09;
    let pool = emit(d, q, &[a, b]);
    let mut reference = [[0.; 4]; 13];
    reference[0] = [0.17, 0.08, 0.08, 0.];
    reference[1] = [0.99, 0.08, 0.08, 0.];
    let density = Density::new(d, &reference, [0.; 3], [17; 3], 0.01, 0.02);
    let sample = |step: f32| {
        let mut pair = [a, b];
        for point in &mut pair {
            point.position[0] += step;
        }
        q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&pair));
        let mut encoder = d.create_command_encoder(&Default::default());
        let field = density.encode(d, &mut encoder, &pool);
        q.submit([encoder.finish()]);
        let values = download::<[f32; 4]>(d, q, field, 17 * 17 * 17);
        values[8 + 17 * (8 + 17 * 8)][0]
    };
    let delta = (sample(-1e-6) - sample(1e-6)).abs();
    eprintln!("fold displacement jump {delta:e}");
    assert!(delta < 0.005);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn nested_sheet_projection_obeys_depth_limit_and_coarsens() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let mut sheet = Vec::new();
    for x in [0.405, 0.420, 0.438, 0.475] {
        sheet.push(Particle {
            position: [x, x, 0.41],
            velocity: [x, -0.2, 3. * x - 1.],
            radius: 0.01,
            lifetime: 1.,
        });
    }
    let domain = Domain {
        cells: [10; 3],
        spacing: 0.1,
        origin: [0.; 3],
    };
    let mut grid = Grid::new(d, emit(d, q, &sheet), domain, Method::Flip(0.94));
    grid.refine_sheets = true;
    for (depth, expected) in [(1, [1, 0, 0]), (2, [1, 1, 0]), (3, [1, 1, 1]), (1, [1, 0, 0])] {
        grid.sheet_levels = depth;
        q.write_buffer(grid.pool().state(), 0, bytemuck::cast_slice(&sheet));
        let mut encoder = d.create_command_encoder(&Default::default());
        grid.step(d, &mut encoder, 0.001, [0.; 3]);
        q.submit([encoder.finish()]);
        let report = grid.report(d, q);
        assert!(report.accepted());
        assert_eq!(report.patches, expected);
        assert!(report.fine_divergence_after < 0.001);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn resolved_and_isolated_rotations_survive_reentry() {
    use athena_impulse::DVec3;
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Request},
    };
    let (d, q) = gpu();
    for (count, affine) in [(1, false), (6, false), (6, true)] {
        let mut markers = Vec::new();
        for i in 0..count {
            let mut r = DVec3::ZERO;
            if count > 1 {
                r[i / 2] = if i % 2 == 0 {
                    -0.03
                } else {
                    0.03
                };
            }
            markers.push(Particle {
                position: (DVec3::splat(0.5) + r).as_vec3().to_array(),
                velocity: DVec3::new(1., 2., 3.).cross(r).as_vec3().to_array(),
                radius: 0.01,
                lifetime: 1.,
            });
        }
        let domain = Domain {
            cells: [10; 3],
            spacing: 0.1,
            origin: [0.; 3],
        };
        let method = if affine {
            Method::Apic
        } else {
            Method::Flip(0.94)
        };
        let grid = Grid::new(d, emit(d, q, &markers), domain, method);
        let mut orbital = DVec3::ZERO;
        if affine {
            let mut encoder = d.create_command_encoder(&Default::default());
            grid.step(d, &mut encoder, 0.001, [0.; 3]);
            q.submit([encoder.finish()]);
            assert!(grid.report(d, q).accepted());
            for p in download::<Particle>(d, q, grid.pool().state(), count) {
                let position = DVec3::from_array(p.position.map(f64::from));
                orbital += position.cross(DVec3::from_array(p.velocity.map(f64::from)));
            }
        }
        let mut exchange = Exchange::new(d, &grid);
        let requests = [Request {
            source: [0.5; 3],
            support: 0.1,
            markers: count,
            velocity: [0.; 3],
        }];
        let mut parcel = exchange.emit(d, q, &grid, &requests).pop().unwrap().unwrap();
        if count == 1 {
            parcel.spin = DVec3::new(0.001, -0.002, 0.003);
        }
        let target = parcel.angular_momentum();
        assert!(target.length() > 0.003);
        if affine {
            // Four of the six markers contribute r² about each axis.
            let analytic = 4. * 0.03_f64.powi(2) * DVec3::new(1., 2., 3.);
            assert!((target - analytic).length() < 1e-7);
            let recovered = target - orbital;
            eprintln!("APIC angular momentum {target:?}, of which affine {recovered:?}");
            assert!(recovered.dot(DVec3::new(1., 2., 3.)) > 0.001);
        }
        let mut positions = Vec::new();
        for slot in parcel.indices() {
            positions.push(markers[slot as usize].position);
        }
        exchange.deposit(d, q, &grid, parcel, &positions);
        if count == 1 {
            assert!((exchange.bulk_spin() - target).length() < 1e-9);
        } else {
            assert!(exchange.bulk_spin().length() < 1e-7);
        }
        let parcel = exchange.emit(d, q, &grid, &requests).pop().unwrap().unwrap();
        assert!((parcel.angular_momentum() - target).length() < 1e-7);
        assert_eq!(exchange.bulk_spin(), DVec3::ZERO);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn tracked_contour_translates_with_material_and_rejects_recycled_slots() {
    use impulse_fields::density::{Density, TrackedDensity};

    let (d, q) = gpu();
    let mut a = particle(0.);
    a.position = [0.065, 0.08, 0.08];
    a.radius = 0.01;
    let mut b = a;
    b.position[0] = 0.095;
    let pool = emit(d, q, &[a, b]);
    let mut labels = [[0.; 4]; 13];
    labels[0] = [0.025, 0.08, 0.08, 0.];
    labels[1] = [0.135, 0.08, 0.08, 0.];
    let density = || {
        Density::new(d, &labels, [0.; 3], [17; 3], 0.01, 0.02)
    };
    let raw = density();
    let mut tracked = TrackedDensity::new(d, density());
    let checkpoint = |history: &mut TrackedDensity, time| {
        let mut e = d.create_command_encoder(&Default::default());
        history.checkpoint(d, &mut e, &pool, time);
        q.submit([e.finish()]);
    };
    let sample = |history: &TrackedDensity, time, x| {
        let mut e = d.create_command_encoder(&Default::default());
        let current = raw.encode(d, &mut e, &pool);
        let result = history.sample(d, &mut e, &pool, pool.state(), time);
        q.submit([e.finish()]);
        let read = |field: &wgpu::Buffer| {
            download::<[f32; 4]>(d, q, field, 17 * 17 * 17)[x + 17 * (8 + 17 * 8)]
        };
        (read(current), read(result))
    };
    checkpoint(&mut tracked, 0.);
    let (_, initial) = sample(&tracked, 0., 8usize);
    assert!(initial[3] > 0.5);
    for p in [&mut a, &mut b] {
        p.position[0] += 0.01;
    }
    // Swap the packed order while keeping the particle identities.
    q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&[b, a]));
    q.write_buffer(pool.slots(), 0, bytemuck::cast_slice(&[[1u32, 1], [0, 1]]));
    let (_, moved) = sample(&tracked, 0.005, 9);
    assert!((moved[0] + 0.01 - initial[0]).abs() < 1e-6);
    assert!((moved[3] - initial[3]).abs() < 1e-6);

    // A fold compresses unevenly. Intermediate views cannot advance the history.
    b.position[0] -= 0.005;
    q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&[b, a]));
    let (current, smooth) = sample(&tracked, 0.005, 9);
    eprintln!("compressed sheet {current:?} tracked {smooth:?}");
    assert!((current[3] - initial[3]).abs() > 0.01);
    assert!((smooth[3] - initial[3]).abs() < (current[3] - initial[3]).abs());
    assert!((smooth[0] - moved[0]).abs() < (current[0] - moved[0]).abs());
    sample(&tracked, 0.003, 9);
    assert_eq!(sample(&tracked, 0.005, 9).1, smooth);
    q.write_buffer(pool.slots(), 0, bytemuck::cast_slice(&[[1u32, 2], [0, 2]]));
    let (current, reborn) = sample(&tracked, 0.005, 9);
    assert_eq!(current, reborn);

    // No density may linger after withdrawal. Reentry starts without a trail.
    a.radius = -a.radius;
    b.radius = -b.radius;
    q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&[b, a]));
    checkpoint(&mut tracked, 0.005);
    assert_eq!(sample(&tracked, 0.005, 9).1, [0.; 4]);
    a.radius = -a.radius;
    b.radius = -b.radius;
    q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&[b, a]));
    let (current, restored) = sample(&tracked, 0.010, 9);
    assert_eq!(current, restored);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn alternating_marker_spacing_does_not_shake_the_surface_or_grain() {
    use impulse_fields::density::{Density, TrackedDensity};

    let (d, q) = gpu();
    let mut markers = [particle(0.); 2];
    let mut rest = [[0.; 4]; 13];
    rest[0] = [0.05, 0.08, 0.08, 0.];
    rest[1] = [0.11, 0.08, 0.08, 0.];
    let pool = emit(d, q, &markers);
    let make = || {
        Density::new(d, &rest, [0.; 3], [17; 3], 0.01, 0.02)
    };
    let raw = make();
    let mut tracked = TrackedDensity::new(d, make());
    let crossing = |field: &wgpu::Buffer| {
        let data = download::<[f32; 4]>(d, q, field, 17 * 17 * 17);
        for z in 8..16 {
            let i = 9 + 17 * (8 + 17 * z);
            let a = data[i];
            let b = data[i + 17 * 17];
            if a[3] >= 0.5 && b[3] < 0.5 {
                let t = (a[3] - 0.5) / (a[3] - b[3]);
                let grain = 2. * ((1. - t) * a[3] * a[0] + t * b[3] * b[0]);
                return [(z as f32 + t) * 0.01, grain];
            }
        }
        panic!("lost sheet");
    };
    let mut previous = [[0.; 2]; 2];
    let mut variation = [[0.; 2]; 2];
    for step in 0..16 {
        let spacing = if step % 2 == 0 {
            0.012
        } else {
            0.016
        };
        markers[0].position = [0.08 - spacing, 0.08, 0.08];
        markers[1].position = [0.08 + spacing, 0.08, 0.08];
        q.write_buffer(pool.state(), 0, bytemuck::cast_slice(&markers));
        let time = step as f32 * 0.005;
        let mut e = d.create_command_encoder(&Default::default());
        let initial = raw.encode(d, &mut e, &pool);
        tracked.checkpoint(d, &mut e, &pool, time);
        let result = tracked.sample(d, &mut e, &pool, pool.state(), time);
        q.submit([e.finish()]);
        let next = [crossing(initial), crossing(result)];
        if step >= 4 {
            for i in 0..2 {
                for j in 0..2 {
                    variation[i][j] += (next[i][j] - previous[i][j]).abs() / 12.;
                }
            }
        }
        previous = next;
    }
    eprintln!("mean changes [height, material] raw and tracked {variation:?}");
    for (tracked, raw) in variation[1].iter().zip(&variation[0]) {
        assert!(tracked < raw);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn strand_impulses_dissipate_extension_without_torque_or_translation() {
    use athena_impulse::DVec3;
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let domain = Domain {
        cells: [10; 3],
        spacing: 0.1,
        origin: [0.; 3],
    };
    let mut markers = Vec::new();
    for i in 0..6 {
        let sign = if i % 2 == 0 {
            1.
        } else {
            -1.
        };
        markers.push(Particle {
            position: [0.34 + i as f32 * 0.035, 0.43, 0.48],
            velocity: [sign, 0.25, 0.1 * i as f32],
            radius: 0.01,
            lifetime: 1.,
        });
    }
    let run = |rate| {
        let mut grid = Grid::new(d, emit(d, q, &markers), domain, Method::Flip(1.));
        grid.strand_damping = rate;
        let mut e = d.create_command_encoder(&Default::default());
        grid.step(d, &mut e, 1. / 600., [0.; 3]);
        q.submit([e.finish()]);
        assert!(grid.report(d, q).accepted());
        download::<Particle>(d, q, grid.pool().state(), markers.len())
    };
    let totals = |points: &[Particle]| {
        let mut p = DVec3::ZERO;
        let mut l = DVec3::ZERO;
        let mut energy = 0.;
        for point in points {
            let x = DVec3::from_array(point.position.map(f64::from));
            let v = DVec3::from_array(point.velocity.map(f64::from));
            p += v;
            l += x.cross(v);
            energy += 0.5 * v.length_squared();
        }
        (p, l, energy)
    };
    let baseline = run(0.);
    let (p, l, energy) = totals(&baseline);
    for rate in [90., 1e7] {
        let damped = run(rate);
        for (a, b) in damped.iter().zip(&baseline) {
            let difference = DVec3::from_array(a.position.map(f64::from))
                - DVec3::from_array(b.position.map(f64::from));
            assert!(difference.length() < 1e-6);
        }
        let (after_p, after_l, after_energy) = totals(&damped);
        let linear = after_p.distance(p);
        let angular = after_l.distance(l);
        eprintln!("strand rate {rate}, energy {energy} -> {after_energy}, linear {linear:e}, angular {angular:e}");
        assert!(linear < 1e-5 && angular < 1e-5);
        assert!(after_energy < 0.95 * energy);
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn marker_capillarity_matches_laplace_pressure() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let h = 0.04_f32;
    let dt = 0.001;
    let sigma = 0.006;
    let side = 24;
    for (radius, shift) in [(5., [0.; 3]), (7., [0.31, -0.18, 0.44]), (9., [0.; 3])] {
        let mut particles = Vec::new();
        let mut occupied = std::collections::BTreeSet::new();
        for z in 0..2 * side {
            for y in 0..2 * side {
                for x in 0..2 * side {
                    let cell = [x, y, z];
                    let mut position = [0.; 3];
                    let mut r2 = 0.;
                    for a in 0..3 {
                        let p = (cell[a] as f32 + 0.5) * 0.5;
                        position[a] = p * h;
                        r2 += (p - 12. - shift[a]).powi(2);
                    }
                    if r2 < radius * radius {
                        particles.push(Particle {
                            position,
                            velocity: [0.; 3],
                            radius: h * 0.25,
                            lifetime: 1.,
                        });
                        let stride = side + 1;
                        occupied.insert(x / 2 + stride * (y / 2 + stride * (z / 2)));
                    }
                }
            }
        }
        let mut baseline = 0.;
        for markers in [false, true] {
            let domain = Domain {
                origin: [0.; 3],
                spacing: h,
                cells: [side; 3],
            };
            let mut grid = Grid::new(d, emit(d, q, &particles), domain, Method::Apic);
            grid.surface_tension_over_density = sigma;
            grid.pressure.iterations = 120;
            if markers {
                grid.capillary_marker_volume = Some((0.5 * h).powi(3));
            }
            let mut encoder = d.create_command_encoder(&Default::default());
            grid.step(d, &mut encoder, dt, [0.; 3]);
            q.submit([encoder.finish()]);
            let report = grid.report(d, q);
            assert!(report.accepted(), "{report:?}");
            assert_eq!(report.active as usize, occupied.len());
            let count = (side as usize + 1).pow(3);
            let pressure = download::<f32>(d, q, grid.pressure_potential().unwrap(), count);
            let target = 2. * sigma / (radius * h);
            let mut sum = 0.;
            let mut squared = 0.;
            for &i in &occupied {
                let relative = pressure[i as usize] * h / dt / target;
                sum += relative;
                squared += (relative - 1.).powi(2);
            }
            let ratio = sum / occupied.len() as f32;
            let error = (squared / occupied.len() as f32).sqrt();
            let result = download::<Particle>(d, q, grid.pool().state(), particles.len());
            let mut kinetic = 0.;
            for point in result {
                for v in point.velocity {
                    kinetic += v * v;
                }
            }
            let rms = (kinetic / particles.len() as f32).sqrt();
            println!(
                "R/h={radius} markers={markers} pressure ratio {ratio:.5} relative RMS {error:.5} speed {rms:.8} divergence {}",
                report.divergence_after
            );
            if markers {
                assert!((ratio - 1.).abs() < 0.02);
                assert!(error < 0.04 && rms < 0.25 * baseline);
                assert!(report.divergence_after < 1e-4);
            } else {
                baseline = rms;
            }
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn marker_capillarity_keeps_a_level_surface_at_rest_at_tank_walls() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let h = 0.125;
    let domain = Domain {
        origin: [0.; 3],
        spacing: h,
        cells: [8; 3],
    };
    let mut points = Vec::new();
    for z in 0..8 {
        for y in 0..16 {
            for x in 0..16 {
                let position = [x, y, z].map(|i| {
                    (i as f32 + 0.5) * h * 0.5
                });
                points.push(Particle {
                    position,
                    velocity: [0.; 3],
                    radius: h * 0.25,
                    lifetime: 1.,
                });
            }
        }
    }
    let mut grid = Grid::new(d, emit(d, q, &points), domain, Method::Flip(0.94));
    grid.surface_tension_over_density = 0.006;
    grid.capillary_marker_volume = Some((0.5 * h).powi(3));
    let mut encoder = d.create_command_encoder(&Default::default());
    grid.step(d, &mut encoder, 0.01, [0.; 3]);
    q.submit([encoder.finish()]);
    let report = grid.report(d, q);
    assert!(report.accepted(), "{report:?}");
    let nodes = download::<[f32; 4]>(d, q, grid.nodes(), 9 * 9 * 9);
    let mut volume = 0.;
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let row = nodes[x + 9 * (y + 9 * z)];
                volume += row[3];
                for velocity in &row[..3] {
                    assert!(velocity.abs() < 1e-7, "{row:?}");
                }
            }
        }
    }
    assert!((volume - 256.).abs() < 1e-4, "{volume}");
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn adaptive_surface_pressure_preserves_exterior_flux() {
    use impulse_fields::grid::{Domain, Grid, Method};
    let (d, q) = gpu();
    let mut points = Vec::new();
    // An asymmetric crest spans all three levels. A constant jump across
    // a symmetric block would be absorbed into the pressure null offset.
    for position in [
        [0.401, 0.410, 0.408],
        [0.421, 0.411, 0.413],
        [0.428, 0.419, 0.423],
        [0.441, 0.418, 0.429],
        [0.475, 0.469, 0.411],
    ] {
        points.push(Particle {
            position,
            velocity: [0.; 3],
            radius: 0.01,
            lifetime: 1.,
        });
    }
    // Surround the tip with a thin, sloping sheet, providing samples
    // across patch boundaries to the curvature kernels.
    for j in 0..12 {
        for i in 0..12 {
            let x = 0.26 + 0.013 * i as f32;
            let y = 0.32 + 0.014 * j as f32;
            points.push(Particle {
                position: [x, y, 0.422 + 0.28 * (x - 0.4)],
                velocity: [0.; 3],
                radius: 0.01,
                lifetime: 1.,
            });
        }
    }
    let mut reference = Vec::new();
    for depth in 0..=3 {
        let domain = Domain {
            cells: [10; 3],
            spacing: 0.1,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &points), domain, Method::Flip(1.));
        grid.surface_tension_over_density = 0.006;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        grid.refine_sheets = true;
        grid.sheet_levels = depth.max(1);
        grid.refine_capillarity = depth > 0;
        let mut encoder = d.create_command_encoder(&Default::default());
        grid.step(d, &mut encoder, 0.001, [0.; 3]);
        q.submit([encoder.finish()]);
        let report = grid.report(d, q);
        let faces = download::<[f32; 4]>(d, q, grid.nodes(), 1331);
        println!("depth {depth} {report:?}");
        assert!(report.accepted() && report.fine_divergence_after < 0.001);
        if depth == 0 {
            reference = faces;
            assert_eq!(report.capillary_patches, [0; 3]);
        } else {
            for (baseline, current) in reference.iter().zip(faces) {
                for axis in 0..3 {
                    assert!((baseline[axis] - current[axis]).abs() < 1e-5);
                }
            }
            for (level, count) in report.capillary_patches.iter().enumerate() {
                assert!(*count <= report.patches[level]);
                assert_eq!(*count > 0, level < depth as usize);
            }
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_bead_owns_coherent_neighbors_and_conserves_spin() {
    use athena_impulse::DVec3;
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Ligaments},
    };

    let (d, q) = gpu();
    for (speed, expected) in [(0.23, 2), (2., 1)] {
        let particles = [(-0.05, 0., -0.2), (0., 0., 0.), (0.05, 0., 0.2), (0., 0.006, speed)]
            .map(|(x, y, vx)| {
                Particle {
                    position: [0.35 + x, 0.31 + y, 0.34],
                    velocity: [vx, 0., 0.],
                    radius: 0.01,
                    lifetime: 1.,
                }
            });
        let domain = Domain {
            cells: [16; 3],
            spacing: 0.05,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &particles), domain, Method::Apic);
        grid.surface_tension_over_density = 0.006;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        let mut exchange = Exchange::new(d, &grid);
        let mut necks = Ligaments::with_beads(d, &grid);
        let mut events = Vec::new();
        for _ in 0..50 {
            events = necks.advance(d, q, &grid, &mut exchange, 0.001);
            if !events.is_empty() {
                break;
            }
        }
        assert_eq!(events.len(), 1);
        assert_eq!(necks.satellites, 1);
        let drop = events.pop().unwrap();
        assert_eq!(drop.count(), expected);
        let mut positions = Vec::new();
        let mut momentum = DVec3::ZERO;
        let mut angular = DVec3::ZERO;
        for slot in drop.indices() {
            assert!(slot == 1 || slot == 3);
            positions.push(particles[slot as usize].position);
        }
        // Terminal tensions exchange impulse with the uncut ends before
        // withdrawal. The conserved quantity includes those remaining slots.
        let live = download::<Particle>(d, q, grid.pool().state(), particles.len());
        for (before, after) in particles.iter().zip(live) {
            let mut delta = DVec3::from_array(before.velocity.map(f64::from));
            if after.radius > 0. {
                delta -= DVec3::from_array(after.velocity.map(f64::from));
            }
            momentum += delta;
            angular += DVec3::from_array(before.position.map(f64::from)).cross(delta);
        }
        assert!((momentum - DVec3::from_array(drop.velocity.map(f64::from)) * expected as f64).length() < 1e-6);
        assert!((angular - drop.angular_momentum()).length() < 1e-6);
        exchange.deposit(d, q, &grid, drop, &positions);
        for p in download::<Particle>(d, q, grid.pool().state(), particles.len()) {
            assert!(p.radius > 0.);
        }
    }
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_swept_contacts_distinguish_crossings_from_recession() {
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Sweep},
    };

    let (d, q) = gpu();
    let particle = Particle {
        position: [0.4, 0.3, 0.2],
        velocity: [0.5, 0., 0.],
        radius: 0.01,
        lifetime: 1.,
    };
    let domain = Domain {
        cells: [16; 3],
        spacing: 0.05,
        origin: [0.; 3],
    };
    let grid = Grid::new(d, emit(d, q, &[particle]), domain, Method::Apic);
    let mut exchange = Exchange::new(d, &grid);
    let sweeps = [
        // Complete crossing with both endpoints outside.
        Sweep {
            center: [0.35, 0.3, 0.2],
            displacement: [-0.08, 0., 0.],
            reach: 0.02,
        },
        // Shallow overlap with the marker moving away.
        Sweep {
            center: [0.385, 0.3, 0.2],
            displacement: [0.; 3],
            reach: 0.02,
        },
        // A parallel near miss.
        Sweep {
            center: [0.35, 0.325, 0.2],
            displacement: [-0.08, 0., 0.],
            reach: 0.02,
        },
        // Already inside the support at release, moving further inward.
        Sweep {
            center: [0.415, 0.3, 0.2],
            displacement: [0.008, 0., 0.],
            reach: 0.02,
        },
        // Incoming marker crosses the surface without a moving parcel.
        Sweep {
            center: [0.415, 0.3, 0.2],
            displacement: [0.; 3],
            reach: 0.02,
        },
    ];
    let hits = exchange.swept_contacts(d, q, &grid, &sweeps, 0.02);
    assert_eq!(hits, [1, 0, 0, 0, 1]);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_pinch_timing_and_momentum() {
    use athena_impulse::DVec3;
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Ligaments},
    };

    let (d, q) = gpu();
    let mut times = Vec::new();
    // Hold the section geometry fixed to isolate the capillary clock.
    // Only the first interval needs an initial stretching velocity.
    for (dt, sigma, stretch, viscosity, dispersion) in [
        (0.001, 0.006, true, 0., false),
        (0.0005, 0.006, true, 0., false),
        (0.001, 0.024, true, 0., false),
        (0.001, 0., true, 0., false),
        (0.001, 0.006, false, 0., false),
        (0.001, 0.006, true, 0.001, false),
        (0.001, 0.006, true, 0., true),
        (0.0005, 0.006, true, 0., true),
        (0.001, 0.024, true, 0., true),
    ] {
        let mut particles = Vec::new();
        let mut linear = DVec3::ZERO;
        let mut angular = DVec3::ZERO;
        for i in -4..=4 {
            let position = [0.35 + i as f32 * 0.021, 0.31, 0.34];
            let mut velocity = [0., -0.02, 0.04];
            if stretch {
                velocity[0] = 0.05 * i as f32;
            }
            let v = DVec3::from_array(velocity.map(f64::from));
            linear += v;
            angular += DVec3::from_array(position.map(f64::from)).cross(v);
            particles.push(Particle {
                position,
                velocity,
                radius: 0.01,
                lifetime: 1.,
            });
        }
        let domain = Domain {
            cells: [16; 3],
            spacing: 0.05,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &particles), domain, Method::Flip(1.));
        grid.surface_tension_over_density = sigma;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        let mut exchange = Exchange::new(d, &grid);
        let mut necks = Ligaments::new(d, &grid).with_viscosity(viscosity);
        if dispersion {
            necks = necks.with_dispersion();
        }
        let mut separated = Vec::new();
        let mut elapsed = 0.;
        while elapsed < 0.065 && separated.is_empty() {
            separated = necks.advance(d, q, &grid, &mut exchange, dt);
            elapsed += dt;
        }
        println!("dt {dt}, tension {sigma}, stretch {stretch}, separation {elapsed}, count {}", separated.len());
        if !stretch || sigma == 0. {
            assert!(separated.is_empty());
            continue;
        }
        times.push(elapsed);
        assert_eq!(separated.len(), 2);
        let live = download::<Particle>(d, q, grid.pool().state(), particles.len());
        for p in live {
            if p.radius > 0. {
                let v = DVec3::from_array(p.velocity.map(f64::from));
                linear -= v;
                angular -= DVec3::from_array(p.position.map(f64::from)).cross(v);
            }
        }
        if sigma == 0.024 {
            let left = separated.pop().unwrap();
            let right = separated.pop().unwrap();
            let expected = left.angular_momentum() + right.angular_momentum();
            let joined = left.coalesce(right);
            assert_eq!(joined.count(), 2);
            assert!((joined.angular_momentum() - expected).length() < 1e-12);
            let mut slots: Vec<_> = joined.indices().map(|id| {
                id as usize
            }).collect();
            slots.sort_unstable();
            assert_eq!(slots, [0, particles.len() - 1]);
            let positions = [particles[slots[0]].position, particles[slots[1]].position];
            let center = DVec3::from_array(positions[0].map(f64::from))
                + DVec3::from_array(positions[1].map(f64::from));
            assert!((DVec3::from_array(joined.center.map(f64::from)) * 2. - center).length() < 1e-7);
            linear -= DVec3::from_array(joined.velocity.map(f64::from)) * 2.;
            angular -= joined.angular_momentum();
            exchange.deposit(d, q, &grid, joined, &positions);
        }
        for drop in separated {
            linear -= DVec3::from_array(drop.velocity.map(f64::from));
            angular -= drop.angular_momentum();
            let index = drop.indices().next().unwrap() as usize;
            assert!(index == 0 || index == particles.len() - 1);
            exchange.deposit(d, q, &grid, drop, &[particles[index].position]);
        }
        assert!(linear.length() < 1e-6 && angular.length() < 1e-6);
        for p in download::<Particle>(d, q, grid.pool().state(), particles.len()) {
            assert!(p.radius > 0.);
        }
    }
    assert!((times[0] - times[1]).abs() <= 0.0011);
    assert!((times[0] - 2. * times[2]).abs() <= 0.0021);
    assert!(times[3] > times[0]);
    assert!(times[4] > times[0]);
    assert!((times[4] - times[5]).abs() <= 0.0011);
    assert!((times[4] - 2. * times[6]).abs() <= 0.0021);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_satellite_requires_two_unstable_necks() {
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Ligaments},
    };

    let (d, q) = gpu();
    let mut times = Vec::new();
    // The middle marker lies between two unequal, independently thinning links.
    // With a shorter second span, both free ends drain before the
    // second interior neck. Preserve this competing breakup case too.
    for (dt, sigma, speed, active, tips_first) in [
        (0.001, 0.006, 0.2, true, false),
        (0.0005, 0.006, 0.2, true, false),
        (0.001, 0.024, 0.2, true, false),
        (0.001, 0., 0.2, false, false),
        (0.001, 0.006, 0., false, false),
        (0.001, 0.006, -0.2, false, false),
        (0.001, 0.006, 0.2, true, true),
        (0.0005, 0.006, 0.2, true, true),
        (0.001, 0.024, 0.2, true, true),
    ] {
        let spans = if tips_first {
            [-0.037_f32, 0., 0.031]
        } else {
            [-0.035_f32, 0., 0.034]
        };
        let particles = spans.map(|dx| {
            Particle {
                position: [0.35 + dx, 0.31, 0.34],
                velocity: [dx.signum() * speed, -0.02, 0.04],
                radius: 0.01,
                lifetime: 1.,
            }
        });
        let mut particles = particles;
        particles[1].velocity[0] = 0.;
        let domain = Domain {
            cells: [16; 3],
            spacing: 0.05,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &particles), domain, Method::Flip(1.));
        grid.surface_tension_over_density = sigma;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        let mut exchange = Exchange::new(d, &grid);
        let mut necks = Ligaments::with_satellites(d, &grid);
        let mut elapsed = 0.;
        let mut landed = false;
        while elapsed < 0.05 {
            let mut events = necks.advance(d, q, &grid, &mut exchange, dt);
            elapsed += dt;
            if events.is_empty() {
                assert_eq!(necks.satellites, 0);
                continue;
            }
            assert!(active);
            if tips_first {
                assert_eq!(necks.satellites, 0);
                assert_eq!(necks.pending_satellites, 1);
                assert_eq!(events.len(), 2);
                let state = download::<Particle>(d, q, grid.pool().state(), 3);
                assert!(state[0].radius < 0. && state[1].radius > 0. && state[2].radius < 0.);
                assert!(necks.advance(d, q, &grid, &mut exchange, dt).is_empty());
                assert_eq!(necks.pending_satellites, 0);
                for (drop, slot) in events.into_iter().zip([0, 2]) {
                    assert_eq!(drop.indices().collect::<Vec<_>>(), [slot]);
                    exchange.deposit(d, q, &grid, drop, &[particles[slot as usize].position]);
                }
                landed = true;
                break;
            }
            assert_eq!(events.len(), 1);
            assert_eq!(necks.satellites, 1);
            let drop = events.pop().unwrap();
            assert_eq!(drop.indices().collect::<Vec<_>>(), [1]);
            // The two terminal links can also pull on the middle marker.
            assert_eq!(drop.center, particles[1].position);
            let state = download::<Particle>(d, q, grid.pool().state(), 3);
            assert!(state[1].radius < 0. && state[0].radius > 0. && state[2].radius > 0.);
            let terminal = necks.advance(d, q, &grid, &mut exchange, dt);
            assert_eq!(necks.satellites, 0);
            // At fourfold tension the two tips follow just one tick later.
            if sigma == 0.024 {
                assert_eq!(terminal.len(), 2);
                for (end, slot) in terminal.into_iter().zip([0, 2]) {
                    assert_eq!(end.indices().collect::<Vec<_>>(), [slot]);
                    exchange.deposit(d, q, &grid, end, &[particles[slot as usize].position]);
                }
            } else {
                assert!(terminal.is_empty());
            }
            exchange.deposit(d, q, &grid, drop, &[particles[1].position]);
            let restored = download::<Particle>(d, q, grid.pool().state(), 3);
            let mut momentum = athena_impulse::DVec3::ZERO;
            let mut angular = athena_impulse::DVec3::ZERO;
            for (a, b) in restored.iter().zip(particles.iter()) {
                assert_eq!(a.radius, b.radius);
                let delta = athena_impulse::DVec3::from_array(a.velocity.map(f64::from))
                    - athena_impulse::DVec3::from_array(b.velocity.map(f64::from));
                momentum += delta;
                angular += athena_impulse::DVec3::from_array(b.position.map(f64::from)).cross(delta);
            }
            assert!(momentum.length() < 1e-6 && angular.length() < 1e-6);
            times.push(elapsed);
            landed = true;
            break;
        }
        assert_eq!(landed, active);
    }
    eprintln!("satellite release times {times:?}");
    assert!((times[0] - times[1]).abs() <= 0.0011);
    assert!((times[0] - 2. * times[2]).abs() <= 0.0021);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_rim_inflow_slows_thinning_and_keeps_donors_live() {
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Ligaments},
    };

    let (d, q) = gpu();
    // Hold the section geometry fixed for two updates. Root and tip
    // velocities define an extending link. Move the material behind the
    // root toward or away from it, with and without a common translation.
    let mut radii = Vec::new();
    for (inlet, drift, enabled) in [
        (-0.5, 0., true),
        (0.5, 0., true),
        (0.5, 2., true),
        (0.5, 0., false),
    ] {
        let particles = [(0., 0.8), (-0.042, 0.), (-0.048, 0.), (-0.078, inlet)]
            .map(|(x, vx)| {
                Particle {
                    position: [0.35 + x, 0.31, 0.34],
                    velocity: [vx + drift, 0., 0.],
                    radius: 0.01,
                    lifetime: 1.,
                }
            });
        let domain = Domain {
            cells: [16; 3],
            spacing: 0.05,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &particles), domain, Method::Flip(1.));
        grid.surface_tension_over_density = 0.006;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        let mut exchange = Exchange::new(d, &grid);
        let mut necks = Ligaments::new(d, &grid);
        if enabled {
            necks = necks.with_rim_flux();
        }
        for _ in 0..2 {
            assert!(necks.advance(d, q, &grid, &mut exchange, 0.001).is_empty());
        }
        let (buffer, _) = necks.sections();
        let sections = download::<[f32; 8]>(d, q, buffer, necks.active as usize);
        let tip = sections.iter().find(|s| {
            (s[0] - 0.35).abs() < 1e-6
        }).unwrap();
        radii.push(tip[3]);
        assert_eq!(necks.fed_sections > 0, enabled && inlet > 0.);
        let live = download::<Particle>(d, q, grid.pool().state(), particles.len());
        let mut delta = 0.;
        for (prior, next) in particles.iter().zip(live) {
            assert_eq!(prior.radius, next.radius);
            delta += next.velocity[0] - prior.velocity[0];
        }
        assert!(delta.abs() < 1e-6);
    }
    assert!(radii[1] > radii[0]);
    assert!((radii[2] - radii[1]).abs() < 1e-7);
    assert!((radii[0] - radii[3]).abs() < 1e-7);
}

#[test]
#[ignore = "requires a native wgpu adapter"]
fn ligament_rim_distinguishes_a_sheet_edge_from_a_thin_tip() {
    use impulse_fields::grid::{
        Domain, Grid, Method,
        spray::{Exchange, Ligaments},
    };

    let (d, q) = gpu();
    // Both neighborhoods open in the same direction. The wide one is
    // still a sheet edge, despite passing the legacy free-end test.
    for (half_width, enabled, expected) in [
        (0.029, false, true),
        (0.029, true, false),
        (0.006, true, true),
    ] {
        let markers = [(0., 0., 0.4), (-0.042, half_width, 0.), (-0.042, -half_width, 0.)]
            .map(|(x, y, speed)| {
                Particle {
                    position: [0.35 + x, 0.31 + y, 0.34],
                    velocity: [speed, 0., 0.],
                    radius: 0.01,
                    lifetime: 1.,
                }
            });
        let domain = Domain {
            cells: [16; 3],
            spacing: 0.05,
            origin: [0.; 3],
        };
        let mut grid = Grid::new(d, emit(d, q, &markers), domain, Method::Apic);
        grid.surface_tension_over_density = 0.006;
        grid.capillary_marker_volume = Some(0.02_f32.powi(3));
        let mut exchange = Exchange::new(d, &grid);
        let mut necks = Ligaments::with_beads(d, &grid);
        if enabled {
            necks = necks.with_rim_flux();
        }
        assert!(necks.advance(d, q, &grid, &mut exchange, 0.001).is_empty());
        let mut found = false;
        if necks.active > 0 {
            let (buffer, _) = necks.sections();
            let sections = download::<[f32; 8]>(d, q, buffer, necks.active as usize);
            found = sections.iter().any(|s| {
                (s[0] - 0.35).abs() < 1e-6
            });
        }
        assert_eq!(found, expected);
    }
}
