//! Cut-face pressure operator and symmetric geometric V-cycle for rectangular wakes.
use crate::compute::{Kernel, uniform, upload};
use crate::pcg::{GpuPcg, Report, System};
use crate::sparse::GpuOperator;
use crate::storage;
use wgpu::{Buffer, CommandEncoder, Device, Queue};

const SHADER: &str = include_str!("../../../../gas/wake_pressure.wgsl");

#[derive(Clone, Copy)]
pub struct PressureSettings {
    pub iterations: u32,
    pub relative: f32,
    pub absolute: f32,
}

impl Default for PressureSettings {
    fn default() -> Self {
        Self {
            iterations: 12,
            relative: 0.025,
            absolute: 1e-5,
        }
    }
}

type Shape = [u32; 3];

fn count(shape: Shape) -> u32 {
    shape[0] * shape[1] * shape[2]
}

fn coord(i: usize, shape: Shape) -> Shape {
    let i = i as u32;
    [i % shape[0], i / shape[0] % shape[1], i / (shape[0] * shape[1])]
}

fn offset([x, y, z]: Shape, shape: Shape) -> usize {
    (x + shape[0] * (y + shape[1] * z)) as usize
}

// Store each undirected edge once, plus the total conductance to the
// prescribed zero-pressure exterior. Closed faces contribute no edge.
fn graph(shape: Shape, spacing: [f32; 3], faces: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let n = count(shape) as usize;
    assert!(faces.len() == 1 || faces.len() == n);
    let mut edges = vec![[0.; 4]; n];
    let stride = [1, shape[0] as usize, (shape[0] * shape[1]) as usize];
    for (i, row) in edges.iter_mut().enumerate() {
        let q = coord(i, shape);
        if (0..3).any(|k| {
            q[k] == 0 || q[k] + 1 == shape[k]
        }) {
            continue;
        }
        for k in 0..3 {
            let scale = 1. / spacing[k].powi(2);
            let plus = faces[i.min(faces.len() - 1)][k] * scale;
            if q[k] + 2 == shape[k] {
                row[3] += plus;
            } else {
                row[k] = plus;
            }
            if q[k] == 1 {
                row[3] += faces[(i - stride[k]).min(faces.len() - 1)][k] * scale;
            }
        }
    }
    edges
}

// P is constant on each 2x2x2 aggregate. P^T A P cancels all internal
// edges. Odd trailing rows form smaller aggregates with the same rule.
fn coarsen(shape: Shape, edges: &[[f32; 4]]) -> (Shape, Vec<[f32; 4]>) {
    let coarse = shape.map(|n| {
        n.div_ceil(2)
    });
    let mut next = vec![[0.; 4]; count(coarse) as usize];
    for (i, row) in edges.iter().enumerate() {
        let [x, y, z] = coord(i, shape);
        let owner = offset([x / 2, y / 2, z / 2], coarse);
        for (k, axis) in [x, y, z].into_iter().enumerate() {
            if axis % 2 == 1 {
                next[owner][k] += row[k];
            }
        }
        next[owner][3] += row[3];
    }
    (coarse, next)
}

struct Level {
    n: u32,
    size: Buffer,
    weights: Buffer,
    tmp: Buffer,
    rhs: Buffer,
    x: Buffer,
}

struct Hierarchy {
    levels: Vec<Level>,
    apply_a: Kernel,
    smooth: Kernel,
    residual: Kernel,
    restrict: Kernel,
    extend: Kernel,
}

impl Hierarchy {
    fn new(d: &Device, mut shape: Shape, mut weights: Vec<[f32; 4]>) -> Self {
        let mut levels = Vec::new();
        loop {
            let n = count(shape);
            let bytes = u64::from(n) * 4;
            levels.push(Level {
                n,
                size: uniform(d, &[shape[0], shape[1], shape[2], n]),
                weights: upload(d, &weights),
                tmp: storage(d, bytes),
                rhs: storage(d, bytes),
                x: storage(d, bytes),
            });
            if n <= 128 {
                break;
            }
            (shape, weights) = coarsen(shape, &weights);
        }
        Self {
            levels,
            apply_a: Kernel::new(d, SHADER, "multiply"),
            smooth: Kernel::new(d, SHADER, "smooth_step"),
            residual: Kernel::new(d, SHADER, "residual"),
            restrict: Kernel::new(d, SHADER, "restrict_sum"),
            extend: Kernel::new(d, SHADER, "prolong"),
        }
    }

    fn cycle(&self, d: &Device, e: &mut CommandEncoder, depth: usize, rhs: &Buffer, x: &Buffer) {
        let l = &self.levels[depth];
        let step = |encoder: &mut CommandEncoder, from: &Buffer, to: &Buffer| {
            self.smooth.dispatch(d, encoder, l.n, &[
                (0, &l.size), (1, &l.weights), (2, from), (3, to), (4, rhs),
            ]);
        };
        e.clear_buffer(x, 0, None);
        let Some(c) = self.levels.get(depth + 1) else {
            for _ in 0..6 {
                step(e, x, &l.tmp);
                step(e, &l.tmp, x);
            }
            return;
        };
        step(e, x, &l.tmp);
        step(e, &l.tmp, x);
        self.residual.dispatch(d, e, l.n, &[
            (0, &l.size), (1, &l.weights), (2, x), (3, &l.tmp), (4, rhs),
        ]);
        self.restrict.dispatch(d, e, c.n, &[(0, &l.size), (2, &l.tmp), (3, &c.rhs)]);
        self.cycle(d, e, depth + 1, &c.rhs, &c.x);
        self.extend.dispatch(d, e, l.n, &[(0, &l.size), (2, &c.x), (3, x)]);
        step(e, x, &l.tmp);
        step(e, &l.tmp, x);
    }
}

impl GpuOperator for Hierarchy {
    fn dimension(&self) -> u32 {
        self.levels[0].n
    }

    fn apply(&self, d: &Device, e: &mut CommandEncoder, rhs: &Buffer, x: &Buffer) {
        self.cycle(d, e, 0, rhs, x);
    }
}

struct Matrix<'a>(&'a Hierarchy);

impl GpuOperator for Matrix<'_> {
    fn dimension(&self) -> u32 {
        self.0.dimension()
    }

    fn apply(&self, d: &Device, e: &mut CommandEncoder, x: &Buffer, y: &Buffer) {
        let l = &self.0.levels[0];
        self.0.apply_a.dispatch(d, e, l.n, &[(0, &l.size), (1, &l.weights), (2, x), (3, y)]);
    }
}

pub(super) struct Pressure {
    mg: Hierarchy,
    pcg: GpuPcg,
    pub settings: PressureSettings,
}

impl Pressure {
    pub fn new(d: &Device, shape: Shape, spacing: [f32; 3], faces: &[[f32; 4]]) -> Self {
        Self {
            mg: Hierarchy::new(d, shape, graph(shape, spacing, faces)),
            pcg: GpuPcg::new(d, count(shape)),
            settings: PressureSettings::default(),
        }
    }

    pub fn rhs(&self) -> &Buffer {
        &self.mg.levels[0].rhs
    }

    pub fn solution(&self) -> &Buffer {
        &self.mg.levels[0].x
    }

    pub fn solve(&self, d: &Device, e: &mut CommandEncoder, reset: bool) {
        if reset {
            e.clear_buffer(self.solution(), 0, None);
        }
        self.pcg.encode(
            d,
            e,
            System {
                operator: &Matrix(&self.mg),
                inverse: Some(&self.mg),
                rhs: self.rhs(),
                solution: self.solution(),
            },
            self.settings.iterations,
            self.settings.relative,
            self.settings.absolute,
        );
    }

    pub fn report(&self, d: &Device, q: &Queue) -> Report {
        self.pcg.report(d, q)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{download, headless};

    #[test]
    fn odd_grid_coarsening_preserves_cut_conductance() {
        let shape = [7, 5, 5];
        let mut faces = vec![[1.; 4]; count(shape) as usize];
        for (i, f) in faces.iter_mut().enumerate() {
            if coord(i, shape)[0] == 3 {
                f[0] = 0.;
            }
        }
        faces[offset([3, 2, 2], shape)][0] = 0.25;
        let fine = graph(shape, [0.5, 1., 1.], &faces);
        let (coarse, rows) = coarsen(shape, &fine);
        assert_eq!(coarse, [4, 3, 3]);
        assert_eq!(rows[offset([1, 1, 1], coarse)][0], 1.);
        assert_eq!(rows[offset([1, 0, 0], coarse)][0], 0.);
        let ground = |cells: &[[f32; 4]]| {
            cells.iter().map(|row| {
                row[3]
            }).sum::<f32>()
        };
        assert_eq!(ground(&rows), ground(&fine));
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn manufactured_pressure_converges_under_refinement() {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut previous = f64::INFINITY;
        for intervals in [12, 24, 48] {
            let shape = [intervals + 1; 3];
            let h = 1. / intervals as f32;
            let mut solver = Pressure::new(&device, shape, [h; 3], &[[1.; 4]]);
            solver.settings.iterations = 42;
            solver.settings.relative = 1e-4;
            let n = count(shape) as usize;
            let mut samples = vec![0_f32; n];
            for (i, value) in samples.iter_mut().enumerate() {
                let q = coord(i, shape);
                if !q.contains(&0) && !q.contains(&intervals) {
                    *value = q.iter().map(|&x| {
                        (std::f32::consts::PI * x as f32 * h).sin()
                    }).product();
                }
            }
            let rhs: Vec<f32> = samples.iter().map(|&x| {
                3. * std::f32::consts::PI.powi(2) * x
            }).collect();
            queue.write_buffer(solver.rhs(), 0, bytemuck::cast_slice(&rhs));
            let mut e = device.create_command_encoder(&Default::default());
            solver.solve(&device, &mut e, true);
            queue.submit([e.finish()]);
            let report = solver.report(&device, &queue);
            let solution = download::<f32>(&device, &queue, solver.solution(), n);
            let mut error = 0.;
            let mut norm = 0.;
            for (&v, &exact) in solution.iter().zip(&samples) {
                error += f64::from(v - exact).powi(2);
                norm += f64::from(exact).powi(2);
            }
            let relative = (error / norm).sqrt();
            println!("Pressure intervals {intervals}, relative error {relative}, {report:?}");
            assert!(report.converged && !report.breakdown);
            assert!(relative < 0.35 * previous);
            previous = relative;
        }
    }
}
