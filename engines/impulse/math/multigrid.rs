use super::{Operator, Preconditioner, SolveError};

/// Negative Laplacian on n^3 interior nodes of a unit cube. Zero Dirichlet
/// boundaries are implicit. X varies fastest, followed by Y and Z.
#[derive(Clone, Copy, Debug)]
pub struct Poisson3 {
    n: usize,
    scale: f64,
}

impl Poisson3 {
    pub fn new(n: usize) -> Result<Self, SolveError> {
        if n == 0 || n.checked_pow(3).is_none() {
            return Err(SolveError::Dimension);
        }
        Ok(Self {
            n,
            scale: ((n + 1) as f64).powi(2),
        })
    }

    pub fn side(self) -> usize {
        self.n
    }

    fn smooth(self, rhs: &[f64], x: &mut [f64], scratch: &mut [f64]) {
        let damping = (2.0 / 3.0) / (6.0 * self.scale);
        for _ in 0..2 {
            self.apply(x, scratch);
            for i in 0..x.len() {
                x[i] += damping * (rhs[i] - scratch[i]);
            }
        }
    }
}

impl Operator for Poisson3 {
    fn dimension(&self) -> usize {
        self.n.pow(3)
    }

    fn apply(&self, v: &[f64], out: &mut [f64]) {
        let n = self.n;
        assert_eq!(v.len(), self.dimension());
        assert_eq!(out.len(), v.len());
        let plane = n * n;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let i = x + y * n + z * plane;
                    let mut sum = 6.0 * v[i];
                    if x > 0 {
                        sum -= v[i - 1];
                    }
                    if x + 1 < n {
                        sum -= v[i + 1];
                    }
                    if y > 0 {
                        sum -= v[i - n];
                    }
                    if y + 1 < n {
                        sum -= v[i + n];
                    }
                    if z > 0 {
                        sum -= v[i - plane];
                    }
                    if z + 1 < n {
                        sum -= v[i + plane];
                    }
                    out[i] = sum * self.scale;
                }
            }
        }
    }
}

/// Visit nonzeros of trilinear prolongation P. Each coarse node coincides
/// with an odd-indexed interior fine node. Full weighting is P^T / 8.
fn transfer(n: usize, mut visit: impl FnMut(usize, usize, f64)) {
    let coarse = n / 2;
    let weights = [0.5, 1.0, 0.5];
    for z in 0..coarse {
        for y in 0..coarse {
            for x in 0..coarse {
                let c = x + coarse * (y + coarse * z);
                let origin = 2 * (x + n * (y + n * z));
                for (dz, wz) in weights.iter().enumerate() {
                    for (dy, wy) in weights.iter().enumerate() {
                        for (dx, wx) in weights.iter().enumerate() {
                            visit(origin + dx + n * (dy + n * dz), c, wx * wy * wz);
                        }
                    }
                }
            }
        }
    }
}

/// Symmetric geometric V-cycle with a rediscretized coarse operator.
/// Each hierarchy owns its scratch arrays and reuses them across solves.
pub struct Multigrid {
    grid: Poisson3,
    scratch: Vec<f64>,
    rhs: Vec<f64>,
    correction: Vec<f64>,
    coarse: Option<Box<Self>>,
}

impl Multigrid {
    pub fn new(grid: Poisson3) -> Result<Self, SolveError> {
        if !(grid.n + 1).is_power_of_two() {
            return Err(SolveError::Dimension);
        }
        let mut coarse = None;
        let mut count = 0;
        if grid.n > 1 {
            let next = Poisson3::new(grid.n / 2)?;
            count = next.dimension();
            coarse = Some(Box::new(Self::new(next)?));
        }
        Ok(Self {
            grid,
            scratch: vec![0.0; grid.dimension()],
            rhs: vec![0.0; count],
            correction: vec![0.0; count],
            coarse,
        })
    }

    /// One stationary multigrid iteration that preserves the supplied initial guess.
    pub fn cycle(&mut self, b: &[f64], x: &mut [f64]) {
        assert_eq!(b.len(), self.grid.dimension());
        assert_eq!(x.len(), b.len());
        let Some(coarse) = &mut self.coarse else {
            x[0] = b[0] / (6.0 * self.grid.scale);
            return;
        };
        self.grid.smooth(b, x, &mut self.scratch);
        self.grid.apply(x, &mut self.scratch);
        self.rhs.fill(0.0);
        transfer(self.grid.n, |f, c, w| {
            self.rhs[c] += (w / 8.0) * (b[f] - self.scratch[f]);
        });
        coarse.apply_inverse(&self.rhs, &mut self.correction);
        transfer(self.grid.n, |f, c, w| {
            x[f] += w * self.correction[c];
        });
        self.grid.smooth(b, x, &mut self.scratch);
    }
}

impl Preconditioner for Multigrid {
    fn apply_inverse(&mut self, b: &[f64], x: &mut [f64]) {
        x.fill(0.0);
        self.cycle(b, x);
    }
}
