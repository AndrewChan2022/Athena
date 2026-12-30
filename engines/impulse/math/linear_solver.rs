//! Double-precision linear operators. CG requires a symmetric positive definite
//! operator and a fixed, symmetric positive definite preconditioner.
use crate::compute::cpu::dot;
pub trait Operator {
    fn dimension(&self) -> usize;
    fn apply(&self, input: &[f64], output: &mut [f64]);
}

pub trait Preconditioner {
    fn apply_inverse(&mut self, residual: &[f64], output: &mut [f64]);
}

pub struct Identity;

impl Preconditioner for Identity {
    fn apply_inverse(&mut self, residual: &[f64], output: &mut [f64]) {
        output.copy_from_slice(residual);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveError {
    Dimension,
    InvalidEntry,
    InvalidTolerance,
    NonFinite,
    NonPositiveCurvature,
    NonPositivePreconditioner,
}

#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub relative: f64,
    pub absolute: f64,
    pub max_iterations: usize,
}

impl Default for Tolerance {
    fn default() -> Self {
        Self {
            relative: 1e-8,
            absolute: 1e-12,
            max_iterations: 1000,
        }
    }
}

#[derive(Debug)]
pub struct Report {
    pub iterations: usize,
    pub initial_residual: f64,
    /// Recomputed from b - Ax, including when the iteration budget is exhausted.
    pub residual: f64,
    pub converged: bool,
}

fn finite(value: f64) -> Result<f64, SolveError> {
    if !value.is_finite() {
        return Err(SolveError::NonFinite);
    }
    Ok(value)
}

fn residual(a: &impl Operator, b: &[f64], x: &[f64], r: &mut [f64]) -> Result<f64, SolveError> {
    a.apply(x, r);
    for (ri, bi) in r.iter_mut().zip(b) {
        *ri = bi - *ri;
    }
    finite(dot(r, r).sqrt())
}

pub fn cg(a: &impl Operator, b: &[f64], x: &mut [f64], tol: Tolerance) -> Result<Report, SolveError> {
    pcg(a, &mut Identity, b, x, tol)
}

/// Uses x as an initial guess and updates it in place. A budget exit is a
/// valid approximation with converged=false. Breakdown is returned as an error.
pub fn pcg(
    a: &impl Operator,
    m: &mut impl Preconditioner,
    b: &[f64],
    x: &mut [f64],
    tol: Tolerance,
) -> Result<Report, SolveError> {
    let n = a.dimension();
    if n == 0 || b.len() != n || x.len() != n {
        return Err(SolveError::Dimension);
    }
    if !tol.relative.is_finite() || !tol.absolute.is_finite() || tol.relative < 0.0 || tol.absolute < 0.0
    {
        return Err(SolveError::InvalidTolerance);
    }
    let limit = tol.absolute.max(finite(tol.relative * dot(b, b).sqrt())?);
    let mut r = vec![0.0; n];
    let initial = residual(a, b, x, &mut r)?;
    let mut report = Report {
        iterations: 0,
        initial_residual: initial,
        residual: initial,
        converged: initial <= limit,
    };
    if report.converged || tol.max_iterations == 0 {
        return Ok(report);
    }

    let mut direction = vec![0.0; n];
    let mut work = vec![0.0; n];
    let mut previous = None;
    for step in 1..=tol.max_iterations {
        m.apply_inverse(&r, &mut work);
        let rho = finite(dot(&r, &work))?;
        if rho <= 0.0 {
            return Err(SolveError::NonPositivePreconditioner);
        }
        if let Some(last) = previous {
            let beta = finite(rho / last)?;
            for (p, z) in direction.iter_mut().zip(&work) {
                *p = z + beta * *p;
            }
        } else {
            direction.copy_from_slice(&work);
        }
        previous = Some(rho);
        a.apply(&direction, &mut work);
        let curvature = finite(dot(&direction, &work))?;
        if curvature <= 0.0 {
            return Err(SolveError::NonPositiveCurvature);
        }
        let alpha = finite(rho / curvature)?;
        for i in 0..n {
            x[i] += alpha * direction[i];
            r[i] -= alpha * work[i];
        }
        if finite(dot(&r, &r).sqrt())? <= limit || step == tol.max_iterations {
            report.iterations = step;
            report.residual = residual(a, b, x, &mut r)?;
            report.converged = report.residual <= limit;
            if report.converged || step == tol.max_iterations {
                break;
            }
            // Round-off can separate the recursive and true residuals. Restart
            // the recurrence with the measured residual in that case.
            previous = None;
        }
    }
    Ok(report)
}
