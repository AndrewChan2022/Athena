//! Local constitutive updates in SI units. Stress is Kirchhoff stress
//! conjugate to the full velocity gradient per initial particle volume.
use super::Error;
use glam::{DMat3, DVec3};

#[derive(Clone, Copy, Debug)]
pub enum Law {
    Rubber,
    Snow {
        compression: f64,
        tension: f64,
        hardening: f64,
    },
    Sand {
        friction_angle: f64,
    },
    Clay {
        yield_stress: f64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub density: f64,
    pub young: f64,
    pub poisson: f64,
    pub law: Law,
}

#[derive(Clone, Copy, Debug)]
pub struct Response {
    pub elastic: DMat3,
    pub plastic_j: f64,
    pub stress: DMat3,
    pub yielded: bool,
    pub wave_speed: f64,
}

fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

// Diagonalize the symmetric left Cauchy-Green tensor by Jacobi rotations.
// Keeping the full orthonormal basis also handles repeated stretches.
fn principal(b: DMat3) -> Result<(DMat3, DVec3), Error> {
    let mut a = b;
    let mut basis = DMat3::IDENTITY;
    for _ in 0..12 {
        let mut changed = false;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let off = a.col(j)[i];
            let di = a.col(i)[i];
            let dj = a.col(j)[j];
            if off.abs() <= 1e-14 * (di.abs() + dj.abs()) {
                continue;
            }
            let q = 0.5 * (dj - di) / off;
            let t = q.signum() / (q.abs() + q.hypot(1.0));
            let c = (1.0 + t * t).sqrt().recip();
            let s = c * t;
            let mut rot = DMat3::IDENTITY;
            rot.col_mut(i)[i] = c;
            rot.col_mut(j)[j] = c;
            rot.col_mut(i)[j] = -s;
            rot.col_mut(j)[i] = s;
            a = rot.transpose() * a * rot;
            basis *= rot;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    let eigen = DVec3::new(a.x_axis.x, a.y_axis.y, a.z_axis.z);
    if !eigen.is_finite() || eigen.min_element() <= 1e-14 {
        return Err(Error::Deformation);
    }
    Ok((basis, eigen.map(|x| 0.5 * x.ln())))
}

impl Material {
    pub fn validate(self) -> Result<(), Error> {
        let valid = match self.law {
            Law::Rubber => true,
            Law::Snow {
                compression,
                tension,
                hardening,
            } => {
                positive(compression)
                    && compression < 1.0
                    && positive(tension)
                    && hardening.is_finite()
                    && hardening >= 0.0
            }
            Law::Sand {
                friction_angle,
            } => (0.0..std::f64::consts::FRAC_PI_2).contains(&friction_angle),
            Law::Clay {
                yield_stress,
            } => positive(yield_stress),
        };
        if !valid
            || !positive(self.density)
            || !positive(self.young)
            || !(-1.0..0.5).contains(&self.poisson)
            || self.poisson == -1.0
        {
            return Err(Error::Material);
        }
        Ok(())
    }

    /// Return-map an elastic trial gradient. The permanent volume ratio
    /// carries compaction history. Clay and the sand shear return are isochoric.
    pub fn update(self, trial: DMat3, plastic_j: f64) -> Result<Response, Error> {
        self.validate()?;
        let j = trial.determinant();
        if !positive(plastic_j) || !positive(j) || !trial.is_finite() {
            return Err(Error::Deformation);
        }
        let mu = self.young / (2.0 * (1.0 + self.poisson));
        let bulk = self.young / (3.0 * (1.0 - 2.0 * self.poisson));
        let lambda = bulk - 2.0 * mu / 3.0;
        let b = trial * trial.transpose();
        let mut elastic = trial;
        let mut jp = plastic_j;
        let mut hardening = 1.0;
        let mut yielded = false;
        let stress = if matches!(self.law, Law::Rubber) {
            mu * (b - DMat3::IDENTITY) + lambda * j.ln() * DMat3::IDENTITY
        } else {
            let (u, eps) = principal(b)?;
            let trace = eps.element_sum();
            let mean = DVec3::splat(trace / 3.0);
            let dev = eps - mean;
            let project = |radius: f64| {
                let norm = dev.length();
                if norm > radius {
                    mean + dev * (radius / norm)
                } else {
                    eps
                }
            };
            let projected = match self.law {
                Law::Clay {
                    yield_stress,
                } => project(yield_stress / (6.0_f64.sqrt() * mu)),
                Law::Sand {
                    friction_angle,
                } => {
                    let sin = friction_angle.sin();
                    let alpha = (2.0_f64 / 3.0).sqrt() * 2.0 * sin / (3.0 - sin);
                    if trace >= 0.0 {
                        DVec3::ZERO
                    } else {
                        project(-3.0 * bulk * trace * alpha / (2.0 * mu))
                    }
                }
                Law::Snow {
                    compression,
                    tension,
                    ..
                } => eps.clamp(DVec3::splat((-compression).ln_1p()), DVec3::splat(tension.ln_1p())),
                Law::Rubber => unreachable!(),
            };
            let correction = projected - eps;
            if correction.abs().max_element() > 1e-13 {
                elastic = u * DMat3::from_diagonal(correction.map(f64::exp)) * u.transpose() * trial;
                jp *= (-correction.element_sum()).exp();
                yielded = true;
            }
            if let Law::Snow {
                hardening: rate,
                ..
            } = self.law
            {
                hardening = (rate * (1.0 - jp)).clamp(-4.0, 4.0).exp();
            }
            let tau = 2.0 * mu * projected + DVec3::splat(lambda * projected.element_sum());
            hardening * u * DMat3::from_diagonal(tau) * u.transpose()
        };
        let wave_speed = (hardening * (lambda + 2.0 * mu) / self.density).sqrt();
        if !stress.is_finite() || !positive(jp) || !elastic.is_finite() || !positive(wave_speed) {
            return Err(Error::Deformation);
        }
        Ok(Response {
            elastic,
            plastic_j: jp,
            stress,
            yielded,
            wave_speed,
        })
    }
}

impl Material {
    pub(super) fn energy(self, response: Response) -> Result<f64, Error> {
        let f = response.elastic;
        let mu = self.young / (2.0 * (1.0 + self.poisson));
        let lambda = 2.0 * mu * self.poisson / (1.0 - 2.0 * self.poisson);
        let log_j = f.determinant().ln();
        let bulk = 0.5 * lambda * log_j * log_j;
        if matches!(self.law, Law::Rubber) {
            let norm = f.x_axis.length_squared() + f.y_axis.length_squared() + f.z_axis.length_squared();
            return Ok(mu * (0.5 * (norm - 3.0) - log_j) + bulk);
        }
        let (_, eps) = principal(f * f.transpose())?;
        let hardening = if let Law::Snow {
            hardening,
            ..
        } = self.law
        {
            (hardening * (1.0 - response.plastic_j)).clamp(-4.0, 4.0).exp()
        } else {
            1.0
        };
        Ok(hardening * (mu * eps.length_squared() + bulk))
    }
}
