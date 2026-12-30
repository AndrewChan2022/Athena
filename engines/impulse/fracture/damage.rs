//! Isotropic degradation driven by maximum principal tensile stretch.
//! The optional residual stiffness keeps a damaged static system solvable.
use glam::DMat3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Law {
    pub onset: f64,
    pub failure: f64,
    pub residual: f64,
}

impl Law {
    pub fn valid(self) -> bool {
        self.onset > 0.0
            && self.failure > self.onset
            && self.failure.is_finite()
            && (0.0..1.0).contains(&self.residual)
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct History {
    pub peak_strain: f64,
    pub damage: f64,
    /// Accumulated release of stored energy in joules at fixed deformation.
    pub released: f64,
}

fn max_stretch(f: DMat3) -> f64 {
    let b = f.transpose() * f;
    let mean = (b.x_axis.x + b.y_axis.y + b.z_axis.z) / 3.0;
    let dev = b - mean * DMat3::IDENTITY;
    let scale =
        ((dev.x_axis.length_squared() + dev.y_axis.length_squared() + dev.z_axis.length_squared())
            / 6.0)
            .sqrt();
    if scale <= 1e-14 * mean {
        return mean.sqrt();
    }
    let cosine = (0.5 * (dev * scale.recip()).determinant()).clamp(-1.0, 1.0);
    (mean + 2.0 * scale * (cosine.acos() / 3.0).cos()).sqrt()
}

impl History {
    pub(crate) fn advance(&mut self, law: Law, f: DMat3, energy: f64) -> Option<f64> {
        let extension = max_stretch(f) - 1.0;
        if !extension.is_finite() || !energy.is_finite() {
            return None;
        }
        self.peak_strain = self.peak_strain.max(extension);
        let peak = self.peak_strain.min(law.failure);
        let before = self.damage;
        if peak > law.onset {
            let d = (1.0 - law.onset / peak) / (1.0 - law.onset / law.failure);
            self.damage = self.damage.max((1.0 - law.residual) * d.min(1.0));
        }
        let increment = self.damage - before;
        self.released += increment * energy.max(0.0);
        self.released.is_finite().then_some(increment)
    }
}
