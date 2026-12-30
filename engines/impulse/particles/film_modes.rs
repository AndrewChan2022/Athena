//! Small-amplitude radial capillary waves on a closed film in air.
//! The low-order axial mode remains in BubbleDynamics.
use super::{FilmFlow, TAU};
use glam::DVec3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CapillaryShape {
    axes: [DVec3; 3],
    amplitude: [f64; 3],
    scale: f64,
    // Each active neighbor clips the surface to p dot x <= 1.
    caps: [DVec3; 12],
    quadratic: [DVec3; 12],
    bridge: DVec3,
    recoil: f64,
}

impl Default for CapillaryShape {
    fn default() -> Self {
        Self {
            axes: [DVec3::X, DVec3::Y, DVec3::Z],
            amplitude: [0.; 3],
            scale: 1.,
            caps: [DVec3::ZERO; 12],
            quadratic: [DVec3::ZERO; 12],
            bridge: DVec3::ZERO,
            recoil: 0.,
        }
    }
}

impl CapillaryShape {
    // Distinct degrees are orthogonal even with different polar axes.
    // Return the radial graph and its analytic spherical gradient.
    fn graph(self, n: DVec3) -> (f64, DVec3) {
        if self.bridge != DVec3::ZERO {
            // Radial union of relaxing equal lobes with a rounded waist.
            let t = self.bridge.dot(n);
            let b = self.bridge.length_squared();
            let root = (1. - b + t * t).sqrt();
            let seam = (t * t + 0.0025 * b).sqrt();
            let slope = t * (root.recip() + seam.recip());
            let p2 = 0.5 * (3. * t * t / b - 1.);
            let radius = root + seam + self.recoil * p2;
            let derivative = slope + 3. * self.recoil * t / b;
            return (radius, derivative * (self.bridge - t * n));
        }
        let [a, b, c] = self.amplitude;
        let [i, j, k] = self.axes;
        let x = i.dot(n);
        let y = j.dot(n);
        let z = k.dot(n);
        let h = 1. + a * x * (5. * x * x - 3.) / 2.
            + b * (y * y * (35. * y * y - 30.) + 3.) / 8.
            + c * z * (z * z * (63. * z * z - 70.) + 15.) / 8.;
        let gradient = i * (a * (15. * x * x - 3.) / 2.)
            + j * (b * y * (35. * y * y - 15.) / 2.)
            + k * (c * (z * z * (315. * z * z - 210.) + 15.) / 8.);
        (h, gradient - n * gradient.dot(n))
    }

    fn normalize_volume(&mut self) {
        if self.bridge != DVec3::ZERO {
            let b = self.bridge.length_squared();
            let mut integral = 0.;
            for i in 0..256 {
                let t = (f64::from(i) + 0.5) / 256.;
                let radius = (1. - b + t * t * b).sqrt() + ((t * t + 0.0025) * b).sqrt()
                    + self.recoil * 0.5 * (3. * t * t - 1.);
                integral += radius.powi(3);
            }
            self.scale = (256. / integral).cbrt();
            return;
        }
        // The cube of the radial graph has degree <= 15. A 16-longitude
        // trapezoid and eight Gauss-Legendre ordinates integrate it exactly.
        let mut mean_cube = 0.;
        for (z, w) in [
            (0.1834346424956498_f64, 0.362683783378362),
            (0.525532409916329, 0.3137066458778873),
            (0.7966664774136267, 0.2223810344533745),
            (0.9602898564975363, 0.1012285362903763),
        ] {
            let r = (1. - z * z).sqrt();
            for i in 0..16 {
                let (s, c) = (TAU * f64::from(i) / 16.).sin_cos();
                for sign in [-1., 1.] {
                    let n = DVec3::new(r * c, r * s, sign * z);
                    mean_cube += w * self.graph(n).0.powi(3) / 32.;
                }
            }
        }
        self.scale = mean_cube.cbrt().recip();
    }

    /// Point and oriented area vector on the unit reference sphere.
    /// Transform the vector by det(A) A^-T under further anisotropic scale.
    pub fn surface(self, n: DVec3) -> (DVec3, DVec3) {
        let (h, grad) = self.graph(n);
        let (radius, gradient) = self.clip(n, h * self.scale, grad * self.scale);
        let point = n * radius;
        (point, (point - gradient) * radius)
    }

    fn clip(&self, n: DVec3, mut radius: f64, mut grad: DVec3) -> (f64, DVec3) {
        for (i, cap) in self.caps.iter().copied().enumerate() {
            if cap == DVec3::ZERO {
                break;
            }
            (radius, grad) = Self::plane(cap, self.quadratic[i], n, radius, grad);
        }
        (radius, grad)
    }

    fn plane(cap: DVec3, quadratic: DVec3, n: DVec3, radius: f64, grad: DVec3) -> (f64, DVec3) {
        let cosine = cap.dot(n);
        if cosine <= 0. {
            return (radius, grad);
        }
        // Solve q r² + c r = 1 for the first positive intersection.
        let qn = quadratic * n;
        let q = qn.dot(n);
        let discriminant = cosine * cosine + 4. * q;
        if discriminant <= 1e-12 {
            return (radius, grad);
        }
        let limit = 2. / (cosine + discriminant.sqrt());
        let width = 0.025;
        if limit > radius + width {
            return (radius, grad);
        }
        let weight = (0.5 + 0.5 * (radius - limit) / width).clamp(0., 1.);
        let height = radius + weight * (limit - radius) - width * weight * (1. - weight);
        let normal = cap + 2. * limit * qn;
        let slope = (n - normal / normal.dot(n)) * limit;
        (height, grad.lerp(slope, weight))
    }

    pub(super) fn has_planes(self) -> bool {
        self.caps[0] != DVec3::ZERO
    }

    pub(super) fn flatten(mut self, cap: DVec3) -> Self {
        self.caps[0] = cap;
        self.normalize_volume();
        self.restore_volume();
        self
    }

    pub(super) fn constrained(mut self, caps: &[(DVec3, DVec3)], bridge: DVec3, recoil: f64) -> Self {
        self.bridge = bridge;
        self.recoil = recoil;
        self.caps = [DVec3::ZERO; 12];
        self.quadratic = [DVec3::ZERO; 12];
        for (i, &(linear, square)) in caps.iter().enumerate() {
            self.caps[i] = linear;
            self.quadratic[i] = square;
        }
        self.normalize_volume();
        self.restore_volume();
        self
    }

    fn restore_volume(&mut self) {
        if self.caps[0] == DVec3::ZERO {
            return;
        }
        // Integrate only the missing cap. Restore gas volume by expanding
        // the free surface, while keeping the contact plane fixed.
        let base = self.scale;
        for _ in 0..5 {
            let mut loss = 0.;
            for i in 0..768 {
                let z = (f64::from(i) + 0.5) / 384. - 1.;
                let r = (1. - z * z).sqrt();
                let (s, c) = (f64::from(i) * 2.399963229728653).sin_cos();
                let n = DVec3::new(r * c, r * s, z);
                let radius = self.graph(n).0 * self.scale;
                let clipped = self.clip(n, radius, DVec3::ZERO).0;
                loss += radius.powi(3) - clipped.powi(3);
            }
            self.scale = base * (1. + loss / 768.).cbrt();
        }
    }

    pub fn bound(self) -> f64 {
        if self.bridge != DVec3::ZERO {
            return self.scale * (1. + 1.002 * self.bridge.length() + self.recoil.abs());
        }
        self.scale * (1. + self.amplitude.into_iter().map(f64::abs).sum::<f64>())
    }

    pub fn interpolate(self, end: Self, fraction: f64) -> Self {
        assert_eq!(self.axes, end.axes);
        assert!((0.0..=1.0).contains(&fraction));
        if fraction == 0. {
            return self;
        }
        if fraction == 1. {
            return end;
        }
        let mut shape = self;
        for i in 0..3 {
            shape.amplitude[i] += fraction * (end.amplitude[i] - self.amplitude[i]);
        }
        shape.bridge = self.bridge.lerp(end.bridge, fraction);
        shape.recoil = self.recoil + fraction * (end.recoil - self.recoil);
        // Match persistent neighbors by their normals. Newly appearing
        // planes interpolate from outside the unconstrained surface.
        let mut remaining = end.caps;
        let tangent = |cap: DVec3| {
            cap.normalize_or_zero() / (self.bound().max(end.bound()) + 0.03)
        };
        let mut count = 0;
        for (i, start) in self.caps.into_iter().enumerate() {
            if start == DVec3::ZERO {
                break;
            }
            let mut target = tangent(start);
            let mut q = DVec3::ZERO;
            if let Some(j) = remaining.iter().position(|v| {
                v.normalize_or_zero().dot(start.normalize()) > 0.94
            }) {
                target = remaining[j];
                q = end.quadratic[j];
                remaining[j] = DVec3::ZERO;
            }
            shape.quadratic[count] = self.quadratic[i].lerp(q, fraction);
            shape.caps[count] = start.lerp(target, fraction);
            count += 1;
        }
        for (j, cap) in remaining.into_iter().enumerate() {
            if cap != DVec3::ZERO && count < shape.caps.len() {
                shape.quadratic[count] = end.quadratic[j] * fraction;
                shape.caps[count] = tangent(cap).lerp(cap, fraction);
                count += 1;
            }
        }
        shape.normalize_volume();
        shape.restore_volume();
        shape
    }
}

pub(super) struct Waves {
    pub shape: CapillaryShape,
    rate: [f64; 3],
    inertia: [f64; 3],
    stiffness: [f64; 3],
}

impl Waves {
    pub fn new(flow: &FilmFlow, gas: super::Gas, axes: [DVec3; 3], amplitude: [f64; 3]) -> Self {
        assert!(axes.iter().all(|v| {
            v.is_normalized()
        }));
        assert!(amplitude.iter().all(|a| {
            a.abs() <= 0.06
        }));
        let mut shape = CapillaryShape {
            axes,
            amplitude,
            scale: 1.,
            caps: [DVec3::ZERO; 12],
            quadratic: [DVec3::ZERO; 12],
            bridge: DVec3::ZERO,
            recoil: 0.,
        };
        shape.normalize_volume();
        let radius = flow.parameters.radius;
        let film_mass = flow.parameters.density * flow.liquid_volume() / (2. * TAU * radius * radius);
        let mut inertia = [0.; 3];
        let mut stiffness = [0.; 3];
        for (i, l) in [3., 4., 5.].into_iter().enumerate() {
            // Gas added mass on both sides plus the coating mass per area.
            inertia[i] = (film_mass + gas.density * radius * (1. / l + 1. / (l + 1.))) * radius;
            stiffness[i] = 2. * gas.tension * (l - 1.) * (l + 2.) / radius;
        }
        Self {
            shape,
            rate: [0.; 3],
            inertia,
            stiffness,
        }
    }

    pub fn advance(&mut self, dt: f64, pressure: [f64; 3], damping: f64) {
        for (i, load) in pressure.into_iter().enumerate() {
            assert!(load.is_finite());
            let omega = (self.stiffness[i] / self.inertia[i]).sqrt();
            let steps = (dt * omega / 0.2).ceil().max(1.) as usize;
            let h = dt / steps as f64;
            for _ in 0..steps {
                let force = load - self.stiffness[i] * self.shape.amplitude[i];
                self.rate[i] += h * force / self.inertia[i];
                self.rate[i] /= 1. + h * damping;
                self.shape.amplitude[i] += h * self.rate[i];
                assert!(self.shape.amplitude[i].abs() < 0.2, "outside small-wave regime");
            }
        }
        self.shape.normalize_volume();
    }
}

impl FilmFlow {
    pub(super) fn apply_waves(&mut self, axes: DVec3, shape: CapillaryShape) {
        let scale = axes / self.parameters.radius;
        let determinant = scale.x * scale.y * scale.z;
        for (ratio, &n) in self.inverse_area_ratio.iter_mut().zip(&self.directions) {
            let (_, area) = shape.surface(n);
            *ratio = 1. / (determinant * (area / scale).length());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capillary_geometry_preserves_volume_and_differential_normals() {
        let mut shape = CapillaryShape {
            axes: [DVec3::X, DVec3::Y, DVec3::ONE.normalize()],
            caps: [DVec3::ZERO; 12],
            quadratic: [DVec3::ZERO; 12],
            bridge: DVec3::ZERO,
            recoil: 0.,
            amplitude: [0.06, -0.034, 0.05],
            scale: 1.,
        };
        shape.normalize_volume();
        let mut volume = 0.;
        for i in 0..24000 {
            let z = (f64::from(i) + 0.5) / 12000. - 1.;
            let r = (1. - z * z).sqrt();
            let (s, c) = (f64::from(i) * 2.399963229728653).sin_cos();
            let n = DVec3::new(r * c, r * s, z);
            let (point, area) = shape.surface(n);
            let d = n.any_orthonormal_vector() * 1e-5;
            let tangent = shape.surface((n + d).normalize()).0 - shape.surface((n - d).normalize()).0;
            assert!(area.dot(point) > 0. && area.dot(tangent.normalize()).abs() < 1e-7);
            assert!(point.length() <= shape.bound());
            volume += point.length().powi(3);
        }
        assert!((volume / 24000. - 1.).abs() < 2e-6);
    }
}
