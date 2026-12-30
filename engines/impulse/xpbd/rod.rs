use super::{Kind, SoftBody};
use crate::DVec3;
use std::f64::consts::PI;

impl SoftBody {
    /// Uniform circular rod with lumped mass, axial stiffness EA/L and
    /// angular stiffness EI/L. The centerline has no twist degree of freedom.
    pub fn elastic_rod(
        start: DVec3,
        end: DVec3,
        segments: usize,
        radius: f64,
        density: f64,
        young: f64,
    ) -> Self {
        assert!(segments >= 2 && start != end);
        assert!([radius, density, young].iter().all(|n| n.is_finite() && *n > 0.0));
        let length = end.distance(start) / segments as f64;
        let area = PI * radius.powi(2);
        let moment = PI * radius.powi(4) / 4.0;
        let mass = length * density * area;
        let mut body = Self::default();
        for i in 0..=segments {
            let mut weight = mass.recip();
            if i == 0 || i == segments {
                weight *= 2.0;
            }
            body.add_point(start.lerp(end, i as f64 / segments as f64), weight);
            if i > 0 {
                body.distance(i - 1, i, length / (young * area));
            }
            if i >= 2 {
                body.constrain([i - 2, i - 1, i, i], Kind::Bend, length / (young * moment));
                body.excluded.insert((i, i - 2));
            }
        }
        body
    }
}
