//! Optical coefficients for condensed wax spheres in air. Build once on
//! the CPU, then index by the condensed fraction of each moving parcel.
use glam::DVec2;
use std::f64::consts::PI;

const INDEX: f64 = 1.43;
const BANDS_NM: [f64; 3] = [625., 545., 460.];
const STEPS: usize = 64;

// Complex ratio P / (P - i Q) for real Riccati-Bessel functions.
fn coefficient(p: f64, q: f64) -> DVec2 {
    DVec2::new(p, q) * (p / (p * p + q * q))
}

// Non-absorbing Mie sphere. Return the scattering efficiency and
// first angular moment. The recurrence depth covers the LUT's x < 12.
fn sphere(index: f64, x: f64) -> (f64, f64) {
    if x < 0.03 {
        let ratio = (index * index - 1.) / (index * index + 2.);
        return (8. / 3. * x.powi(4) * ratio * ratio, 0.);
    }
    let terms = (x + 4. * x.cbrt() + 2.).ceil() as usize;
    let mut derivative = [0_f64; 56];
    for n in (1..derivative.len()).rev() {
        let factor = n as f64 / (index * x);
        derivative[n - 1] = factor - 1. / (derivative[n] + factor);
    }
    let mut last = DVec2::new(x.sin(), x.cos());
    let mut current = last / x + DVec2::new(-x.cos(), x.sin());
    let mut previous_a = DVec2::ZERO;
    let mut previous_b = DVec2::ZERO;
    let mut power = 0.;
    let mut moment = 0.;
    for (order, &d) in derivative.iter().enumerate().take(terms + 1).skip(1) {
        let n = order as f64;
        let electric = (d / index + n / x) * current - last;
        let magnetic = (d * index + n / x) * current - last;
        let a = coefficient(electric.x, electric.y);
        let b = coefficient(magnetic.x, magnetic.y);
        power += (2. * n + 1.) * (a.length_squared() + b.length_squared());
        moment += (n - 1.) * (n + 1.) / n * (previous_a.dot(a) + previous_b.dot(b));
        moment += (2. * n + 1.) / (n * (n + 1.)) * a.dot(b);
        let next = (2. * n + 1.) / x * current - last;
        last = current;
        current = next;
        previous_a = a;
        previous_b = b;
    }
    (2. * power / (x * x), 2. * moment / power)
}

// Integrate the mass distribution in log diameter. At fixed droplet
// number, radius grows with the cube root of the condensed mass fraction.
// Cross section divided by droplet mass is proportional to Q / diameter.
fn population(liquid: f64) -> [f64; 4] {
    if liquid <= 0. {
        return [0.; 4];
    }
    let mut sums = [0.; 4];
    let mut total = 0.;
    for bin in -16..=16 {
        let z = bin as f64 / 5.;
        let weight = (-0.5 * z * z).exp();
        let diameter = 565. * (0.30 * z).exp() * liquid.cbrt();
        total += weight;
        for (band, wavelength) in BANDS_NM.iter().enumerate() {
            let (q, g) = sphere(INDEX, PI * diameter / wavelength);
            let cross_section = weight * q / diameter;
            sums[band] += cross_section;
            sums[3] += g * cross_section;
        }
    }
    sums[3] /= sums[0] + sums[1] + sums[2];
    for value in &mut sums[..3] {
        *value /= total;
    }
    sums
}

// Per unit condensed tracer, normalized to the strongest fully grown
// band. A separate scene scale converts tracer density to inverse length.
pub(super) fn table() -> Vec<[f32; 4]> {
    let [r, g, b, _] = population(1.);
    let reference = r.max(g).max(b);
    let mut rows = Vec::with_capacity(STEPS + 1);
    for step in 0..=STEPS {
        let [r, g, b, phase] = population(step as f64 / STEPS as f64);
        rows.push([
            (r / reference) as f32,
            (g / reference) as f32,
            (b / reference) as f32,
            phase as f32,
        ]);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wax_mie_efficiency_and_phase() {
        let (efficiency, cosine) = sphere(1.5, 2.);
        assert!((efficiency - 1.79841816).abs() < 1e-7);
        assert!((cosine - 0.62595315).abs() < 1e-7);
        let (small, _) = sphere(INDEX, 0.01);
        let (large, _) = sphere(INDEX, 0.02);
        assert!((large / small - 16.).abs() < 1e-8);
        let lut = table();
        assert_eq!(lut[0], [0.; 4]);
        for row in &lut[1..] {
            for &value in &row[..3] {
                assert!(value.is_finite() && value > 0.);
            }
            assert!((0.0..1.).contains(&row[3]));
        }
        println!("Half and fully condensed wax {:?} {:?}", lut[32], lut[64]);
    }
}
