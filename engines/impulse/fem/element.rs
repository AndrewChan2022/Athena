//! Total reference geometry. Tet4 uses constant gradients, Hex8 uses a
//! trilinear map and 2 x 2 x 2 Gauss integration in the Gmsh vertex order.
use super::Error;
use glam::{DMat3, DVec3};

#[derive(Clone, Copy, Debug)]
pub enum Element {
    Tet4([usize; 4]),
    Hex8([usize; 8]),
}

impl Element {
    pub fn nodes(&self) -> &[usize] {
        match self {
            Self::Tet4(ids) => ids,
            Self::Hex8(ids) => ids,
        }
    }
}

const SIGNS: [[f64; 3]; 8] = [
    [-1., -1., -1.],
    [1., -1., -1.],
    [1., 1., -1.],
    [-1., 1., -1.],
    [-1., -1., 1.],
    [1., -1., 1.],
    [1., 1., 1.],
    [-1., 1., 1.],
];

pub(super) struct Point {
    pub gradients: [DVec3; 8],
    pub volume: f64,
}

impl Point {
    pub fn strain(&self, displacement: &[DVec3]) -> DMat3 {
        let mut gradient = DMat3::ZERO;
        for (&u, &g) in displacement.iter().zip(&self.gradients) {
            gradient += outer(u, g);
        }
        (gradient + gradient.transpose()) * 0.5
    }
}

pub(super) fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

fn shape(element: Element, p: DVec3) -> ([f64; 8], [DVec3; 8]) {
    let mut basis = [0.0; 8];
    let mut derivatives = [DVec3::ZERO; 8];
    match element {
        Element::Tet4(_) => {
            basis[..4].fill(0.25);
            derivatives[..4].copy_from_slice(&[-DVec3::ONE, DVec3::X, DVec3::Y, DVec3::Z]);
        }
        Element::Hex8(_) => {
            for (i, s) in SIGNS.iter().enumerate() {
                let sign = DVec3::from_array(*s);
                let q = DVec3::ONE + sign * p;
                basis[i] = q.x * q.y * q.z / 8.0;
                derivatives[i] = sign * DVec3::new(q.y * q.z, q.x * q.z, q.x * q.y) / 8.0;
            }
        }
    }
    (basis, derivatives)
}

fn jacobian(points: &[DVec3], derivatives: &[DVec3; 8], id: usize) -> Result<DMat3, Error> {
    let mut jac = DMat3::ZERO;
    for (&vertex, &g) in points.iter().zip(derivatives) {
        jac += outer(vertex - points[0], g);
    }
    let scale = jac.x_axis.length() * jac.y_axis.length() * jac.z_axis.length();
    if !scale.is_finite() || jac.determinant() <= 1e-12 * scale {
        return Err(Error::InvalidJacobian(id));
    }
    Ok(jac)
}

pub(super) fn integrate(
    id: usize,
    element: Element,
    nodes: &[DVec3],
    mass: &mut [f64],
    density: f64,
    quadrature: &mut Vec<Point>,
) -> Result<(), Error> {
    let ids = element.nodes();
    let mut local = [DVec3::ZERO; 8];
    for (k, &node) in ids.iter().enumerate() {
        if node >= nodes.len() || ids[..k].contains(&node) {
            return Err(Error::InvalidConnectivity(id));
        }
        local[k] = nodes[node];
    }
    let points = &local[..ids.len()];
    let mut sample = |p: DVec3, weight: f64| -> Result<(), Error> {
        let (basis, mut gradients) = shape(element, p);
        let jac = jacobian(points, &gradients, id)?;
        let volume = weight * jac.determinant();
        let inverse_transpose = jac.inverse().transpose();
        for (k, &node) in ids.iter().enumerate() {
            gradients[k] = inverse_transpose * gradients[k];
            mass[node] += density * volume * basis[k];
        }
        quadrature.push(Point {
            gradients,
            volume,
        });
        Ok(())
    };
    match element {
        Element::Tet4(_) => {
            sample(DVec3::splat(0.25), 1.0 / 6.0)?;
        }
        Element::Hex8(_) => {
            for s in SIGNS {
                let corner = DVec3::from_array(s);
                jacobian(points, &shape(element, corner).1, id)?;
                sample(corner / 3.0_f64.sqrt(), 1.0)?;
            }
        }
    }
    Ok(())
}
