//! Unit-length cantilever, square section 0.1 m, clamped at x=0. The
//! tip load is integrated with bilinear face weights over the x=1 face.
use athena_impulse::{
    DVec3,
    fem::{Boundary, Elastic, Element, Model, Solution},
    math::Tolerance,
};

pub struct Beam {
    pub model: Model,
    pub support: Vec<Boundary>,
    pub loads: Vec<DVec3>,
    pub reference: f64,
}

impl Beam {
    pub fn new(n: usize) -> Self {
        let material = Elastic {
            young: 1.0e7,
            poisson: 0.0,
            density: 1000.0,
        };
        let force = 1.0;
        let side: f64 = 0.1;
        let length: f64 = 1.0;
        let inertia = side.powi(4) / 12.0;
        let reference = force * length.powi(3) / (3.0 * material.young * inertia);
        let nx = 10 * n;
        let stride = nx + 1;
        let layer = stride * (n + 1);
        let mut points = Vec::new();
        let mut cells = Vec::new();
        let mut loads = Vec::new();
        let mut support = Vec::new();
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=nx {
                    let a = points.len();
                    points.push(DVec3::new(
                        length * i as f64 / nx as f64,
                        side * j as f64 / n as f64,
                        side * k as f64 / n as f64,
                    ));
                    let mut load = DVec3::ZERO;
                    if i == 0 {
                        support.extend(Boundary::fixed(a));
                    }
                    if i == nx {
                        let count = |index| usize::from(index > 0) + usize::from(index < n);
                        load.z = -force * (count(j) * count(k)) as f64 / (4 * n * n) as f64;
                    }
                    loads.push(load);
                    if i < nx && j < n && k < n {
                        let b = a + layer;
                        cells.push(Element::Hex8([
                            a,
                            a + 1,
                            a + 1 + stride,
                            a + stride,
                            b,
                            b + 1,
                            b + 1 + stride,
                            b + stride,
                        ]));
                    }
                }
            }
        }
        let model = Model::new(points, cells, material).unwrap();
        Self {
            model,
            support,
            loads,
            reference,
        }
    }

    pub fn solve(&self) -> Solution {
        self.model
            .solve_static(
                &self.loads,
                &self.support,
                Tolerance {
                    relative: 1e-8,
                    max_iterations: 3000,
                    ..Tolerance::default()
                },
            )
            .unwrap()
    }

    pub fn tip(&self, displacement: &[DVec3]) -> f64 {
        self.loads.iter().zip(displacement).map(|(load, u)| load.dot(*u)).sum()
    }
}
