//! Turned, swept and assembled objects on the counter.
use super::*;
use std::f64::consts::FRAC_PI_2;

const COUNTER: f64 = 2.36;

fn cylinder(radius: f32, height: f32) -> Mesh {
    solids::extrude(&solids::circle(radius, 48), &[], height, true)
}

impl Kitchen {
    fn faucet(&mut self) {
        let brass = Material::metal([194, 152, 95]);
        let y = 9.79;
        self.place("tap foot", cylinder(0.22, 0.12), at([5.8, y, COUNTER + 0.06]), brass);
        self.place("riser", cylinder(0.09, 1.55), at([5.8, y, COUNTER + 0.775]), brass);
        let mut bend = Surface::default();
        let point = |i: usize, j: usize| {
            let a = std::f32::consts::PI * i as f32 / 48.;
            let b = std::f32::consts::TAU * j as f32 / 24.;
            let radial = Vec3::new(0., a.cos(), a.sin());
            let normal = radial * b.cos() + Vec3::X * b.sin();
            Vertex::new(radial * 0.58 + normal * 0.09, normal)
        };
        for i in 0..48 {
            for j in 0..24 {
                bend.quad([point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1)]);
            }
        }
        self.place("gooseneck", bend.finish(), at([5.8, y - 0.58, COUNTER + 1.55]), brass);
        self.place("spout", cylinder(0.112, 0.33), at([5.8, y - 1.16, COUNTER + 1.39]), brass);
        for x in [5.05, 6.55] {
            self.place("valve", cylinder(0.136, 0.36), at([x, y, COUNTER + 0.18]), brass);
            self.block("lever", [x, y, COUNTER + 0.36], [0.5, 0.12, 0.11], brass);
        }
    }

    fn jar(&mut self, x: f64, y: f64, scale: f64, finish: Material) {
        let pose = at([x, y, COUNTER]) * DMat4::from_scale(DVec3::splat(scale));
        let jar = solids::lathe(
            &[
                (0., 0.),
                (0.63, 0.),
                (0.72, 0.022),
                (0.75, 0.08),
                (0.75, 0.16),
                (0.73, 0.18),
                (0.73, 1.54),
                (0.75, 1.57),
                (0.75, 1.61),
                (0., 1.61),
            ],
            80,
        );
        self.place("canister", jar, pose, finish);
        let lid = solids::lathe(
            &[
                (0., 1.615),
                (0.754, 1.615),
                (0.767, 1.64),
                (0.76, 1.725),
                (0.7, 1.78),
                (0.15, 1.8),
                (0.12, 1.87),
                (0.17, 1.94),
                (0.13, 2.),
                (0., 2.01),
            ],
            64,
        );
        self.place("turned lid", lid, pose, paint([108, 61, 33], 0.42));
        self.place(
            "rim",
            cylinder(0.739, 0.027),
            pose * at([0., 0., 0.255]),
            Material::metal([206, 166, 96]),
        );
    }

    pub(super) fn dress(&mut self) {
        self.faucet();
        self.basil();
        self.towel();
        let tin = Material {
            roughness: 0.36,
            ..Material::metal([136, 146, 143])
        };
        if self.view == Viewpoint::Tabletop {
            self.jar(-3.66, 8.92, 1.43, paint([75, 96, 91], 0.53));
        } else {
            self.jar(-3.66, 8.92, 1.43, tin);
        }
        self.jar(-5.69, 8.15, 0.86, paint([174, 148, 96], 0.37));
        self.jar(-7., 8.57, 0.68, paint([112, 139, 123], 0.36));
        let glaze = paint([44, 90, 115], 0.21);
        let pose = at([-0.85, 8.15, COUNTER])
            * DMat4::from_rotation_z(0.24)
            * DMat4::from_scale(DVec3::splat(1.12));
        self.place("glazed mug", super::super::still_life::cup(), pose, glaze);
        self.place("mug handle", super::super::still_life::handle(), pose, glaze);
        self.place("tea", cylinder(0.487, 0.008), pose * at([0., 0., 0.824]), paint([61, 29, 10], 0.12));
        let fruit = solids::sphere_mesh(1., 48);
        self.place(
            "apricot",
            fruit.clone(),
            at([1.14, 8.04, COUNTER + 0.364]) * DMat4::from_scale(DVec3::new(0.44, 0.417, 0.365)),
            paint([212, 128, 61], 0.63),
        );
        self.place(
            "stem",
            cylinder(0.027, 0.115),
            at([1.14, 8.04, COUNTER + 0.76]) * DMat4::from_rotation_y(0.37),
            paint([80, 64, 33], 0.6),
        );
        let board = paint([161, 106, 61], 0.55);
        for (x, height, width, angle) in [(3.89, 2.64, 1.66, 0.14), (-7.9, 3.72, 2.07, 0.22)] {
            let back = 10.08 - 0.5 * height * f64::sin(angle);
            let rise = 0.5 * height * angle.cos() + 0.08 * angle.sin();
            let pose = at([x, back, COUNTER + rise]) * DMat4::from_rotation_x(FRAC_PI_2 + angle);
            let profile = solids::rounded_rect(glam::Vec2::new(width * 0.5, height as f32 * 0.5), 0.22);
            let paddle = solids::extrude(&profile, &[], 0.16, true);
            self.place("bread board", paddle, pose, board).optics = Some(Bsdf::FiguredWood {
                spacing: 0.12,
            });
        }
        let bowl = solids::lathe(
            &[
                (0., 0.),
                (0.51, 0.),
                (0.52, 0.08),
                (0.75, 0.19),
                (0.94, 0.44),
                (1., 0.71),
                (0.975, 0.73),
                (0.931, 0.686),
                (0.85, 0.44),
                (0.6, 0.225),
                (0., 0.174),
            ],
            64,
        );
        self.place("stoneware bowl", bowl, at([8.45, 8.34, COUNTER]), paint([214, 192, 149], 0.25));
        for (x, y, z, color) in [
            (8.12, 8., 0.6, [164, 52, 25]),
            (8.74, 8.12, 0.63, [219, 151, 49]),
            (8.37, 8.66, 0.66, [142, 150, 52]),
            (8.44, 8.27, 1.09, [190, 66, 37]),
        ] {
            self.place(
                "fruit",
                fruit.clone(),
                at([x, y, COUNTER + z]) * DMat4::from_scale(DVec3::splat(0.338)),
                paint(color, 0.41),
            );
        }
    }
}

// Folded tea towel with a curved hem over the table edge. Build the
// tangent frame from the same drape as the positions.
fn fabric(u: f32, length: f32) -> Vec3 {
    let wave = (15. * u + 1.6 * length).sin() + 0.39 * (31. * u - 2. * length).cos();
    let hem = 0.019 + 0.018 * wave + 0.07 * (-80. * (u - 0.63).powi(2)).exp();
    let x = 3.4 + u * 2.05 + 0.084 * length;
    if length < 0. {
        return Vec3::new(x, -4.88 - length, 0.036 + hem);
    }
    let angle = (length / 0.162).min(std::f32::consts::FRAC_PI_2);
    let extra = (length - angle * 0.162).max(0.);
    let radius = 0.162 + hem;
    Vec3::new(x, -4.88 - radius * angle.sin(), -0.126 + radius * angle.cos() - extra)
}

impl Kitchen {
    fn towel(&mut self) {
        let point = |i: usize, j: usize| {
            let u = i as f32 / 96.;
            let t = j as f32 / 20. - 3.5;
            let du = fabric(u + 0.001, t) - fabric(u - 0.001, t);
            let dt = fabric(u, t + 0.001) - fabric(u, t - 0.001);
            let mut vertex = Vertex::new(fabric(u, t), dt.cross(du).normalize());
            let edge = i.min(96 - i);
            if (6..=8).contains(&edge) || edge == 12 {
                vertex.color = [55, 94, 118, 255];
            }
            vertex
        };
        let mut cloth = Surface::default();
        for i in 0..96 {
            for j in 0..109 {
                cloth.quad([point(i, j), point(i, j + 1), point(i + 1, j + 1), point(i + 1, j)]);
            }
        }
        self.place("striped linen", cloth.finish(), DMat4::IDENTITY, paint([216, 210, 187], 0.93));
    }

    fn basil(&mut self) {
        let base = at([2.52, 8.92, COUNTER]);
        let pot = solids::lathe(
            &[
                (0., 0.),
                (0.32, 0.),
                (0.46, 0.64),
                (0.49, 0.65),
                (0.49, 0.81),
                (0.426, 0.81),
                (0.412, 0.69),
                (0., 0.69),
            ],
            48,
        );
        self.place("terracotta", pot, base, paint([152, 74, 51], 0.74));
        self.place("soil", cylinder(0.41, 0.03), base * at([0., 0., 0.7]), paint([49, 31, 19], 0.9));
        let mut leaves = Surface::default();
        for i in 0..9 {
            let azimuth = i as f64 * 2.39996;
            let height = 1.3 - 0.061 * i as f64;
            let axis = DMat4::from_rotation_z(azimuth) * DMat4::from_rotation_y(0.095 * i as f64);
            let root = base * at([0., 0., 0.70]) * axis;
            self.place(
                "basil stem",
                cylinder(0.016, height as f32),
                root * at([0., 0., height * 0.5]),
                paint([81, 114, 38], 0.81),
            );
            for j in 0..6 {
                let t = j as f64 / 5.;
                let pose = axis
                    * at([0., 0., height * (0.38 + 0.62 * t)])
                    * DMat4::from_rotation_z(2.65 * j as f64 + azimuth);
                let leaf = |u: f32, v: f32| {
                    let width = (std::f32::consts::PI * u).sin().max(0.).powf(0.67);
                    let arch = (0.2 + 0.085 * t as f32) * u - 0.29 * u * u;
                    let z = arch - 0.06 * v.abs() * width;
                    let length = 0.52 - 0.16 * t as f32;
                    let point = Vec3::new(length * u, 0.143 * v * width, z);
                    pose.transform_point3(point.as_dvec3()).as_vec3() + 0.7 * Vec3::Z
                };
                for k in 0..9 {
                    let a = k as f32 / 9.;
                    let b = (k + 1) as f32 / 9.;
                    for side in [-1., 1.] {
                        let mut corners = [leaf(a, 0.), leaf(b, 0.), leaf(b, side), leaf(a, side)];
                        if side < 0. {
                            corners.reverse();
                        }
                        if k == 0 || k == 8 {
                            let section = if k == 0 {
                                b
                            } else {
                                a
                            };
                            let mut tri = [leaf(a, 0.), leaf(b, 0.), leaf(section, side)];
                            if side < 0. {
                                tri.swap(1, 2);
                            }
                            let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]).normalize();
                            leaves.triangle(tri.map(|p| Vertex::new(p, normal)), [true; 3]);
                        } else {
                            leaves.flat(corners);
                        }
                    }
                }
            }
        }
        self.place("basil", leaves.finish(), base, paint([75, 128, 46], 0.53));
    }
}
