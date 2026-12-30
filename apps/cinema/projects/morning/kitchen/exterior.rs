//! Sunlit courtyard seen through the kitchen sash.
use super::*;
use glam::DQuat;
use std::f64::consts::FRAC_PI_2;

fn unit(index: u32) -> f32 {
    let mut bits = index.wrapping_mul(0x9e37_79b9);
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x7feb_352d);
    bits ^= bits >> 15;
    bits as f32 / u32::MAX as f32
}

impl Kitchen {
    pub(super) fn courtyard(&mut self) {
        let limestone = paint([191, 168, 133], 0.92);
        self.block("gravel", [-21., -8., -8.2], [21., 37., 0.4], limestone);
        self.block("garden wall", [-26., -12., -4.7], [0.7, 22., 6.6], limestone);
        for i in 0..9 {
            let y = -21.75 + 2.45 * i as f64;
            self.block("coping", [-26., y, -1.28], [1., 2.42, 0.24], paint([158, 128, 96], 0.85));
        }
        self.cottage();
        let trunk = paint([78, 56, 38], 0.93);
        let shift = DVec3::new(0., -2.9, 0.);
        let base = DVec3::new(-18.6, -11.8, -8.) + shift;
        let fork = DVec3::new(-18.25, -11.45, 2.45) + shift;
        self.branch(base, fork, 0.43, trunk);
        for (i, tip) in [
            [-18.5, -11.7, 8.9],
            [-17.6, -9.85, 6.8],
            [-19.1, -12.3, 5.2],
            [-20.4, -10.6, 4.35],
            [-17.8, -10.1, 9.75],
            [-19.5, -8.75, 8.55],
        ]
        .into_iter()
        .enumerate()
        {
            let top = DVec3::from(tip) + shift;
            let elbow = fork.lerp(top, 0.48) + DVec3::new(-0.28, -0.18, 0.2);
            self.branch(fork, elbow, 0.16, trunk);
            self.branch(elbow, top, 0.09, trunk);
            self.foliage(top, Vec3::new(2.2, 2.05, 1.85), i as u32 + 7);
        }
        for i in 0..8 {
            let y = -15. + i as f64 * 2.15;
            let z = -2.35 + 1.55 * unit(i + 41) as f64;
            let centre = DVec3::new(-22.2, y, z);
            self.branch(DVec3::new(-22., y, -8.), centre, 0.18, trunk);
            self.foliage(centre, Vec3::new(2., 2.3, 2.8), 23 + i);
        }
        self.window_box();
    }

    fn branch(&mut self, base: DVec3, tip: DVec3, radius: f32, finish: Material) {
        let axis = tip - base;
        let rotation = DQuat::from_rotation_arc(DVec3::Z, axis.normalize());
        let pose = DMat4::from_rotation_translation(rotation, (base + tip) * 0.5);
        let h = axis.length() as f32 * 0.5 + 0.02;
        let mesh = solids::lathe(&[(0., -h), (radius, -h), (0.51 * radius, h), (0., h)], 12);
        self.place("branch", mesh, pose, finish);
    }

    // Cluster individual folded blades around the shoot tips. Vertex colour
    // varies with light exposure, with one shared draw per cluster.
    fn foliage(&mut self, centre: DVec3, span: Vec3, seed: u32) {
        let mut leaves = Surface::default();
        for i in 0..1650 {
            let k = seed * 100_000 + i * 12;
            let z = unit(k) * 2. - 1.;
            let r = (1. - z * z).sqrt();
            let (s, c) = (unit(k + 1) * std::f32::consts::TAU).sin_cos();
            let point = span * Vec3::new(r * c, r * s, z) * unit(k + 2).cbrt();
            let (a, b) = (unit(k + 3) * std::f32::consts::TAU).sin_cos();
            let long = Vec3::new(a, b, unit(k + 4) - 0.65) * (0.16 + 0.29 * unit(k + 5));
            let side = Vec3::new(-b, a, unit(k + 6) - 0.5) * 0.115;
            let mid = point + long * 0.52;
            let ridge = mid + 0.07 * Vec3::Z;
            let colour = [96 + (124. * unit(k + 7)) as u8, 145 + (110. * unit(k + 8)) as u8, 144, 255];
            for (u, v) in [
                (point, mid - side),
                (mid - side, point + long),
                (point + long, mid + side),
                (mid + side, point),
            ] {
                let n = (v - u).cross(ridge - u).normalize();
                let face = [u, v, ridge].map(|p| {
                    let mut vertex = Vertex::new(p, n);
                    vertex.color = colour;
                    vertex
                });
                leaves.triangle(face, [false; 3]);
            }
        }
        self.place("foliage", leaves.finish(), at(centre.to_array()), paint([151, 177, 65], 0.79));
    }

    fn window_box(&mut self) {
        let clay = paint([152, 72, 43], 0.84);
        self.block("balcony box", [-10.88, -5.35, -1.08], [1.16, 6.74, 1.28], clay);
        self.block("box lip", [-10.88, -5.35, -0.47], [1.31, 6.83, 0.2], clay);
        let stem = paint([64, 98, 39], 0.83);
        let bloom = solids::sphere_mesh(1., 12);
        for i in 0..13 {
            let y = -8.36 + 0.49 * i as f64;
            let x = -11.21 + 0.59 * unit(i + 712) as f64;
            let z = 0.22 + 0.68 * unit(i + 36) as f64;
            let tip = DVec3::new(x, y, z);
            self.branch(DVec3::new(-10.86, y, -0.44), tip, 0.029, stem);
            for j in 0..4 {
                let angle = j as f64 * 2.4 + i as f64 * 0.92;
                let root = DVec3::new(-10.86, y, -0.44).lerp(tip, 0.22 + j as f64 * 0.14);
                let pose = at(root.to_array())
                    * DMat4::from_rotation_z(angle)
                    * DMat4::from_rotation_y(-0.55)
                    * at([0.19, 0., 0.])
                    * DMat4::from_scale(DVec3::new(0.26, 0.125, 0.029));
                self.place("geranium leaf", bloom.clone(), pose, stem);
            }
            for j in 0..6 {
                let angle = j as f64 * 2.4;
                let scale = 0.082 + 0.04 * unit(i * 8 + j) as f64;
                let p = tip + DVec3::new(angle.cos(), angle.sin(), j as f64 * 0.19) * 0.119;
                let pose = at(p.to_array()) * DMat4::from_scale(DVec3::splat(scale));
                self.place("geranium", bloom.clone(), pose, paint([207, 66, 47], 0.73));
            }
        }
    }

    fn cottage(&mut self) {
        let plaster = paint([221, 179, 126], 0.94);
        let stone = paint([235, 214, 177], 0.78);
        let tile = paint([168, 71, 43], 0.82);
        let green = paint([30, 78, 73], 0.61);
        self.block("stucco", [-28.4, -0.4, -1.4], [6., 11.8, 13.2], plaster);
        self.block("cornice", [-28.4, -0.4, 5.2], [6.6, 12.1, 0.37], stone);
        for sign in [-1., 1.] {
            let pose = at([-28.4 + 1.72 * sign, -0.4, 6.02]) * DMat4::from_rotation_y(sign * 0.43);
            self.place("roof", bevel([3.86, 12.65, 0.23], 0.045), pose, tile);
            for j in 0..45 {
                let y = -6.56 + 0.28 * j as f64;
                let offset = at([0., y, 0.125]) * DMat4::from_rotation_y(FRAC_PI_2);
                let roll = solids::lathe(&[(0., -1.94), (0.12, -1.94), (0.103, 1.94), (0., 1.94)], 10);
                self.place("roof tile", roll, pose * offset, tile);
            }
        }
        self.block("chimney", [-28.24, -4.3, 7.35], [0.78, 0.86, 2.45], plaster);
        self.block("chimney cap", [-28.24, -4.3, 8.6], [0.96, 1., 0.18], tile);
        for y in [-4.36, -0.4, 3.56] {
            self.block("window surround", [-25.37, y, 2.18], [0.19, 2., 3.56], stone);
            self.block("glazing", [-25.22, y, 2.18], [0.13, 1.68, 3.24], paint([41, 65, 77], 0.14));
            self.block("divider", [-25.13, y, 2.18], [0.1, 0.068, 3.24], stone);
            self.block("crossbar", [-25.13, y, 2.18], [0.1, 1.7, 0.082], stone);
            self.block("ledge", [-25.2, y, 0.4], [0.49, 2.25, 0.16], stone);
            for side in [-1., 1.] {
                let cy = y + side * 1.35;
                self.block("shutter", [-25.22, cy, 2.18], [0.12, 0.76, 3.18], green);
                for row in 0..13 {
                    let pose =
                        at([-25.12, cy, 0.82 + row as f64 * 0.22]) * DMat4::from_rotation_y(-0.49);
                    self.place("louver", bevel([0.08, 0.61, 0.17], 0.01), pose, green);
                }
            }
        }
    }
}
