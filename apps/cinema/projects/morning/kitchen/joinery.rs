//! Cabinet construction, sink opening, dining table and window joinery.
use super::*;

impl Kitchen {
    pub(super) fn shell(&mut self) {
        let wall = paint([114, 107, 93], 0.88);
        let trim = paint([180, 176, 158], 0.49);
        let sage = paint([78, 100, 86], 0.8);
        self.block("plaster", [0., 10.6, 0.], [20.4, 0.4, 29.], sage);
        self.block("wall", [10.2, -0.3, 0.], [0.4, 21.4, 29.], wall);
        self.block("wall", [0., -11.2, 0.], [20.4, 0.4, 29.], paint([219, 218, 201], 0.91));
        self.block("ceiling", [0., -0.3, 14.2], [20., 21.4, 0.4], trim);
        self.block("floor", [0., -0.3, -13.7], [20., 21.4, 0.4], paint([86, 67, 49], 0.65));
        // Left wall has a real rough opening, from y=-8.75 to -1.95.
        for (y, span) in [(-9.875, 2.25), (4.225, 12.35)] {
            self.block("window wall", [-10.2, y, 0.], [0.4, span, 29.], wall);
        }
        self.block("apron wall", [-10.2, -5.35, -7.475], [0.4, 6.8, 14.05], wall);
        self.block("lintel", [-10.2, -5.35, 11.25], [0.4, 6.8, 6.2], wall);
        self.block("window sill", [-9.86, -5.35, -0.46], [0.88, 7.36, 0.18], trim);
        for y in [-8.75, -1.95] {
            self.block("casing", [-9.96, y, 3.85], [0.22, 0.27, 8.64], trim);
        }
        // The inward return breaks the direct beam on the rear cabinets.
        self.block("window reveal", [-9.34, -1.89, 4.], [1.38, 0.21, 9.1], wall);
        self.block("sash", [-10.08, -5.35, 3.85], [0.11, 0.115, 8.6], trim);
        for z in [2.42, 5.28] {
            self.block("muntin", [-10.08, -5.35, z], [0.12, 6.8, 0.12], trim);
        }
    }

    pub(super) fn table(&mut self) {
        let walnut = paint([99, 62, 36], 0.51);
        for i in 0..6 {
            let tint = [193, 200, 204, 196, 201, 204][i];
            let finish = if self.view == Viewpoint::Tabletop {
                paint([tint - 25, tint - 56, tint - 85], 0.58)
            } else {
                paint([tint, tint - 34, tint - 69], 0.65)
            };
            let plank = self.block(
                "oak plank",
                [0., -4.22 + i as f64 * 1.51, -0.24],
                [13.6, 1.506, 0.48],
                finish,
            );
            plank.optics = Some(Bsdf::Oak {
                transported: false,
            });
        }
        for x in [-5.87, 5.87] {
            self.block("apron", [x, -0.45, -1.13], [0.32, 7.3, 1.3], walnut);
            for y in [-4.1, 3.2] {
                self.block("table leg", [x, y, -6.99], [0.67, 0.67, 13.02], walnut);
            }
        }
        for y in [-4.1, 3.2] {
            self.block("apron", [0., y, -1.13], [11.6, 0.32, 1.3], walnut);
        }
    }

    fn door(&mut self, x: f64, top: f64, height: f32, width: f32, color: Material) {
        let center = top - 0.5 * f64::from(height);
        self.block("recessed panel", [x, 7.15, center], [width, 0.16, height], color);
        for sign in [-1., 1.] {
            let dx = sign * f64::from(width - 0.26) * 0.5;
            self.block("stile", [x + dx, 7.025, center], [0.26, 0.09, height], color);
            let dz = sign * f64::from(height - 0.26) * 0.5;
            self.block("rail", [x, 7.025, center + dz], [width - 0.52, 0.09, 0.26], color);
        }
        let brass = Material::metal([119, 86, 49]);
        let socket = solids::lathe(
            &[
                (0., 0.),
                (0.106, 0.),
                (0.072, 0.052),
                (0.047, 0.148),
                (0.121, 0.19),
                (0.114, 0.24),
                (0., 0.269),
            ],
            32,
        );
        let offset = if x < 0. {
            -0.97
        } else {
            0.97
        };
        let pose =
            at([x + offset, 7.066, top - 0.48]) * DMat4::from_rotation_x(std::f64::consts::FRAC_PI_2);
        self.place("brass pull", socket, pose, brass);
    }

    pub(super) fn cabinets(&mut self) {
        let enamel = paint([42, 65, 55], 0.41);
        let inset = paint([36, 49, 38], 0.64);
        let tile = paint([86, 97, 81], 0.34);
        let timber = paint([103, 66, 38], 0.48);
        self.block("carcass", [0., 8.8, -6.61], [19.94, 3.1, 13.70], inset);
        self.block("under counter", [-2.85, 8.8, 1.105], [14.22, 3.1, 1.73], inset);
        self.block("under counter", [8.65, 8.8, 1.105], [2.62, 3.1, 1.73], inset);
        for i in 0..6 {
            let x = (i as f64 - 2.5) * 3.32;
            self.door(x, 1.94, 2.10, 3.275, enamel);
            self.door(x, -0.218, 12.52, 3.275, enamel);
            self.door(x, 13.92, 5.62, 3.275, enamel);
        }
        self.block("wall cabinet", [0., 8.81, 11.13], [19.94, 3.12, 5.71], inset);
        self.block("cornice", [0., 8.57, 8.23], [19.98, 3.41, 0.21], timber);
        for row in 0..6 {
            for col in 0..10 {
                let x = 2. * col as f64 - 9.;
                let z = 2.86 + row as f64 * 0.968;
                self.block("tile", [x, 10.34, z], [1.97, 0.084, 0.945], tile);
            }
        }
        // Continuous solid wood around a recessed sink, open at the top.
        for (x, y, width, depth) in
            [(-2.8, 8.6, 14.4, 3.6), (8.6, 8.6, 2.8, 3.6), (5.8, 7.18, 2.8, 0.76), (5.8, 9.9, 2.8, 1.0)]
        {
            let board = self.block("butcher block", [x, y, 2.16], [width, depth, 0.4], timber);
            board.optics = Some(Bsdf::Oak {
                transported: false,
            });
        }
        let edge = self.block("counter nosing", [0., 6.788, 2.16], [19.98, 0.07, 0.39], timber);
        edge.optics = Some(Bsdf::FiguredWood {
            spacing: 0.055,
        });
        let porcelain = paint([220, 216, 202], 0.2);
        self.block("basin", [5.8, 8.48, 1.2], [2.8, 1.84, 0.1], porcelain);
        for x in [4.44, 7.16] {
            self.block("sink side", [x, 8.48, 1.82], [0.09, 1.84, 1.2], porcelain);
        }
        for y in [7.60, 9.36] {
            self.block("sink end", [5.8, y, 1.82], [2.8, 0.09, 1.2], porcelain);
        }
    }
}
