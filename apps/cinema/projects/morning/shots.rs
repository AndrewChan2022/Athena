use crate::camera::Camera;
use crate::scene::*;
use glam::{DVec3, Vec3, Vec4};
use athena_impulse::{
    HZ,
    elastic::SoftBody,
    film::SoapFilm,
    fracture::{Breakable, Fragment, split_frustum},
};
use impulse_fields::SPLASH_TIME;
use std::f32::consts::PI;

use athena::fixtures::drop_scene::DropScene;

pub(crate) const BUBBLE_RADII: [f64; 6] = [0.73, 0.49, 0.35, 0.23, 0.14, 0.11];
const BRASS: Vec4 = Vec4::new(0.99, 0.59, 0.16, METAL);
pub(crate) const CERAMIC: Vec4 = Vec4::new(0.018, 0.115, 0.127, PAINT);
const IVORY: Vec4 = Vec4::new(0.93, 0.76, 0.52, PAINT);
const WALNUT: Vec4 = Vec4::new(0.22, 0.072, 0.023, WOOD);
const STEEL: Vec4 = Vec4::new(0.56, 0.62, 0.67, METAL);
const SHELL: Vec4 = Vec4::new(0.85, 0.56, 0.35, EGG);
pub(crate) const EGG_CENTER: DVec3 = DVec3::new(0., 0., 0.49);
pub(crate) const CONTACT: f32 = 1.36;
pub(crate) const HEAD: DVec3 = DVec3::new(0., 0., 1.53);

pub struct Shot {
    id: u32,
    fine_splash: bool,
    ticks: u32,
    drop_scene: DropScene,
    fragments: Vec<Fragment>,
    rods: Vec<SoftBody>,
    films: Vec<SoapFilm>,
}

fn ease(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn disc(scene: &mut Scene, p: Vec3, bottom: f32, top: f32, r: f32, s: f32, paint: Vec4) {
    scene.frustum(p + Vec3::Z * bottom, p + Vec3::Z * top, r, s, paint);
}

fn dish(scene: &mut Scene, p: Vec3, r: f32, h: f32) {
    disc(scene, p, 0., 0.058, r * 0.66, r * 0.68, BRASS);
    disc(scene, p, 0.058, h * 0.8, r * 0.68, r * 0.98, CERAMIC);
    disc(scene, p, h * 0.8, h - 0.018, r * 0.98, r, CERAMIC);
    disc(scene, p, h - 0.018, h, r, r, BRASS);
    disc(scene, p, h, h + 0.001, r * 0.972, r * 0.972, CERAMIC);
}

// Both the intact head and its cut pieces use this profile.
// Each row gives bottom, top, lower radius, upper radius and subdivision depth.
const HEAD_PROFILE: [(f64, f64, f64, f64, u32); 7] = [
    (-0.55, -0.51, 0.327, 0.356, 2),
    (-0.51, -0.37, 0.356, 0.356, 3),
    (-0.37, -0.20, 0.345, 0.238, 2),
    (-0.20, 0.20, 0.26, 0.26, 3),
    (0.20, 0.37, 0.238, 0.345, 2),
    (0.37, 0.51, 0.356, 0.356, 3),
    (0.51, 0.55, 0.356, 0.327, 2),
];

fn release() -> Vec<Fragment> {
    let mut pieces = Vec::new();
    for (z0, z1, r0, r1, levels) in HEAD_PROFILE {
        for mut piece in split_frustum(r0, r1, z1 - z0, levels) {
            piece.center.z += (z0 + z1) * 0.5;
            pieces.push(piece);
        }
    }
    for (i, piece) in pieces.iter_mut().enumerate() {
        let a = i as f64 * 2.399963;
        let dir = piece.center.normalize_or_zero();
        let spread = DVec3::new(a.cos(), a.sin(), 0.);
        piece.velocity = 1.45 * dir + 0.88 * spread + DVec3::Z * (1.12 + 0.65 * (a * 5.7).sin());
        piece.spin = DVec3::new(a.sin(), (a * 5.9).cos(), a.cos()) * 8.;
        piece.center += HEAD;
    }
    pieces
}

fn grip(t: f32) -> DVec3 {
    let lift = ease((t - 0.2) / 1.7) - 0.35 * ease((t - 2.72) / 1.14);
    DVec3::new(0.22 * ((t * 2.4).sin() as f64), 0., 0.48 + 1.91 * lift as f64)
}

fn spacing(i: usize) -> f64 {
    (1.28 + 0.12 * (i as f64 * 2.7).sin()) / 10.
}

fn rod_color(i: usize) -> Vec4 {
    match i % 4 {
        0 => Vec4::new(0.87, 0.19, 0.027, PAINT),
        1 => Vec4::new(0.97, 0.57, 0.022, PAINT),
        2 => Vec4::new(0.03, 0.35, 0.32, PAINT),
        _ => Vec4::new(0.98, 0.66, 0.055, PAINT),
    }
}

fn pencil(scene: &mut Scene, points: &[DVec3], paint: Vec4, flip: bool) {
    // The last two links on each end also participate in contact.
    let mut chain: Vec<Vec3> = points.iter().map(DVec3::as_vec3).collect();
    if flip {
        chain.reverse();
    }
    let spine = &chain[2..chain.len() - 2];
    let r = 0.061;
    #[cfg(feature = "rt")]
    let first = scene.items.len();
    for (i, segment) in spine.windows(2).enumerate() {
        scene.frustum(segment[0], segment[1], r, r, paint);
        if i > 0 {
            scene.ball(segment[0], r, paint);
        }
    }
    #[cfg(feature = "rt")]
    scene.mark_strand(first);
    let root = spine[0];
    let u = (chain[0] - root) / 0.249;
    scene.ball(root, r, paint);
    scene.frustum(root, root + u * 0.138, r * 1.05, r * 1.05, BRASS);
    for offset in [0.022, 0.088, 0.114] {
        scene.frustum(root + u * offset, root + u * (offset + 0.008), r * 1.09, r * 1.09, STEEL);
    }
    scene.frustum(root + u * 0.138, root + u * 0.249, r, r, Vec4::new(0.89, 0.20, 0.16, PAINT));
    let end = spine.len() - 1;
    let p = spine[end];
    let v = (chain[chain.len() - 1] - p) / 0.293;
    scene.ball(p, r, paint);
    scene.frustum(p, p + v * 0.23, r, 0.016, IVORY);
    scene.frustum(p + v * 0.23, p + v * 0.293, 0.016, 0.001, Vec4::new(0.014, 0.017, 0.022, PAINT));
}

impl Shot {
    #[cfg(feature = "rt")]
    pub fn fine_splash() -> Self {
        let mut shot = Self::new(4);
        shot.fine_splash = true;
        shot
    }

    pub fn new(id: u32) -> Self {
        let mut rods = Vec::new();
        let mut films = Vec::new();
        if id == 3 {
            for i in 0..6 {
                let y = (i as f64 - 2.5) * 0.162;
                let length = 12.0 * spacing(i);
                let a = DVec3::new(-length, y, 0.48);
                let b = DVec3::new(length, y, 0.48);
                let mut rod = SoftBody::rod(a, b, 24, 0.0000012 + i as f64 * 0.000001);
                rod.set_strand_radius(0.086);
                rods.push(rod);
            }
        }
        if id == 5 {
            for (i, r) in BUBBLE_RADII.iter().enumerate() {
                films.push(SoapFilm {
                    radius: *r,
                    strain: 0.11 * (i as f64 + 0.7).sin(),
                    rate: 0.47,
                    tension: 0.032,
                    effective_mass: 0.014 * r,
                });
            }
        }
        Self {
            id,
            fine_splash: false,
            ticks: 0,
            drop_scene: DropScene::new(),
            fragments: Vec::new(),
            rods,
            films,
        }
    }

    pub fn sample(&mut self, t: f32, drops: &[Vec4]) -> (Scene, Camera) {
        let mut scene = Scene::default();
        let mut camera = Camera {
            id: self.id,
            time: t,
            eye: Vec3::new(-0.7 + 0.31 * t, -6., 2.55),
            target: Vec3::new(0., 0., 0.88),
            lens: 3.35,
            aperture: 0.085,
            light: Vec3::new(-3., -2.5, 5.),
            power: 1.,
            floor: Vec4::new(0.207, 0.092, 0.032, WOOD),
        };
        match self.id {
            1 => self.impact(&mut scene, &mut camera, t),
            2 => self.hammer(&mut scene, &mut camera, t),
            3 => self.pencils(&mut scene, &mut camera, t),
            4 => splash(&mut scene, &mut camera, t, drops, self.fine_splash),
            5 => self.bubbles(&mut scene, &mut camera, t),
            6 => candle(&mut scene, &mut camera, t),
            7 => dawn(&mut scene, &mut camera, t),
            _ => unreachable!(),
        }
        (scene, camera)
    }

    fn impact(&mut self, scene: &mut Scene, camera: &mut Camera, t: f32) {
        self.drop_scene.advance_to((t * 75.) as u64);
        let fall = ease((t - 0.38) / 1.65);
        let open = ease((t - 1.89) / 2.1);
        camera.eye = Vec3::new(-1.3 + 0.52 * t, -6., 3.0 + 3.1 * open);
        camera.target.z = 1.4 - 0.86 * fall;
        camera.lens = 3.96 - 1.26 * fall + 1.69 * open;
        camera.floor = Vec4::new(0.029, 0.055, 0.075, PAINT);
        for (i, b) in self.drop_scene.world.bodies().iter().enumerate() {
            let paint = if i == 0 {
                Vec4::new(1., 0.39, 0.098, METAL)
            } else if i % 2 == 1 {
                IVORY
            } else {
                Vec4::new(0.018, 0.32, 0.32, PAINT)
            };
            scene.ball(b.center.as_vec3(), b.radius() as f32, paint);
        }
        for p in self.drop_scene.dust.live() {
            let r = p.radius * (p.remaining * 9.).min(1.);
            scene.tracked_ball(p.id, p.center.as_vec3(), r as f32, Vec4::new(2.2, 0.81, 0.12, GLOW));
        }
    }

    fn hammer(&mut self, scene: &mut Scene, camera: &mut Camera, t: f32) {
        let contact = CONTACT;
        let elapsed = (t - contact).max(0.);
        camera.target = Vec3::new(0.27, 0., 1.63 - 0.89 * ease(elapsed / 1.68));
        camera.eye = Vec3::new(-1.23 + t * 0.31, -6., 2.22);
        camera.lens = 3.98 - 1.19 * ease(elapsed / 1.68);
        scene.ellipsoid(EGG_CENTER.as_vec3(), Vec3::new(0.383, 0.383, 0.49), SHELL);
        let raised = 0.24 + 0.23 * ease(t / 0.89);
        let angle = if t < contact {
            raised * (1. - ((t - 0.89) / 0.47).max(0.).powi(2))
        } else {
            0.33 * ease(elapsed / 1.14)
        };
        let pivot = Vec3::new(2.63, 0., 1.53);
        let rot = glam::Quat::from_rotation_y(angle);
        let base = pivot + rot * (HEAD.as_vec3() - pivot);
        let axis = rot * Vec3::X;
        let start = base + axis * 0.25;
        scene.frustum(start, base + axis * 3.72, 0.128, 0.092, WALNUT);
        scene.frustum(start, base + axis * 0.51, 0.155, 0.142, BRASS);
        for offset in [0.55, 0.60, 0.65] {
            scene.frustum(base + axis * offset, base + axis * (offset + 0.025), 0.132, 0.132, BRASS);
        }
        // The pivot arc determines the normal speed at contact.
        let speed = f64::from(2. * raised * pivot.x / (contact - 0.89));
        let steel = Breakable {
            toughness: 8.,
        };
        let shell = Breakable {
            toughness: 200.,
        };
        let fails = t >= contact && steel.fails(1.2, speed) && !shell.fails(1.2, speed);
        if self.fragments.is_empty() {
            self.fragments = release();
        }
        if fails {
            let goal = (elapsed * 0.61 * HZ as f32) as u32;
            while self.ticks < goal {
                for piece in &mut self.fragments {
                    piece.step(EGG_CENTER, 0.58);
                }
                self.ticks += 1;
            }
        }
        if !fails {
            for (bottom, top, r, s, _) in HEAD_PROFILE {
                scene.frustum(
                    base + rot * Vec3::Z * bottom as f32,
                    base + rot * Vec3::Z * top as f32,
                    r as f32,
                    s as f32,
                    STEEL,
                );
            }
            for offset in [-0.43, -0.397, 0.397, 0.43] {
                let p = base + rot * Vec3::Z * offset;
                scene.frustum(p, p + rot * Vec3::Z * 0.016, 0.358, 0.358, BRASS);
            }
            return;
        }
        for piece in &self.fragments {
            for face in &piece.faces {
                let transform = |p: DVec3| (piece.center + piece.rotation * p).as_vec3();
                for i in 2..face.len() {
                    scene.triangle(
                        transform(face[0]),
                        transform(face[i - 1]),
                        transform(face[i]),
                        STEEL,
                    );
                }
            }
        }
    }

    fn pencils(&mut self, scene: &mut Scene, camera: &mut Camera, t: f32) {
        let goal = (t * HZ as f32) as u32;
        while self.ticks < goal {
            let time = (self.ticks + 1) as f32 / HZ as f32;
            for (i, rod) in self.rods.iter_mut().enumerate() {
                let offset = DVec3::new(0., (i as f64 - 2.5) * 0.162, 0.);
                let anchor = grip(time) + offset;
                let spacing = spacing(i);
                rod.pin(11, anchor - DVec3::X * spacing);
                rod.pin(12, anchor);
                rod.pin(13, anchor + DVec3::X * spacing);
                rod.step(0.48);
            }
            self.ticks += 1;
        }
        camera.eye = Vec3::new(-2.3 + t * 0.42, -6., 3.09);
        camera.target.z = 0.84 + 0.19 * grip(t).z as f32;
        camera.lens = 3.41;
        dish(scene, Vec3::ZERO, 1.19, 0.412);
        for (i, rod) in self.rods.iter().enumerate() {
            pencil(scene, &rod.points, rod_color(i), i % 2 == 1);
        }
        for side in [-1., 1.] {
            let point = grip(t).as_vec3() + Vec3::new(side * 0.204, -0.52, -0.094);
            scene.frustum(
                point,
                point + Vec3::new(0.45 + side * 0.18, 3.7, 0.82) * 2.1,
                0.038,
                0.136,
                WALNUT,
            );
            scene.frustum(
                point,
                point + Vec3::new(0.45 + side * 0.18, 3.7, 0.82) * 0.042,
                0.041,
                0.045,
                BRASS,
            );
        }
    }

    fn bubbles(&mut self, scene: &mut Scene, camera: &mut Camera, t: f32) {
        let goal = (t * HZ as f32) as u32;
        while self.ticks < goal {
            for (i, f) in self.films.iter_mut().enumerate() {
                if self.ticks == 390 + i as u32 * 18 {
                    f.rate += 1.12;
                }
                f.step();
            }
            self.ticks += 1;
        }
        camera.eye = Vec3::new(0.8 - 0.41 * t, -5., 1.54);
        camera.target.z = 1.47;
        camera.lens = 3.18 - 0.18 * ease(t / 4.);
        camera.aperture = 0.12;
        let centers = [
            (-0.38, 0.1, 1.14),
            (1.02, -0.16, 0.78),
            (-1.68, -0.07, 0.61),
            (1.69, 0.83, 1.7),
            (0.54, -0.35, 1.88),
            (-1.51, 0.4, 1.82),
        ];
        for (i, f) in self.films.iter().enumerate() {
            let (x, y, z) = centers[i];
            let q = i as f32 * 2.37;
            let p = Vec3::new(
                x + 0.12 * (1.9 * t + q).sin(),
                y,
                z + 0.12 * t + 0.115 * (2.25 * t + q).cos(),
            );
            let (r, h) = f.axes();
            scene.ellipsoid(p, Vec3::new(r as f32, r as f32, h as f32), Vec4::new(1., 1., 1., FILM));
        }
    }
}

pub fn splash_time(t: f32) -> f32 {
    t.min(SPLASH_TIME) + (t - SPLASH_TIME).max(0.) * 0.46
}

fn splash(scene: &mut Scene, camera: &mut Camera, t: f32, drops: &[Vec4], fine: bool) {
    camera.eye = Vec3::new(-1.28 + 0.62 * t, -5., 2.02 + 0.91 * ease((t - 1.4) / 2.5));
    camera.target.z = 0.72 - 0.47 * ease((t - 2.2) / 1.8);
    camera.lens = 2.91 - 0.58 * ease(t / 1.1) + 1.52 * ease((t - 1.78) / 2.2);
    camera.aperture = 0.075;
    camera.floor = Vec4::new(0.258, 0.108, 0.038, WOOD);
    if fine {
        let close = ease(t / 0.89);
        camera.eye.z -= 0.29 * close;
        camera.target.z *= 1.32 - 0.64 * close;
        camera.lens *= 1.28 - 0.28 * close;
    }
    // Keep the impactor in frame while the fine surface occludes it.
    // Continue its trajectory on the same slowed clock as the wave.
    let time = splash_time(t);
    let fall = 0.655;
    let z = 0.102 + 0.5 * 9.81 * fall * fall * (SPLASH_TIME * SPLASH_TIME - time * time);
    if t < SPLASH_TIME || (fine && z > -0.9) {
        scene.ball(Vec3::Z * z, 0.102, STEEL);
    }
    for (slot, &p) in drops.iter().enumerate() {
        if p.w > 0. {
            scene.tracked_ball(slot as u64, p.truncate(), p.w, camera.floor);
        }
    }
    let pos = Vec3::new(-2.01, 1.91, 0.);
    let mut last = pos + Vec3::new(0.49, 0., 0.23);
    for i in 1..=18 {
        let a = std::f32::consts::PI * i as f32 / 18.;
        let next = pos + Vec3::new(0.49 + 0.34 * a.sin(), 0., 0.56 - 0.33 * a.cos());
        scene.frustum(last, next, 0.057, 0.057, CERAMIC);
        scene.ball(next, 0.057, CERAMIC);
        last = next;
    }
    disc(scene, pos, 0., 1.06, 0.48, 0.54, CERAMIC);
    disc(scene, pos, 1.06, 1.082, 0.543, 0.543, BRASS);
    disc(scene, pos, 1.082, 1.084, 0.514, 0.514, Vec4::new(0.036, 0.013, 0.004, PAINT));
    scene.ellipsoid(Vec3::new(2.49, 1.95, 0.39), Vec3::new(0.52, 0.39, 0.39), SHELL);
}

fn candle(scene: &mut Scene, camera: &mut Camera, t: f32) {
    camera.target.z = 1.42 + 0.18 * ease((t - 1.75) / 1.94);
    camera.eye = Vec3::new(0.86 - t * 0.35, -5.2, 2.17);
    camera.lens = 3.48 - 0.41 * ease(t / 4.);
    camera.aperture = 0.139;
    camera.light = Vec3::new(0., 0., 1.81);
    camera.power = (1. - ease((t - 1.48) / 0.24)) * (0.99 + 0.085 * (17. * t).sin());
    let wax = Vec4::new(0.98, 0.61, 0.235, WAX);
    dish(scene, Vec3::ZERO, 0.99, 0.134);
    disc(scene, Vec3::ZERO, 0.138, 1.32, 0.432, 0.415, wax);
    scene.ellipsoid(Vec3::new(0., 0., 1.31), Vec3::new(0.414, 0.414, 0.061), wax);
    for i in 0..19 {
        let angle = i as f32 * 2. * PI / 19.;
        let length = 0.081 + 0.16 * (i as f32 * 7.4).sin().powi(8);
        scene.ellipsoid(
            Vec3::new(0.38 * angle.cos(), 0.38 * angle.sin(), 1.36 - length),
            Vec3::new(0.061, 0.067, length),
            wax,
        );
    }
    disc(scene, Vec3::ZERO, 1.36, 1.52, 0.024, 0.015, Vec4::new(0.008, 0.004, 0.003, PAINT));
    let ember = (1. - ease((t - 1.79) / 1.41)) * Vec3::new(1.48, 0.095, 0.017);
    scene.ball(Vec3::Z * 1.52, 0.021, ember.extend(GLOW));
}

// The final shot is directed animation. The two halves share one serrated rim.
fn dawn(scene: &mut Scene, camera: &mut Camera, t: f32) {
    let open = ease((t - 0.48) / 1.62);
    let lift = ease((t - 0.92) / 2.37);
    camera.eye = Vec3::new(-0.81 + 0.39 * t, -4., 1.07 + 0.26 * lift);
    camera.target = Vec3::new(0.06 + 0.14 * open, 0., 0.66 + 0.18 * lift);
    camera.lens = 1.82 + 0.27 * lift;
    camera.aperture = 0.055;
    camera.light = Vec3::Z * (0.49 + 0.81 * lift);
    camera.power = 0.07 + 0.93 * open;
    camera.floor = Vec4::new(0.10, 0.044, 0.029, WOOD);
    scene.ball(camera.light, 0.225, Vec4::new(7., 2.52, 0.27, GLOW));
    for upper in [false, true] {
        for x in 0..64 {
            let point = |i: u32, j: u32| {
                let a = (i % 64) as f32 * 2.0 * PI / 64.;
                let seam = 0.048 * (13. * a).cos() + 0.059 * (29. * a).sin() + 0.024 * (7. * a).sin();
                let pole = if upper {
                    PI / 2.
                } else {
                    -PI / 2.
                };
                let b = seam + (pole - seam) * j as f32 / 13.;
                let mut pos =
                    Vec3::new(0.383 * a.cos() * b.cos(), 0.383 * a.sin() * b.cos(), 0.49 * b.sin());
                if upper {
                    let pivot = Vec3::new(0.383, 0., 0.);
                    pos = pivot + glam::Quat::from_rotation_y(open * 2.55) * (pos - pivot);
                    let settle = ease((t - 1.76) / 0.63);
                    let support = (0.383_f32.powi(2) * 2.55_f32.sin().powi(2)
                        + 0.49_f32.powi(2) * 2.55_f32.cos().powi(2))
                    .sqrt();
                    let clearance = 0.516 + 0.383 * 2.55_f32.sin() - support;
                    pos += Vec3::new(0.12 * open, 0., 0.026 * open - clearance * settle);
                }
                pos + Vec3::Z * 0.49
            };
            for z in 0..13 {
                let a = point(x, z);
                let b = point(x + 1, z);
                let c = point(x + 1, z + 1);
                let d = point(x, z + 1);
                scene.triangle(a, b, d, SHELL);
                if z < 12 {
                    scene.triangle(b, c, d, SHELL);
                }
            }
        }
    }
    for i in 0..64 {
        let k = i as f32;
        let age = (t - 0.68 - k * 0.038).max(0.);
        let r = (0.33 + 0.16 * age) * (2.71 * k).cos();
        let p = Vec3::new(r * (3.87 * k + age).cos(), r * (3.87 * k + age).sin(), 0.52 + age * 0.52);
        let size = 0.006 * (age * 6.).min(1.) * (1. - age * 0.45).max(0.);
        if size > 0.0003 {
            scene.tracked_ball(i as u64, p, size, Vec4::new(2., 0.85, 0.22, GLOW));
        }
    }
}
