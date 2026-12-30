//! Reproducible material contact case shared by headless tests and Prism.
use athena_impulse::{
    DVec3, RigidBody, Settings, World,
    core::snapshot::{Pose, Skin, Snapshot},
    coupling::materials::{self, Contact, Fabric, Granular},
    mpm, xpbd,
};

pub struct Experiment {
    pub world: World,
    cloth: xpbd::Cloth,
    sand: Vec<mpm::Point>,
    grid: mpm::Solver,
    contact: materials::Solver,
}

impl Experiment {
    pub fn new() -> Self {
        let mut world = World::new(Settings {
            dt: 0.0005,
            floor: None,
            sleep_ticks: 0,
            ..Settings::default()
        });
        let mut sphere = RigidBody::new(DVec3::new(-0.155, 0.0, 0.26), 0.078, 0.95);
        sphere.velocity = DVec3::new(0.68, 0.0, -1.0);
        world.add(sphere);
        let mut cloth = xpbd::Cloth::grid(
            DVec3::new(-0.36, -0.36, 0.0),
            0.72 * DVec3::X,
            0.72 * DVec3::Y,
            [16, 16],
            xpbd::Fabric {
                density: 4.0,
                stretch: 0.0002,
                shear: 0.0005,
                bend: 500.0,
            },
        );
        for i in 0..cloth.body.points.len() {
            if i % 17 == 0 || i % 17 == 16 || !(17..272).contains(&i) {
                cloth.body.pin(i, cloth.body.points[i]);
            }
        }
        let material = mpm::Material {
            density: 1000.0,
            young: 24000.0,
            poisson: 0.2,
            law: mpm::Law::Sand {
                friction_angle: 0.55,
            },
        };
        let mut sand = Vec::new();
        for z in 0..6 {
            for y in 0..10 {
                for x in 0..10 {
                    let p = DVec3::new(
                        -0.021 + 0.016 * x as f64,
                        -0.072 + 0.016 * y as f64,
                        0.032 + 0.016 * z as f64,
                    );
                    sand.push(
                        mpm::Point::new(p, -0.25 * DVec3::Z, 0.016_f64.powi(3), material).unwrap(),
                    );
                }
            }
        }
        Self {
            world,
            cloth,
            sand,
            grid: mpm::Solver::new(0.032).unwrap(),
            contact: materials::Solver::default(),
        }
    }

    pub fn advance(&mut self, subdivisions: usize) -> Result<materials::Report, materials::Error> {
        let integration = xpbd::Step {
            dt: self.world.settings().dt,
            retention: 0.999,
            iterations: 10,
            ..xpbd::Step::default()
        };
        let sheet = Fabric {
            cloth: &mut self.cloth,
            integration,
        };
        let grains = Granular {
            solver: &mut self.grid,
            points: &mut self.sand,
            floor: None,
        };
        self.contact.step(
            &mut self.world,
            Some(grains),
            Some(sheet),
            Contact {
                thickness: 0.006,
                ..Contact::default()
            },
            subdivisions,
        )
    }

    pub fn sample(&self) -> Snapshot {
        let mut grains = Vec::new();
        for p in &self.sand {
            grains.push(Pose {
                scale: DVec3::splat(0.008),
                ..Pose::at(p.position)
            });
        }
        Snapshot {
            seconds: self.world.seconds(),
            surfaces: vec![Skin::from(&self.cloth)],
            instances: vec![vec![Pose::from(&self.world.bodies()[0])], grains],
        }
    }
}
