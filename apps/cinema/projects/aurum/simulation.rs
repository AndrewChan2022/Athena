//! Fixed solver ticks. A frame request advances only simulation state.
#[path = "../../../../engines/impulse/benchmarks/impact.rs"]
mod impact;
#[path = "../../../../engines/impulse/benchmarks/water_sheet.rs"]
mod water_sheet;

use anyhow::{Result, anyhow, ensure};
use glam::DVec3;
use athena_impulse::{
    GRAVITY, Settings, World,
    core::scheduler::Sheet,
    core::snapshot::{Pose, Skin, Snapshot},
    coupling::surface::Interface,
    fluid::{Sph, Surface, Tank},
    fracture::cohesive::Lattice,
    mpm::{Floor, Law, Material, Point, Solver},
    xpbd::{Cloth, Step},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shot {
    Bounce,
    Spill,
    Break,
}

impl Shot {
    pub const ALL: [Self; 3] = [Self::Bounce, Self::Spill, Self::Break];

    pub fn name(self) -> &'static str {
        match self {
            Self::Bounce => "bounce",
            Self::Spill => "spill",
            Self::Break => "break",
        }
    }

    pub fn last(self) -> usize {
        match self {
            Self::Bounce => 1200,
            Self::Spill => 360,
            Self::Break => impact::STEPS,
        }
    }

    pub fn dt(self) -> f64 {
        match self {
            Self::Bounce => 0.0005,
            Self::Spill => 0.001,
            Self::Break => impact::DT,
        }
    }
}

struct Block {
    points: Vec<Point>,
    faces: Vec<[usize; 3]>,
    solver: Solver,
}

impl Block {
    fn new() -> Self {
        let spacing: f64 = 0.025;
        let n = 10;
        let mut points = Vec::new();
        let material = Material {
            density: 1000.0,
            young: 42000.0,
            poisson: 0.24,
            law: Law::Rubber,
        };
        let center = DVec3::Z * 0.3975;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let local = (DVec3::new(x as f64, y as f64, z as f64) - 4.5) * spacing;
                    let core = local.clamp(DVec3::splat(-0.085), DVec3::splat(0.085));
                    let p = center + core + (local - core).clamp_length_max(0.0275);
                    points.push(Point::new(p, -DVec3::Z, spacing.powi(3), material).unwrap());
                }
            }
        }
        let mut faces = Vec::new();
        let strides = [1, n, n * n];
        for axis in 0..3 {
            let du = strides[(axis + 1) % 3];
            let dv = strides[(axis + 2) % 3];
            for u in 0..n - 1 {
                for v in 0..n - 1 {
                    let i = u * du + v * dv;
                    let j = i + (n - 1) * strides[axis];
                    faces.extend([
                        [i, i + dv, i + dv + du],
                        [i, i + dv + du, i + du],
                        [j, j + du, j + du + dv],
                        [j, j + du + dv, j + dv],
                    ]);
                }
            }
        }
        Self {
            points,
            faces,
            solver: Solver::new(0.05).unwrap(),
        }
    }
}

struct Trampoline {
    world: World,
    cloth: Cloth,
    fluid: Sph,
    step: Step,
    coupling: Interface,
}

enum Model {
    Elastic(Block),
    Coupled(Box<Trampoline>),
    Fracture(Lattice),
}

pub struct Simulation {
    shot: Shot,
    tick: usize,
    model: Model,
}

fn enamel(i: usize) -> usize {
    let x = (i % 23) as i32 - 11;
    let z = (i / 46) as i32 - 7;
    let r = x * x + z * z;
    if (19..=24).contains(&r) || (44..=52).contains(&r) || x.abs() == 11 || z.abs() == 7 {
        1
    } else if r < 19 || (x.abs() + z.abs()) % 5 == 0 {
        2
    } else {
        3
    }
}

impl Simulation {
    pub fn new(shot: Shot) -> Self {
        let model = match shot {
            Shot::Bounce => Model::Elastic(Block::new()),
            Shot::Spill => {
                let (fluid, coupling, step) = water_sheet::setup(1);
                Model::Coupled(Box::new(Trampoline {
                    world: World::new(Settings {
                        dt: step.dt,
                        ..Settings::default()
                    }),
                    cloth: water_sheet::sheet(),
                    fluid,
                    coupling,
                    step,
                }))
            }
            Shot::Break => Model::Fracture(impact::tile(13.0)),
        };
        Self {
            shot,
            tick: 0,
            model,
        }
    }

    pub fn sample(&mut self, target: usize) -> Result<Snapshot> {
        ensure!(
            target >= self.tick && target <= self.shot.last(),
            "tick outside forward simulation interval"
        );
        let dt = self.shot.dt();
        for _ in self.tick..target {
            match &mut self.model {
                Model::Elastic(m) => {
                    m.solver
                        .step(
                            &mut m.points,
                            dt,
                            GRAVITY,
                            Some(Floor {
                                height: 0.0,
                                friction: 0.36,
                            }),
                        )
                        .map_err(|e| anyhow!("MPM failed {e:?}"))?;
                }
                Model::Coupled(m) => {
                    let sheet = Sheet {
                        cloth: &mut m.cloth,
                        interface: &mut m.coupling,
                        step: m.step,
                        obstacles: &[],
                    };
                    m.world
                        .step_coupled(&mut m.fluid, &[], Some(sheet), 4)
                        .map_err(|e| anyhow!("fluid contact failed {e:?}"))?;
                }
                Model::Fracture(m) => {
                    m.step(dt, DVec3::ZERO, &[]).map_err(|e| anyhow!("impact failed {e:?}"))?;
                }
            }
            self.tick += 1;
        }
        let mut frame = Snapshot {
            seconds: target as f64 * dt,
            ..Snapshot::default()
        };
        match &self.model {
            Model::Elastic(m) => {
                frame.surfaces.push(Skin {
                    points: m.points.iter().map(|p| p.position).collect(),
                    faces: m.faces.clone(),
                    values: m.points.iter().map(|p| p.state().elastic.determinant() as f32).collect(),
                });
            }
            Model::Coupled(m) => {
                frame.surfaces.push(Skin::from(&m.cloth));
                let tank = Tank::new(DVec3::ZERO, DVec3::splat(1.2));
                frame.surfaces.push(Surface::reconstruct(&m.fluid.particles, tank, 0.04, 0.012).into());
                frame.instances.push(droplets(&m.fluid));
            }
            Model::Fracture(m) => {
                frame.instances = vec![Vec::new(); 4];
                for (i, p) in m.particles().iter().enumerate() {
                    let group = if i == impact::STRIKER {
                        0
                    } else {
                        enamel(i - 1)
                    };
                    frame.instances[group].push(Pose {
                        scale: DVec3::splat(p.radius),
                        ..Pose::at(p.position)
                    });
                }
            }
        }
        Ok(frame)
    }
}

// Taper the marker proxies as the reconstructed liquid becomes continuous.
// At the undisturbed rest spacing even corner particles have three neighbors.
fn droplets(fluid: &Sph) -> Vec<Pose> {
    let positions: Vec<_> = fluid.particles.iter().map(|p| p.position).collect();
    let mut index = athena_impulse::spatial::SpatialHash::new(0.06);
    index.rebuild(&positions);
    let mut near = Vec::new();
    let mut result = Vec::new();
    for (i, &center) in positions.iter().enumerate() {
        index.within(center, 0.06, &mut near);
        let mut support = 0.0;
        for &j in &near {
            if i != j {
                support += ((0.06 - center.distance(positions[j])) / 0.02).clamp(0.0, 1.0);
            }
        }
        let r = 0.018 * (3.0 - support).clamp(0.0, 1.0);
        if r > 0.0001 {
            result.push(Pose {
                scale: DVec3::splat(r),
                ..Pose::at(center)
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_an_intermediate_pose_does_not_change_the_impact() {
        let mut sequential = Simulation::new(Shot::Break);
        let mut seek = Simulation::new(Shot::Break);
        sequential.sample(50).unwrap();
        let a = sequential.sample(135).unwrap();
        let b = seek.sample(135).unwrap();
        assert_eq!(a.seconds, b.seconds);
        assert_eq!(a.instances.iter().map(Vec::len).sum::<usize>(), 691);
        for (left, right) in a.instances.iter().zip(&b.instances) {
            assert_eq!(left.len(), right.len());
            for (p, q) in left.iter().zip(right) {
                assert_eq!(p.center, q.center);
            }
        }
        assert!(sequential.sample(10).is_err());
    }

    #[test]
    fn isolated_markers_keep_a_visible_proxy() {
        let (mut fluid, _, _) = water_sheet::setup(1);
        assert!(droplets(&fluid).is_empty());
        fluid.particles.truncate(1);
        let proxies = droplets(&fluid);
        assert_eq!(proxies.len(), 1);
        assert_eq!(proxies[0].center, fluid.particles[0].position);
    }
}
