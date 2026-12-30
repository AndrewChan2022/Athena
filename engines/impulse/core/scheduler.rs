//! A World tick is the commit boundary for rigid motion, SPH and optional XPBD.
//! Retry from the same physical state with twice as many equal substeps.
use crate::coupling::surface::{Exchange, Interface};
use crate::sph::{Sph, SphReport};
use crate::xpbd::{Cloth, Obstacle, Step};
use crate::{Statistics, World};

pub struct Sheet<'a> {
    pub cloth: &'a mut Cloth,
    pub interface: &'a mut Interface,
    pub step: Step,
    pub obstacles: &'a [Obstacle],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    CollisionBudget,
    FluidTimestep,
    FluidProjection,
    InvalidSheet,
    NonFinite,
}

#[derive(Debug)]
pub struct StepReport {
    pub rigid: Statistics,
    pub projections: Vec<SphReport>,
    pub exchange: Exchange,
    pub retries: usize,
    pub last_rejection: Option<Rejection>,
}

impl World {
    /// The world supplies gravity and dt. Sheet retention is per full tick.
    /// On Err no physical state, impacts or clock advance is committed.
    pub fn step_coupled(
        &mut self,
        fluid: &mut Sph,
        balls: &[usize],
        mut sheet: Option<Sheet<'_>>,
        max_retries: u8,
    ) -> Result<StepReport, Box<StepReport>> {
        let initial = self.checkpoint();
        let markers = fluid.particles.clone();
        let fabric =
            sheet.as_ref().map(|s| (s.cloth.body.points.clone(), s.cloth.body.velocity.clone()));
        let mut count = 1usize;
        let mut last_rejection = None;
        for retry in 0..=max_retries {
            self.begin();
            let dt = self.settings().dt / count as f64;
            let mut report = StepReport {
                rigid: self.statistics(),
                projections: Vec::new(),
                exchange: Exchange::default(),
                retries: retry as usize,
                last_rejection,
            };
            let attempt = (0..count).try_for_each(|_| {
                if dt > fluid.timestep() || dt <= 0.0 {
                    return Err(Rejection::FluidTimestep);
                }
                if let Some(s) = &mut sheet {
                    if Interface::validate(fluid, &s.cloth.body, &s.cloth.triangles).is_err()
                        || s.step.dt != self.settings().dt
                        || s.step.gravity != self.gravity
                        || !(0.0..=1.0).contains(&s.step.retention)
                        || s.step.iterations == 0
                        || !s.step.thickness.is_finite()
                        || s.step.thickness < 0.0
                    {
                        return Err(Rejection::InvalidSheet);
                    }
                    s.cloth.body.advance(
                        Step {
                            dt,
                            retention: s.step.retention.powf(1.0 / count as f64),
                            ..s.step
                        },
                        s.obstacles,
                    );
                }
                let projection = fluid.advance_balls(self, balls, dt);
                report.projections.push(projection);
                if !projection.density_converged || !projection.divergence_converged {
                    return Err(Rejection::FluidProjection);
                }
                if let Some(s) = &mut sheet {
                    let pass = s
                        .interface
                        .exchange(fluid, &mut s.cloth.body, &s.cloth.triangles)
                        .map_err(|_| Rejection::InvalidSheet)?;
                    let sum = &mut report.exchange;
                    sum.candidates += pass.candidates;
                    sum.contacts += pass.contacts;
                    sum.fluid_impulse += pass.fluid_impulse;
                    sum.solid_impulse += pass.solid_impulse;
                    sum.support_impulse += pass.support_impulse;
                    sum.max_overlap = sum.max_overlap.max(pass.max_overlap);
                }
                if !self.substep(dt) {
                    return Err(Rejection::CollisionBudget);
                }
                if fluid.particles.iter().any(|p| !p.position.is_finite() || !p.velocity.is_finite())
                    || sheet.as_ref().is_some_and(|s| !s.cloth.body.valid_state())
                {
                    return Err(Rejection::NonFinite);
                }
                Ok(())
            });
            if let Err(reason) = attempt {
                self.restore(&initial);
                fluid.particles.clone_from(&markers);
                if let (Some(s), Some((points, velocities))) = (&mut sheet, &fabric) {
                    s.cloth.body.points.clone_from(points);
                    s.cloth.body.velocity.clone_from(velocities);
                }
                last_rejection = Some(reason);
                if retry == max_retries || reason == Rejection::InvalidSheet || count > usize::MAX / 2 {
                    report.rigid = self.statistics();
                    report.last_rejection = last_rejection;
                    report.exchange = Exchange::default();
                    return Err(Box::new(report));
                }
                count *= 2;
                continue;
            }
            self.commit();
            report.rigid = self.statistics();
            return Ok(report);
        }
        unreachable!()
    }
}
