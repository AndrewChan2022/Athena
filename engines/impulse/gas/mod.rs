//! Closed-box incompressible carrier, conservative scalar transport, and
//! optional heat-releasing chemistry. Grid coordinates start at the origin.
mod combustion;
mod transport;
use crate::{
    DVec3,
    core::fluid::Tank,
    flip::{MacGrid, PressureError, Projection},
    math::Tolerance,
    spatial::uniform_grid::Layout,
};
pub use combustion::Reaction;
use glam::IVec3;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cell {
    /// Absolute temperature in kelvin. All other fields are kg/m³.
    pub temperature: f64,
    pub fuel: f64,
    pub oxidizer: f64,
    pub smoke: f64,
    /// Reaction products excluding suspended smoke.
    pub products: f64,
}

impl Cell {
    pub fn air(temperature: f64, oxidizer: f64) -> Self {
        Self {
            temperature,
            oxidizer,
            fuel: 0.0,
            smoke: 0.0,
            products: 0.0,
        }
    }

    fn valid(self) -> bool {
        self.temperature > 0.0
            && self.temperature.is_finite()
            && [self.fuel, self.oxidizer, self.smoke, self.products]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Medium {
    pub density: f64,
    pub specific_heat: f64,
    pub ambient: f64,
    /// Thermal and scalar diffusivities in m²/s.
    pub thermal_diffusivity: f64,
    pub mixing: f64,
    /// Vertical acceleration per kelvin and downward acceleration per kg/m³.
    pub buoyancy: f64,
    pub smoke_weight: f64,
}

impl Default for Medium {
    fn default() -> Self {
        Self {
            density: 1.2,
            specific_heat: 1005.0,
            ambient: 293.15,
            thermal_diffusivity: 2.2e-5,
            mixing: 1.8e-5,
            buoyancy: 0.012,
            smoke_weight: 1.0,
        }
    }
}

#[derive(Debug)]
pub enum Error {
    InvalidInput,
    TimeStep,
    NonFinite,
    Pressure(PressureError),
}

#[derive(Debug, Default)]
pub struct Totals {
    pub fuel: f64,
    pub oxidizer: f64,
    pub smoke: f64,
    pub products: f64,
    /// Sensible energy above the ambient reference, in joules.
    pub heat: f64,
}

#[derive(Debug)]
pub struct Report {
    pub projection: Projection,
    pub fuel_burned: f64,
    pub heat_released: f64,
    pub peak_temperature: f64,
    pub transport_steps: usize,
}

pub struct Gas {
    layout: Layout,
    h: f64,
    medium: Medium,
    cells: Vec<Cell>,
    flow: MacGrid,
    pub tolerance: Tolerance,
}

impl Gas {
    pub fn new(size: IVec3, h: f64, medium: Medium, initial: Cell) -> Result<Self, Error> {
        if size.min_element() < 1
            || size.max_element() > 4096
            || !initial.valid()
            || [h, medium.density, medium.specific_heat, medium.ambient]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || [medium.thermal_diffusivity, medium.mixing, medium.buoyancy, medium.smoke_weight]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0)
            || !(h.powi(3) * medium.density * medium.specific_heat).is_normal()
        {
            return Err(Error::InvalidInput);
        }
        let layout = Layout {
            size,
        };
        let count = layout.index(size) + 1;
        if count > 16_777_216 {
            return Err(Error::InvalidInput);
        }
        let mut flow = MacGrid::new(Tank::new(DVec3::ZERO, size.as_dvec3() * h), h);
        for p in layout.cells() {
            flow.set_liquid(p, true);
        }
        Ok(Self {
            layout,
            h,
            medium,
            cells: vec![initial; count],
            flow,
            tolerance: Tolerance::default(),
        })
    }

    pub fn dimensions(&self) -> IVec3 {
        self.layout.size
    }

    pub fn cell_width(&self) -> f64 {
        self.h
    }

    pub fn cell_capacity(&self) -> f64 {
        self.medium.density * self.medium.specific_heat * self.h.powi(3)
    }

    pub fn cell(&self, p: IVec3) -> Option<Cell> {
        self.layout.inside(p).then(|| self.cells[self.layout.index(p)])
    }

    pub fn set_cell(&mut self, p: IVec3, value: Cell) -> Result<(), Error> {
        if !self.layout.inside(p) || !value.valid() {
            return Err(Error::InvalidInput);
        }
        self.cells[self.layout.index(p)] = value;
        Ok(())
    }

    pub fn set_pressure_solver(&mut self, solver: crate::flip::PressureSolver) {
        self.flow.solver = solver;
    }

    pub fn flow(&self) -> &MacGrid {
        &self.flow
    }

    pub fn set_velocity(&mut self, p: IVec3, axis: usize, v: f64) -> Result<(), Error> {
        if axis >= 3 || !self.layout.inside(p) || p[axis] == 0 || !v.is_finite() {
            return Err(Error::InvalidInput);
        }
        self.flow.set_face(p, axis, v);
        Ok(())
    }

    pub fn totals(&self) -> Totals {
        let mut totals = Totals::default();
        let volume = self.h.powi(3);
        for p in self.layout.cells() {
            let c = self.cells[self.layout.index(p)];
            totals.heat += (c.temperature - self.medium.ambient) * self.cell_capacity();
            totals.fuel += volume * c.fuel;
            totals.oxidizer += volume * c.oxidizer;
            totals.smoke += volume * c.smoke;
            totals.products += volume * c.products;
        }
        totals
    }

    /// All fields commit together after a successful pressure solve and transport.
    pub fn step(&mut self, dt: f64, reaction: Option<Reaction>) -> Result<Report, Error> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(Error::InvalidInput);
        }
        let mut cells = self.cells.clone();
        let mut fuel_burned = 0.0;
        let mut heat_released = 0.0;
        if let Some(law) = reaction {
            law.validate()?;
            let capacity = self.medium.density * self.medium.specific_heat;
            for p in self.layout.cells() {
                let cell = &mut cells[self.layout.index(p)];
                fuel_burned += law.burn(cell, dt, capacity) * self.h.powi(3);
                if !cell.valid() {
                    return Err(Error::NonFinite);
                }
            }
            heat_released = fuel_burned * law.heat_release;
        }
        let mut flow = self.advect_velocity(dt, &cells)?;
        let projection =
            flow.project(dt, self.medium.density, self.tolerance).map_err(Error::Pressure)?;
        let transport_steps = self.transport(dt, &flow, &mut cells)?;
        let mut peak_temperature = 0.0_f64;
        for p in self.layout.cells() {
            let cell = cells[self.layout.index(p)];
            if !cell.valid() {
                return Err(Error::NonFinite);
            }
            peak_temperature = peak_temperature.max(cell.temperature);
        }
        self.cells = cells;
        self.flow = flow;
        Ok(Report {
            projection,
            fuel_burned,
            heat_released,
            peak_temperature,
            transport_steps,
        })
    }
}
