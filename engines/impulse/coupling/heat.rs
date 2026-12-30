//! Finite thermal reservoir with distributed gas contact.
use crate::{
    gas::Gas,
    thermal::{Body, Error},
};
use glam::IVec3;

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub cell: IVec3,
    /// Total conductance for this contact in watts per kelvin.
    pub conductance: f64,
}

/// Symmetric pair splitting reduces directional bias. Duplicate cell contacts
/// are rejected. Invalid input commits neither reservoir nor grid changes.
pub fn exchange(body: &mut Body, gas: &mut Gas, contacts: &[Contact], dt: f64) -> Result<f64, Error> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(Error::InvalidContact);
    }
    let mut seen = std::collections::HashSet::new();
    let mut staged = Vec::with_capacity(contacts.len());
    for c in contacts {
        if !seen.insert(c.cell) {
            return Err(Error::InvalidContact);
        }
        let gas_cell = gas.cell(c.cell).ok_or(Error::InvalidContact)?;
        let local = Body::new(gas_cell.temperature, gas.cell_capacity())?;
        staged.push((*c, gas_cell, local));
    }
    let mut reservoir = *body;
    let mut heat = 0.0;
    for i in (0..staged.len()).chain((0..staged.len()).rev()) {
        let (contact, _, local) = &mut staged[i];
        heat += reservoir.exchange(local, contact.conductance, dt * 0.5)?;
    }
    for (contact, mut cell, local) in staged {
        cell.temperature = local.temperature();
        gas.set_cell(contact.cell, cell).map_err(|_| Error::InvalidState)?;
    }
    *body = reservoir;
    Ok(heat)
}
