use super::{Cell, Error, Gas, MacGrid};
use glam::{DVec3, IVec3};

impl Gas {
    /// Sample one staggered component using coordinates in cell widths.
    fn sample(&self, position: DVec3, axis: usize) -> f64 {
        let high = self.layout.size - IVec3::ONE + IVec3::AXES[axis];
        let offset = (DVec3::ONE - DVec3::AXES[axis]) * 0.5;
        let q = (position - offset).clamp(DVec3::ZERO, high.as_dvec3());
        let base = q.floor().as_ivec3();
        let d = q - base.as_dvec3();
        let w = [DVec3::ONE - d, d];
        let mut value = 0.0;
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let p = base + IVec3::new(x as i32, y as i32, z as i32);
                    value += w[x].x * w[y].y * w[z].z * self.flow.face(p.min(high), axis);
                }
            }
        }
        value
    }

    pub(super) fn advect_velocity(&self, dt: f64, cells: &[Cell]) -> Result<MacGrid, Error> {
        let mut next = self.flow.clone();
        let scale = dt / self.h;
        for p in self.layout.cells() {
            for a in 0..3 {
                if p[a] == 0 {
                    continue;
                }
                let face = p.as_dvec3() + 0.5 * (DVec3::ONE - DVec3::AXES[a]);
                let mut v = DVec3::ZERO;
                for b in 0..3 {
                    if b == a {
                        v[b] = self.flow.face(p, a);
                    } else {
                        let q = p - IVec3::AXES[a];
                        let e = IVec3::AXES[b];
                        v[b] = 0.25
                            * (self.flow.face(p, b)
                                + self.flow.face(q, b)
                                + self.flow.face(p + e, b)
                                + self.flow.face(q + e, b));
                    }
                }
                if v.abs().max_element() * scale > 2.0 {
                    return Err(Error::TimeStep);
                }
                let mut value = self.sample(face - scale * v, a);
                if a == 2 {
                    let upper = cells[self.layout.index(p)];
                    let lower = cells[self.layout.index(p - IVec3::Z)];
                    let excess = 0.5 * (lower.temperature + upper.temperature) - self.medium.ambient;
                    let smoke = 0.5 * (lower.smoke + upper.smoke);
                    value += dt * (self.medium.buoyancy * excess - self.medium.smoke_weight * smoke);
                }
                if !value.is_finite() {
                    return Err(Error::NonFinite);
                }
                next.set_face(p, a, value);
            }
        }
        Ok(next)
    }

    // For each face, subtract from its lower cell exactly what is added
    // to its upper cell. Only interior faces participate in this closed box.
    pub(super) fn transport(
        &self,
        dt: f64,
        flow: &MacGrid,
        cells: &mut Vec<Cell>,
    ) -> Result<usize, Error> {
        let mut out = 0.0_f64;
        for p in self.layout.cells() {
            let mut speed = 0.0;
            for (a, e) in IVec3::AXES.iter().enumerate() {
                speed += flow.face(p + *e, a).max(0.0) + (-flow.face(p, a)).max(0.0);
            }
            out = out.max(speed);
        }
        let diffusivity = self.medium.mixing.max(self.medium.thermal_diffusivity);
        let bound = dt / self.h * (out + 6.0 * diffusivity / self.h);
        if !bound.is_finite() || bound > 0.9 * 128.0 {
            return Err(Error::TimeStep);
        }
        let steps = (bound / 0.9).ceil().max(1.0) as usize;
        let ratio = dt / (self.h * steps as f64);
        let mixing = ratio * self.medium.mixing / self.h;
        let thermal = ratio * self.medium.thermal_diffusivity / self.h;
        let mut next = cells.clone();
        for _ in 0..steps {
            next.copy_from_slice(cells);
            for p in self.layout.cells() {
                let j = self.layout.index(p);
                for (a, e) in IVec3::AXES.iter().enumerate() {
                    if p[a] == 0 {
                        continue;
                    }
                    let i = self.layout.index(p - *e);
                    let left = cells[i];
                    let right = cells[j];
                    let v = ratio * flow.face(p, a);
                    let flux =
                        |l: f64, r: f64, diff: f64| v.max(0.0) * l + v.min(0.0) * r + diff * (l - r);
                    let heat = flux(
                        left.temperature - self.medium.ambient,
                        right.temperature - self.medium.ambient,
                        thermal,
                    );
                    let fuel = flux(left.fuel, right.fuel, mixing);
                    let oxygen = flux(left.oxidizer, right.oxidizer, mixing);
                    let smoke = flux(left.smoke, right.smoke, mixing);
                    let product = flux(left.products, right.products, mixing);
                    next[i].temperature -= heat;
                    next[j].temperature += heat;
                    next[i].fuel -= fuel;
                    next[j].fuel += fuel;
                    next[i].oxidizer -= oxygen;
                    next[j].oxidizer += oxygen;
                    next[i].smoke -= smoke;
                    next[j].smoke += smoke;
                    next[i].products -= product;
                    next[j].products += product;
                }
            }
            std::mem::swap(&mut next, cells);
        }
        Ok(steps)
    }
}
