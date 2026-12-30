use super::{Bond, Error, Frame, Material, Pair, Report, Workspace, solid_weight, sph};

impl Workspace {
    /// One current-space search serves transport, pressure, contact and freezing.
    pub(super) fn rebuild(&mut self, m: Material, frame: &Frame) -> Result<(), Error> {
        let h = 1.15 * m.spacing;
        let radius = m.horizon.max(2.0 * h);
        self.positions.clear();
        self.positions.extend(frame.points.iter().map(|p| p.position));
        self.hash.rebuild(&self.positions);
        self.pairs.clear();
        for (i, &x) in self.positions.iter().enumerate() {
            self.hash.within(x, radius, &mut self.nearby);
            for &j in &self.nearby {
                if j <= i {
                    continue;
                }
                let delta = self.positions[j] - x;
                let length = delta.length();
                if !length.is_finite() || length <= 1e-12 {
                    return Err(Error::Coincident);
                }
                let normal = delta / length;
                let (w, g) = sph::kernel(delta, h);
                let weight = w * self.scale;
                self.pairs.push(Pair {
                    i,
                    j,
                    length,
                    normal,
                    weight,
                    gradient: g.dot(normal) * self.scale,
                });
            }
        }
        Ok(())
    }

    /// Only a fully melted endpoint may create a fresh, stress-free bond.
    /// Surviving solid neighbors never reconnect across an existing crack.
    pub(super) fn nucleate(&self, m: Material, frame: &mut Frame, old: Option<&Frame>) -> usize {
        let start = frame.bonds.len();
        for pair in &self.pairs {
            let (i, j) = (pair.i, pair.j);
            if pair.length <= m.horizon
                && frame.solid(i)
                && frame.solid(j)
                && old.is_none_or(|previous| !previous.solid(i) || !previous.solid(j))
            {
                frame.bonds.push(Bond {
                    ends: [i, j],
                    rest: pair.length,
                    damage: 0.0,
                    dissipated: 0.0,
                });
            }
        }
        frame.bonds.len() - start
    }

    fn exchange(&mut self, frame: &Frame, i: usize, j: usize, conductance: f64, dt: f64) {
        let delta = frame.states[j].temperature - frame.states[i].temperature;
        let energy = conductance * delta * dt;
        self.heat[i] += energy;
        self.heat[j] -= energy;
        self.rates[i] += conductance;
        self.rates[j] += conductance;
    }

    pub(super) fn transport(
        &mut self,
        m: Material,
        frame: &mut Frame,
        source: &[f64],
        dt: f64,
        report: &mut Report,
    ) -> Result<(), Error> {
        self.heat.fill(0.0);
        self.rates.fill(0.0);
        if m.conductance > 0.0 {
            // The solid part conducts through surviving material. The melt
            // conducts through current neighbors as it flows past the solid.
            for bond in &frame.bonds {
                let [i, j] = bond.ends;
                let weight = solid_weight(&frame.mix, i, j) * (1.0 - bond.damage);
                self.exchange(frame, i, j, m.conductance * weight, dt);
            }
            for k in 0..self.pairs.len() {
                let pair = &self.pairs[k];
                if pair.length <= m.horizon {
                    let (i, j) = (pair.i, pair.j);
                    let weight = 1.0 - solid_weight(&frame.mix, i, j);
                    self.exchange(frame, i, j, m.conductance * weight, dt);
                }
            }
            let mut minimum = m.curve.solid_capacity.min(m.curve.liquid_capacity);
            if let Some(v) = frame.vapor {
                minimum = minimum.min(v.gas_capacity);
            }
            let capacity = m.mass() * minimum;
            let rate = self.rates.iter().copied().fold(0.0, f64::max);
            if rate > 0.0 {
                report.dt_limit = 0.5 * capacity / rate;
            }
            if dt > report.dt_limit {
                return Err(Error::TimeStep {
                    limit: report.dt_limit,
                });
            }
        }
        for (i, p) in frame.points.iter_mut().enumerate() {
            let supplied = source.get(i).copied().unwrap_or(0.0);
            p.enthalpy += (self.heat[i] + supplied) / m.mass();
            report.external_heat += supplied;
        }
        Ok(())
    }
}
