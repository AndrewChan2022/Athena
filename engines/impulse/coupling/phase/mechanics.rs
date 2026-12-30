use super::{Error, Frame, Material, Report, Workspace, solid_weight};

impl Workspace {
    pub(super) fn mechanics(
        &mut self,
        m: Material,
        frame: &mut Frame,
        dt: f64,
        report: &mut Report,
    ) -> Result<(), Error> {
        self.heat.fill(0.0);
        self.stiffness.fill(0.0);
        self.rates.fill(0.0);
        for b in &mut frame.bonds {
            if b.damage >= 1.0 {
                continue;
            }
            let [i, j] = b.ends;
            let delta = frame.points[j].position - frame.points[i].position;
            let length = delta.length();
            if length <= 1e-12 || !length.is_finite() {
                return Err(Error::Coincident);
            }
            let weight = solid_weight(&frame.mix, i, j);
            let before = b.dissipated;
            let force = b.scaled_traction(length, m.cohesion, weight) * delta / length;
            self.forces[i] += force;
            self.forces[j] -= force;
            let work = b.dissipated - before;
            report.fracture_work += work;
            report.broken += usize::from(b.damage >= 1.0);
            let converted = work * m.fracture_heat_fraction;
            report.fracture_heat += converted;
            self.heat[i] += 0.5 * converted;
            self.heat[j] += 0.5 * converted;
            self.stiffness[i] += weight * m.cohesion.stiffness;
            self.stiffness[j] += weight * m.cohesion.stiffness;
        }
        let h = 1.15 * m.spacing;
        let mass = m.mass();
        let mut speed = 0.0_f64;
        let mixed = frame.mix.iter().any(|s| s.solid < 1.0);
        if mixed {
            for p in &frame.points {
                speed = speed.max(p.velocity.length());
            }
            report.dt_limit = report.dt_limit.min(0.25 * h / (speed + self.acoustic));
        }
        for pair in &self.pairs {
            let (i, j) = (pair.i, pair.j);
            let solid = solid_weight(&frame.mix, i, j);
            let liquid = 1.0 - solid;
            let mut normal_force = 0.0;
            if pair.length < m.spacing {
                let stiffness = solid * m.cohesion.contact_stiffness;
                self.stiffness[i] += stiffness;
                self.stiffness[j] += stiffness;
                normal_force -= stiffness * (m.spacing - pair.length);
            }
            if liquid > 0.0 && pair.weight > 0.0 {
                // The solid fraction participates in the density estimate.
                // Use symmetric normal forces for momentum and torque balance.
                let pressure = pair.gradient
                    * (self.density[i] * frame.mix[j].relative_volume
                        + self.density[j] * frame.mix[i].relative_volume);
                let rate = 6.0 * m.viscosity * pair.weight / (h * h);
                let relative = frame.points[j].velocity - frame.points[i].velocity;
                let speed = relative.dot(pair.normal);
                normal_force += mass * liquid * (pressure + rate * speed);
                let loss = dt * mass * liquid * rate * speed * speed;
                self.heat[i] += 0.5 * loss;
                self.heat[j] += 0.5 * loss;
                report.balance.viscous_heat += loss;
                self.rates[i] += liquid * rate;
                self.rates[j] += liquid * rate;
            }
            let force = normal_force * pair.normal;
            self.forces[i] += force;
            self.forces[j] -= force;
        }
        for (&k, &rate) in self.stiffness.iter().zip(&self.rates) {
            if k > 0.0 {
                report.dt_limit = report.dt_limit.min(0.4 * (mass / k).sqrt());
            }
            if rate > 0.0 {
                report.dt_limit = report.dt_limit.min(0.4 / rate);
            }
        }
        if dt > report.dt_limit {
            return Err(Error::TimeStep {
                limit: report.dt_limit,
            });
        }
        Ok(())
    }
}
