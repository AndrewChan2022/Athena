use super::DT;
use athena_impulse::coupling::phase::{Report, System};
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
};

pub struct Trace {
    history: BufWriter<File>,
    particles: BufWriter<File>,
}

impl Trace {
    pub fn new() -> io::Result<Self> {
        fs::create_dir_all("target/phase_change")?;
        let mut history = BufWriter::new(File::create("target/phase_change/history.csv")?);
        let mut particles = BufWriter::new(File::create("target/phase_change/particles.csv")?);
        writeln!(
            history,
            "step,time_s,solid_components,links,broken,dissolved,formed,liquid_kg,external_J,fracture_J,fracture_heat_J,thermal_J,gas_kg,volume_m3,kinetic_J,cohesive_J,contact_J,compression_J,external_work_J,phase_work_J,viscous_heat_J,fracture_loss_J,residual_J"
        )?;
        writeln!(
            particles,
            "step,id,x_m,y_m,z_m,vx,vy,vz,enthalpy_J_per_kg,temperature_K,liquid_fraction,gas_fraction,density_kg_m3"
        )?;
        Ok(Self {
            history,
            particles,
        })
    }

    pub fn push(&mut self, step: usize, s: &System, r: &Report, groups: usize) -> io::Result<()> {
        let t = step as f64 * DT;
        writeln!(
            self.history,
            "{step},{t},{groups},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.bonds().len(),
            r.broken,
            r.dissolved,
            r.formed,
            r.liquid_mass,
            r.external_heat,
            r.fracture_work,
            r.fracture_heat,
            r.thermal_energy,
            r.gas_mass,
            r.volume,
            r.balance.after.kinetic,
            r.balance.after.cohesive,
            r.balance.after.contact,
            r.balance.after.compression,
            r.balance.external_work,
            r.balance.phase_work,
            r.balance.viscous_heat,
            r.balance.fracture_loss,
            r.balance.residual
        )?;
        if step.is_multiple_of(10) || step == 1 {
            for (i, (p, state)) in s.particles().iter().zip(s.states()).enumerate() {
                let [x, y, z] = p.position.to_array();
                let [vx, vy, vz] = p.velocity.to_array();
                writeln!(
                    self.particles,
                    "{step},{i},{x},{y},{z},{vx},{vy},{vz},{},{},{},{},{}",
                    p.enthalpy,
                    state.temperature,
                    state.liquid_fraction,
                    s.mixtures()[i].gas,
                    s.density(i)
                )?;
            }
        }
        Ok(())
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.history.flush()?;
        self.particles.flush()
    }
}
