use glam::IVec3;
use athena_impulse::{gas::Gas, sph::Sph, xpbd::Cloth};
use std::fmt::Write;

pub struct Recording {
    name: &'static str,
    pub size: [i32; 3],
    pub triangles: Vec<[usize; 3]>,
    vertices: usize,
    frames: String,
}

impl Recording {
    pub fn new(name: &'static str) -> Self {
        Self {
            name,
            size: [0; 3],
            triangles: Vec::new(),
            vertices: 0,
            frames: String::new(),
        }
    }

    pub fn gas(&mut self, time: f64, gas: &Gas, plate: f64, burned: f64, heat: f64) {
        let mut samples = Vec::new();
        let [nx, ny, nz] = self.size;
        let mut peak = 0.0_f64;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let cell = gas.cell(IVec3::new(x, y, z)).unwrap();
                    peak = peak.max(cell.temperature);
                    let t = ((cell.temperature - 300.0) * 10.0).round() as i32;
                    let smoke = (cell.smoke * 1e6).round() as i32;
                    if t > 0 || smoke > 0 {
                        samples.extend([x + nx * (y + ny * z), t, smoke]);
                    }
                }
            }
        }
        let stats = [peak, plate, burned, heat, gas.totals().smoke];
        self.record(time, &stats, &samples);
    }

    pub fn sheet(&mut self, time: f64, cloth: &Cloth, fluid: &Sph, stats: [f64; 3]) {
        self.vertices = cloth.body.points.len();
        let mut samples = Vec::new();
        for p in cloth.body.points.iter().copied().chain(fluid.particles.iter().map(|m| m.position)) {
            assert!(p.is_finite());
            samples.extend((p * 1e5).round().as_ivec3().to_array());
        }
        self.record(time, &stats, &samples);
    }

    fn record(&mut self, time: f64, stats: &[f64], samples: &[i32]) {
        write!(self.frames, "{{time:{time},stats:{stats:?},data:[").unwrap();
        for value in samples {
            write!(self.frames, "{value},").unwrap();
        }
        self.frames.push_str("]},");
    }
}

pub fn save(scenes: &[Recording]) -> std::io::Result<()> {
    let mut data = String::new();
    for r in scenes {
        write!(
            data,
            "{{name:{:?},size:{:?},triangles:{:?},vertices:{},frames:[{}]}},",
            r.name, r.size, r.triangles, r.vertices, r.frames
        )
        .unwrap();
    }
    std::fs::create_dir_all("target/multiphysics")?;
    std::fs::write(
        "target/multiphysics/replay.html",
        include_str!("viewer.html").replace("/*scenes*/", &data),
    )
}
