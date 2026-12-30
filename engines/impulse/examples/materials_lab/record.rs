use athena_impulse::DVec3;
use std::fmt::Write;

pub struct Recording {
    name: String,
    radius: f64,
    pub striker: f64,
    pub damage: Vec<Vec<u8>>,
    pub stats: Vec<[f64; 3]>,
    frames: Vec<Vec<i32>>,
    times: Vec<f64>,
}

impl Recording {
    pub fn new(name: &str, radius: f64) -> Self {
        Self {
            name: name.to_owned(),
            radius,
            striker: 0.0,
            damage: Vec::new(),
            stats: Vec::new(),
            frames: Vec::new(),
            times: Vec::new(),
        }
    }

    pub fn frame(&mut self, t: f64, points: impl Iterator<Item = DVec3>, stats: [f64; 3]) {
        let mut frame = Vec::new();
        for p in points {
            assert!(p.is_finite() && p.abs().max_element() < 100.0);
            frame.extend((p * 10000.0).round().as_ivec3().to_array());
        }
        self.frames.push(frame);
        self.stats.push(stats);
        self.times.push(t);
    }

    fn encode(&self, text: &mut String) {
        write!(
            text,
            "{{name:{:?},radius:{},striker:{},stats:{:?},times:{:?},frames:[",
            self.name, self.radius, self.striker, self.stats, self.times
        )
        .unwrap();
        for frame in &self.frames {
            text.push('[');
            for value in frame {
                write!(text, "{value},").unwrap();
            }
            text.push_str("],");
        }
        write!(text, "],damage:{:?}}},", self.damage).unwrap();
    }
}

pub fn save(records: &[Recording]) -> std::io::Result<()> {
    let mut data = String::new();
    for recording in records {
        recording.encode(&mut data);
    }
    std::fs::create_dir_all("target/materials")?;
    std::fs::write(
        "target/materials/replay.html",
        include_str!("viewer.html").replace("/*records*/", &data),
    )
}
