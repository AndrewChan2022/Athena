use athena_impulse::{
    DVec3,
    fem::{Element, Model},
};
use std::collections::BTreeMap;
use std::fmt::Write;

pub struct Scene {
    name: &'static str,
    method: &'static str,
    detail: &'static str,
    duration: f64,
    scale: f64,
    pub triangles: Vec<[usize; 3]>,
    pub sphere: Option<(DVec3, f64)>,
    frames: Vec<Vec<DVec3>>,
}

impl Scene {
    pub fn new(
        name: &'static str,
        method: &'static str,
        detail: &'static str,
        duration: f64,
        scale: f64,
    ) -> Self {
        Self {
            name,
            method,
            detail,
            duration,
            scale,
            triangles: Vec::new(),
            sphere: None,
            frames: Vec::new(),
        }
    }

    pub fn hex_surface(&mut self, cells: &[Element]) {
        let mut boundary = BTreeMap::new();
        for cell in cells {
            let Element::Hex8(ids) = cell else {
                panic!("the example needs a hex surface")
            };
            for face in
                [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
            {
                let nodes = face.map(|i| ids[i]);
                let mut key = nodes;
                key.sort_unstable();
                if boundary.remove(&key).is_none() {
                    boundary.insert(key, nodes);
                }
            }
        }
        for [a, b, c, d] in boundary.into_values() {
            self.triangles.extend([[a, b, c], [a, c, d]]);
        }
    }

    pub fn record(&mut self, points: &[DVec3]) {
        assert!(points.iter().all(|p| p.is_finite()));
        self.frames.push(points.to_vec());
    }

    pub fn record_deformed(&mut self, model: &Model, u: &[DVec3]) {
        let points: Vec<_> = model.nodes().iter().zip(u).map(|(p, d)| *p + self.scale * *d).collect();
        self.record(&points);
    }

    fn encode(&self, data: &mut String) {
        write!(
            data,
            "{{name:{:?},method:{:?},detail:{:?},duration:{},triangles:{:?},",
            self.name, self.method, self.detail, self.duration, self.triangles
        )
        .unwrap();
        if let Some((c, r)) = self.sphere {
            write!(data, "sphere:[{},{},{},{}],", c.x, c.y, c.z, r).unwrap();
        }
        data.push_str("frames:[");
        for frame in &self.frames {
            data.push('[');
            for p in frame {
                let [x, y, z] = (*p * 100000.0).round().as_ivec3().to_array();
                write!(data, "{x},{y},{z},").unwrap();
            }
            data.push_str("],");
        }
        data.push_str("]},");
    }
}

pub fn save(scenes: &[Scene]) -> std::io::Result<()> {
    let mut data = String::new();
    for scene in scenes {
        scene.encode(&mut data);
    }
    std::fs::create_dir_all("target/solids")?;
    std::fs::write("target/solids/replay.html", include_str!("viewer.html").replace("/*frames*/", &data))
}
