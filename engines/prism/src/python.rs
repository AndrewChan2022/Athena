//! In-process native adapter. A session owns a device and retains its interactive viewport.
use crate::{
    Mode, Renderer, Viewport,
    capture::Headless,
    geometry::hex::{Cell, Volume},
    samples::{cae, catalog, demo},
};
use glam::{DVec2, DVec3};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};

fn error(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

#[pyclass(unsendable)]
struct Session {
    gpu: Headless,
    renderer: Renderer,
    port: Viewport,
    model: demo::Model,
    array_cells: Option<usize>,
}

#[pymethods]
impl Session {
    #[new]
    fn new(scene: &str) -> PyResult<Self> {
        let model = demo::build(scene).map_err(error)?;
        let gpu = pollster::block_on(Headless::open()).map_err(error)?;
        let renderer = Renderer::new(&gpu.device, &gpu.queue);
        Ok(Self {
            gpu,
            renderer,
            port: Viewport::default(),
            model,
            array_cells: None,
        })
    }

    #[getter]
    fn adapter(&self) -> String {
        format!("{} / {:?}", self.gpu.info.name, self.gpu.info.backend)
    }

    fn load(&mut self, id: &str) -> PyResult<()> {
        self.model = demo::build(id).map_err(error)?;
        self.array_cells = None;
        Ok(())
    }

    fn mesh(&mut self, path: std::path::PathBuf) -> PyResult<()> {
        self.model = demo::load(&path, "input").map_err(error)?;
        self.array_cells = None;
        Ok(())
    }

    fn hex8(&mut self, xyz: &[u8], connectivity: &[u8]) -> PyResult<()> {
        if xyz.is_empty()
            || connectivity.is_empty()
            || !xyz.len().is_multiple_of(24)
            || !connectivity.len().is_multiple_of(32)
        {
            return Err(PyValueError::new_err("expected XYZ float64 and Hex8 uint32 rows"));
        }
        let mut volume = Volume {
            points: Vec::with_capacity(xyz.len() / 24),
            labels: Vec::with_capacity(xyz.len() / 24),
            cells: Vec::with_capacity(connectivity.len() / 32),
        };
        for (i, row) in xyz.as_chunks::<24>().0.iter().enumerate() {
            let p = DVec3::from_array(bytemuck::pod_read_unaligned(row));
            if !p.is_finite() {
                return Err(PyValueError::new_err("nonfinite position"));
            }
            volume.points.push(p);
            volume.labels.push(u32::try_from(i + 1).map_err(error)?);
        }
        for (i, row) in connectivity.as_chunks::<32>().0.iter().enumerate() {
            let nodes: [u32; 8] = bytemuck::pod_read_unaligned(row);
            for (k, &n) in nodes.iter().enumerate() {
                if n as usize >= volume.points.len() || nodes[..k].contains(&n) {
                    return Err(PyValueError::new_err(format!("bad connectivity in cell {i}")));
                }
            }
            volume.cells.push(Cell {
                id: u32::try_from(i + 1).map_err(error)?,
                group: 0,
                nodes,
            });
        }
        self.model = cae::volume_model(&volume, "Hex8", false).map_err(error)?;
        self.array_cells = Some(volume.cells.len());
        Ok(())
    }

    fn values(&mut self, data: &[u8], low: f32, high: f32) -> PyResult<()> {
        if self.array_cells != Some(data.len() / 4)
            || !data.len().is_multiple_of(4)
            || !low.is_finite()
            || !high.is_finite()
            || low >= high
        {
            return Err(PyValueError::new_err(
                "load Hex8 arrays first and supply one value per cell and an increasing range",
            ));
        }
        let values: Vec<f32> = data.as_chunks::<4>().0.iter().copied().map(f32::from_ne_bytes).collect();
        if !values.iter().copied().all(f32::is_finite) {
            return Err(PyValueError::new_err("nonfinite cell values"));
        }
        let scene = &mut self.model.scene;
        let mesh = scene.mesh_mut(scene.draws()[0].mesh);
        let mut vertices = mesh.vertices().to_vec();
        for vertex in &mut vertices {
            vertex.value = values[vertex.element as usize - 1];
        }
        mesh.patch(0, &vertices).map_err(error)?;
        self.model.view.field.range = [low, high];
        self.model.view.field.invalid = false;
        self.model.view.mode = Mode::Scalar;
        Ok(())
    }

    fn seek(&mut self, time: f64) -> PyResult<()> {
        if !(0.0..=1.0).contains(&time) {
            return Err(PyValueError::new_err("time must be in [0,1]"));
        }
        self.model.seek(time);
        Ok(())
    }

    #[pyo3(signature = (*, mode="mesh", width=1.0, hidden=false, crease=32.0, bias=0.000003, opacity=0.84))]
    fn lines(&mut self, mode: &str, width: f32, hidden: bool, crease: f32, bias: f32, opacity: f32) -> PyResult<()> {
        if !(0.0..=16.0).contains(&width) || !(0.0..=180.0).contains(&crease)
            || !(0.0..=1.0).contains(&bias) || !(0.0..=1.0).contains(&opacity) {
            return Err(PyValueError::new_err("invalid line style"));
        }
        self.model.view.lines = crate::LineStyle {
            mode: mode.parse().map_err(error)?,
            hidden,
            crease_degrees: crease,
            depth_bias: bias,
            opacity,
            ..Default::default()
        };
        self.model.view.edges = width * 0.5;
        Ok(())
    }

    fn pick(
        &self,
        x: f64,
        y: f64,
        size: [u32; 2],
    ) -> PyResult<Option<(u32, u32, [f64; 3])>> {
        let [w, h] = size;
        if !x.is_finite() || !y.is_finite() || w == 0 || h == 0 {
            return Err(PyValueError::new_err("invalid picking coordinates or viewport"));
        }
        if x < 0.0 || y < 0.0 || x >= w as f64 || y >= h as f64 {
            return Ok(None);
        }
        let pixel = DVec2::new(x, y);
        let extent = DVec2::new(w as f64, h as f64);
        let hit = self.model.scene.pick(&self.model.view, pixel, extent, false);
        Ok(hit.map(|h| (h.element, h.nearest_point, h.position.to_array())))
    }

    fn orbit(&mut self, x: f64, y: f64) -> PyResult<()> {
        if !x.is_finite() || !y.is_finite() {
            return Err(PyValueError::new_err("invalid camera delta"));
        }
        self.model.view.camera.orbit(DVec2::new(x, y));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (*, mode=None, aa=None, quality=None, edges=None, ao=None, shadows=None, exposure=None))]
    fn configure(
        &mut self,
        mode: Option<&str>,
        aa: Option<&str>,
        quality: Option<&str>,
        edges: Option<f32>,
        ao: Option<bool>,
        shadows: Option<bool>,
        exposure: Option<f32>,
    ) -> PyResult<()> {
        let mut v = self.model.view;
        if let Some(name) = mode {
            v.mode = match name {
                "studio" => Mode::Studio,
                "scalar" => Mode::Scalar,
                "normals" => Mode::Normals,
                "matcap" => Mode::MatCap,
                _ => return Err(PyValueError::new_err("unknown mode")),
            };
        }
        let preset = match (quality, aa) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err("choose quality or aa")),
            (Some(name), None) => name.parse().map_err(error)?,
            (None, Some(name)) => crate::QualityPreset::Fixed(name.parse().map_err(error)?),
            (None, None) => self.model.quality,
        };
        v.aa = preset.sampling(false);
        v.ao = ao.unwrap_or(v.ao);
        v.shadows = shadows.unwrap_or(v.shadows);
        v.edges = edges.unwrap_or(v.edges);
        v.exposure = exposure.unwrap_or(v.exposure);
        if !(0.0..=8.0).contains(&v.edges) || !v.exposure.is_finite() || v.exposure <= 0. {
            return Err(PyValueError::new_err("invalid edges or exposure"));
        }
        self.model.view = v;
        self.model.quality = preset;
        Ok(())
    }

    fn render<'py>(&mut self, py: Python<'py>, size: [u32; 2]) -> PyResult<Bound<'py, PyBytes>> {
        self.model.prepare_frame(size, false);
        let m = &self.model;
        self.renderer.render(&m.scene, &m.view, size, &mut self.port).map_err(error)?;
        let image = self.gpu.read(&self.port).map_err(error)?;
        Ok(PyBytes::new(py, image.as_raw()))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let u = &self.port.upload;
        let stats = PyDict::new(py);
        stats.set_item("line_bytes", u.line_bytes)?;
        stats.set_item("geometry_bytes", u.geometry_bytes)?;
        stats.set_item("instance_bytes", u.instance_bytes)?;
        stats.set_item("allocations", u.allocations)?;
        stats.set_item("triangles", u.triangles)?;
        stats.set_item("shadow_reused", u.shadow_reused)?;
        stats.set_item("generation", self.port.generation)?;
        Ok(stats)
    }

    fn inspect<'py>(&mut self, py: Python<'py>, size: [u32; 2]) -> PyResult<Bound<'py, PyDict>> {
        self.model.prepare_frame(size, false);
        let m = &self.model;
        let data = self.gpu.inspect(&self.renderer, &m.scene, &m.view, size).map_err(error)?;
        let frame = PyDict::new(py);
        let buffers = PyDict::new(py);
        let ids: Vec<_> = data.objects.iter().map(|id| {
            id.0
        }).collect();
        frame.set_item("objects", ids)?;
        frame.set_item("graph", data.plan.describe())?;
        for pass in &data.plan.passes {
            for &(key, desc) in &pass.outputs {
                let life = &data.plan.resources[key];
                buffers.set_item(
                    key,
                    (
                        pass.name,
                        format!("{:?}", desc.format),
                        desc.capture_size(),
                        life.slot,
                        life.first,
                        life.last,
                        PyBytes::new(py, &data.buffers[key]),
                    ),
                )?;
            }
        }
        frame.set_item("buffers", buffers)?;
        Ok(frame)
    }

    fn profile(&mut self, size: [u32; 2]) -> PyResult<Vec<(&'static str, f64)>> {
        self.model.prepare_frame(size, false);
        let m = &self.model;
        self.gpu.profile(&self.renderer, &m.scene, &m.view, size, &mut self.port).map_err(error)
    }
}

#[pyfunction]
fn scenes() -> Vec<&'static str> {
    catalog::CATALOG.iter().filter(|case| {
        case.available()
    }).map(|case| {
        case.id
    }).collect()
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Session>()?;
    module.add_function(wrap_pyfunction!(scenes, module)?)?;
    Ok(())
}
