//! Screen-space refinement for meshes that retain an analytic source.
use crate::{Camera, Mesh, Scene};
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct Curve {
    radius: f64,
    base: usize,
    current: usize,
    limit: usize,
    build: Arc<dyn Fn(usize) -> Mesh + Send + Sync>,
}

impl Mesh {
    pub(crate) fn curved(
        mut self,
        radius: f32,
        base: usize,
        limit: usize,
        build: impl Fn(usize) -> Mesh + Send + Sync + 'static,
    ) -> Self {
        self.curve = Some(Curve {
            radius: f64::from(radius),
            base,
            current: base,
            limit: limit.max(base),
            build: Arc::new(build),
        });
        self
    }
}

impl Curve {
    fn segments(&self, pixels: f64, tolerance: Option<f64>) -> usize {
        let Some(error) = tolerance else {
            return self.base;
        };
        // Sagitta of an inscribed regular polygon, measured in output pixels.
        let deviation = |n: usize| {
            pixels * (1. - (std::f64::consts::PI / n as f64).cos())
        };
        let mut count = self.base;
        while count < self.limit && deviation(count) > error {
            count = (count * 2).min(self.limit);
        }
        count
    }
}

impl Scene {
    /// Rebuild only when a projected curve crosses a discrete detail level.
    /// None restores the authored meshes for reproducible fixed-AA comparisons.
    pub fn refine_curves(&mut self, camera: Camera, size: [u32; 2], tolerance: Option<f64>) {
        if !self.meshes().iter().any(|mesh| {
            mesh.curve.is_some()
        }) {
            return;
        }
        let scale = f64::from(size[0].min(size[1])) * camera.zoom / (2. * camera.radius);
        let mut radii = vec![0.0_f64; self.meshes().len()];
        for draw in self.draws() {
            let mesh = &self.meshes()[draw.mesh.index()];
            let Some(curve) = &mesh.curve else {
                continue;
            };
            let magnification = draw
                .transform
                .x_axis
                .truncate()
                .length()
                .max(draw.transform.y_axis.truncate().length())
                .max(draw.transform.z_axis.truncate().length());
            let mut projected = curve.radius * magnification * scale;
            if camera.perspective {
                let center = draw.transform.transform_point3(mesh.bounds().center());
                let depth = (center - camera.target).dot(camera.axis());
                let distance = 3.6 * camera.radius;
                let near = distance - depth - mesh.bounds().radius() * magnification;
                projected *= distance / near.max(0.05 * camera.radius);
            }
            let radius = &mut radii[draw.mesh.index()];
            *radius = radius.max(projected);
        }
        for (index, pixels) in radii.into_iter().enumerate() {
            if let Some(curve) = &self.meshes()[index].curve {
                let count = curve.segments(pixels, tolerance);
                if count != curve.current {
                    let mut next = curve.clone();
                    next.current = count;
                    let mut mesh = (curve.build)(count);
                    mesh.curve = Some(next);
                    self.replace_mesh(index, mesh);
                }
            }
        }
    }
}
