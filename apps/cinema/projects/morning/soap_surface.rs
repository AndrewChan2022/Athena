//! Geometry for the closed film, receding sheet and swept liquid.
//! Thickness stays attached to radial directions in the unit sphere chart.
use anyhow::Result;
use glam::{DMat4, DVec3};
use athena_impulse::film::{CapillaryShape, Front, RimState};
use athena_prism::geometry::{Surface, solids};
use athena_prism::{Material, Mesh, Scene, Vertex};
use athena_prism::raytracing::path::{Bsdf, Lighting};
use std::f64::consts::{PI, TAU};

#[derive(Default)]
pub(super) struct Skin {
    closed: Option<Mesh>,
    last: Option<CapillaryShape>,
}

fn circle(axis: DVec3, count: usize) -> Vec<DVec3> {
    let u = axis.any_orthonormal_vector();
    let v = axis.cross(u);
    let mut ring = Vec::with_capacity(count);
    for i in 0..count {
        let (s, c) = (TAU * i as f64 / count as f64).sin_cos();
        ring.push(u * c + v * s);
    }
    ring
}

fn vertex(shape: CapillaryShape, n: DVec3) -> Vertex {
    let (point, area) = shape.surface(n);
    Vertex::new(point.as_vec3(), area.normalize().as_vec3())
}

impl Skin {
    pub fn sheet(
        &mut self,
        shape: CapillaryShape,
        count: usize,
        hole: Option<Front>,
    ) -> Result<Mesh> {
        if hole.is_none() && self.last == Some(shape) {
            if let Some(mesh) = &self.closed {
                return Ok(mesh.clone());
            }
        }
        let (axis, angle) = match hole {
            Some(front) => (front.axis, front.angle),
            None => (DVec3::Z, 0.),
        };
        let radial = circle(axis, count);
        let rows = ((PI - angle) * count as f64 / TAU).ceil().max(2.) as usize;
        let mut surface = Surface::default();
        surface.vertices.reserve(6 * rows * count);
        let mut previous = Vec::with_capacity(count);
        let mut current = Vec::with_capacity(count);
        for row in 0..=rows {
            current.clear();
            for (i, &r) in radial.iter().enumerate() {
                let edge = match &hole {
                    Some(front) => front.angle_at(TAU * i as f64 / count as f64),
                    None => 0.,
                };
                let theta = edge + (PI - edge) * row as f64 / rows as f64;
                let (s, c) = theta.sin_cos();
                let n = if row == rows {
                    -axis
                } else {
                    axis * c + r * s
                };
                current.push(vertex(shape, n));
            }
            if row > 0 {
                for i in 0..count {
                    let j = (i + 1) % count;
                    if row == rows {
                        surface.triangle([previous[i], current[i], previous[j]], [true; 3]);
                    } else if row == 1 && angle == 0. {
                        surface.triangle([previous[i], current[i], current[j]], [true; 3]);
                    } else {
                        surface.quad([previous[i], current[i], current[j], previous[j]]);
                    }
                }
            }
            std::mem::swap(&mut current, &mut previous);
        }
        if hole.is_some() {
            // The cut changes material correspondence, even within one shutter.
            return Mesh::new(surface.vertices);
        }
        self.last = Some(shape);
        if let Some(mesh) = &mut self.closed {
            mesh.deform(surface.vertices)?;
            return Ok(mesh.clone());
        }
        let mesh = Mesh::new(surface.vertices)?;
        self.closed = Some(mesh.clone());
        Ok(mesh)
    }
}

/// Sweep a circular water cross-section around the actual cut in world
/// coordinates. Compute tube thickness from mass and deformed perimeter.
pub(super) fn rim(
    state: &RimState<'_>,
    shape: CapillaryShape,
    transform: DMat4,
    metres: f64,
    scene: &mut Scene,
    lighting: &mut Lighting,
) -> bool {
    let front = &state.front;
    if front.rim_volume <= 0. {
        return false;
    }
    const COUNT: usize = 256;
    const SIDES: usize = 12;
    let c = front.angle.cos();
    let mut points = Vec::with_capacity(COUNT);
    let mut normals = Vec::with_capacity(COUNT);
    let inverse = transform.inverse().transpose();
    for (i, r) in circle(front.axis, COUNT).into_iter().enumerate() {
        let (s, c) = front.angle_at(TAU * i as f64 / COUNT as f64).sin_cos();
        let (p, area) = shape.surface(front.axis * c + r * s);
        points.push(transform.transform_point3(p));
        normals.push(inverse.transform_vector3(area).normalize());
    }
    let mut length = 0.;
    let mut weighted_length = 0.;
    let mut areas = [0.; COUNT];
    for i in 0..COUNT {
        let ds = 0.5 * (points[i].distance(points[(i + 1) % COUNT])
            + points[i].distance(points[(i + COUNT - 1) % COUNT]));
        length += ds;
        let weight = state.weight(TAU * i as f64 / COUNT as f64);
        areas[i] = weight / ds.max(1e-15);
        weighted_length += ds * areas[i];
    }
    let volume = front.rim_volume / metres.powi(3);
    let tube = front.tube_radius(metres * length.max(1e-15)) / metres;
    let collapsed = c < 0. && length <= TAU * tube * 1.2;
    let mesh = if collapsed {
        let radius = (3. * (volume + front.film_volume / metres.powi(3)) / (4. * PI)).cbrt();
        solids::sphere_mesh(radius as f32, 48)
    } else {
        let mut rings = Vec::with_capacity(COUNT * SIDES);
        for i in 0..COUNT {
            let tube = (areas[i] * volume / (PI * weighted_length.max(1e-30))).sqrt();
            let tangent = (points[(i + 1) % COUNT] - points[(i + COUNT - 1) % COUNT]).normalize();
            let side = tangent.cross(normals[i]).normalize();
            let normal = side.cross(tangent);
            for j in 0..SIDES {
                let (a, b) = (TAU * j as f64 / SIDES as f64).sin_cos();
                let n = normal * b + side * a;
                rings.push(Vertex::new((points[i] + n * tube).as_vec3(), n.as_vec3()));
            }
        }
        let mut surface = Surface::default();
        for i in 0..COUNT {
            let a = i * SIDES;
            let b = (i + 1) % COUNT * SIDES;
            for j in 0..SIDES {
                let next = (j + 1) % SIDES;
                surface.quad([rings[a + j], rings[a + next], rings[b + next], rings[b + j]]);
            }
        }
        surface.finish()
    };
    let pose = if collapsed {
        DMat4::from_translation(transform.transform_point3(shape.surface(-front.axis).0))
    } else {
        DMat4::IDENTITY
    };
    let id = scene.add_mesh(mesh);
    let node = scene.add("liquid rim", Some(id), None, pose, Material::paint([255; 3]));
    lighting.materials.insert(node, Bsdf::Glass {
        ior: 1.333,
    });
    collapsed
}

// The active free surface comes from the local 3D flow. Reuse a sphere
// only for separate components handed off after resolved pinch-off.
pub(super) fn droplets(
    state: &RimState<'_>,
    spray: &athena_impulse::film::LigamentSpray,
    metres: f64,
    scene: &mut Scene,
    lighting: &mut Lighting,
) -> Result<()> {
    let sphere = scene.add_mesh(solids::sphere_mesh(1., 16));
    for packet in &spray.packets[..state.drops.len()] {
        if let Some(liquid) = packet.surface(state.time) {
            let center = packet.source.position(state.time);
            let radius = packet.source.radius();
            let mut normals = vec![DVec3::ZERO; liquid.vertices.len()];
            for tri in &liquid.triangles {
                let [a, b, c] = tri.map(|i| {
                    liquid.vertices[i as usize]
                });
                let area = (b - a).cross(c - a);
                for &i in tri {
                    normals[i as usize] += area;
                }
            }
            let mut vertices = Vec::with_capacity(liquid.triangles.len() * 3);
            for tri in liquid.triangles {
                for i in tri {
                    let p = (liquid.vertices[i as usize] - center) / radius;
                    let n = normals[i as usize].normalize_or_zero();
                    vertices.push(Vertex::new(p.as_vec3(), n.as_vec3()));
                }
            }
            let pose = DMat4::from_translation(center / metres)
                * DMat4::from_scale(DVec3::splat(radius / metres));
            let mesh = scene.add_mesh(Mesh::new(vertices)?);
            let node = scene.add("liquid ligament", Some(mesh), None, pose, Material::paint([255; 3]));
            lighting.materials.insert(node, Bsdf::Glass {
                ior: 1.333,
            });
            continue;
        }
        for drop in &packet.children {
            let pose = DMat4::from_translation(drop.position(state.time) / metres)
                * DMat4::from_scale(DVec3::splat(drop.radius() / metres));
            let node = scene.add("shed water", Some(sphere), None, pose, Material::paint([255; 3]));
            lighting.materials.insert(node, Bsdf::Glass {
                ior: 1.333,
            });
        }
    }
    Ok(())
}
