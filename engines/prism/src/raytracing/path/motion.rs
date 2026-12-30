//! Correspondence is geometric. Radiometric history rejection belongs to the filter.
use super::{Film, Pixel, capture::Geometry};
use glam::{DVec2, Vec2, Vec3};
use rayon::prelude::*;

struct Visibility {
    object: u32,
    depth: f32,
}

/// One previous pinhole view per continuous shot. Reset on cuts and seeks.
#[derive(Default)]
pub struct Motion {
    previous: Option<(Geometry, Vec<Visibility>)>,
}

impl Motion {
    pub fn reset(&mut self) {
        self.previous = None;
    }

    /// Write screen-space motion and validity without filtering radiance.
    pub fn update(&mut self, film: &mut Film) {
        let current = &film.geometry;
        let prior = self
            .previous
            .as_ref()
            .filter(|(old, _)| {
                old.scene == current.scene && old.size == current.size
            });
        let visible = film
            .pixels
            .par_iter_mut()
            .enumerate()
            .map(|(index, p)| {
                p.accepted = false;
                p.motion = Vec2::ZERO;
                p.motion_valid = false;
                if let Some((old, pixels)) = prior {
                    project(index, p, current, old, pixels);
                }
                Visibility {
                    object: p.object,
                    depth: p.depth,
                }
            })
            .collect();
        self.previous = Some((current.clone(), visible));
    }
}

fn project(index: usize, p: &mut Pixel, current: &Geometry, old: &Geometry, pixels: &[Visibility]) {
    let Some((mesh, transform)) = old.objects.get(&p.owner) else {
        return;
    };
    let Some((now, current_transform)) = current.objects.get(&p.owner) else {
        return;
    };
    if mesh.topology != now.topology {
        return;
    }
    let streamed = current.streams.contains_key(&now.revision);
    let local = if streamed {
        let Some(stream) = old.streams.get(&mesh.revision) else {
            return;
        };
        if current.prior.get(&now.revision) != Some(&stream.vertices) {
            return;
        }
        p.uv.extend(f32::from_bits(p.triangle)).as_dvec3()
    } else {
        if old.streams.contains_key(&mesh.revision) {
            return;
        }
        let start = p.triangle as usize * 3;
        let Some(corners) = mesh.vertices().get(start..start + 3) else {
            return;
        };
        // Reuse the current hit's barycentrics on the previous triangle.
        let a = Vec3::from(corners[0].position).as_dvec3();
        let b = Vec3::from(corners[1].position).as_dvec3();
        let c = Vec3::from(corners[2].position).as_dvec3();
        a + (b - a) * f64::from(p.uv.x) + (c - a) * f64::from(p.uv.y)
    };
    let point = transform.transform_point3(local);
    let distance = 3.6 * old.camera.radius - (point - old.camera.target).dot(old.camera.axis());
    let [w, h] = current.size;
    let size = DVec2::new(f64::from(w), f64::from(h));
    let uv = old.camera.project(point, size);
    if distance <= 0. || !uv.is_finite() || uv.min_element() < 0. || uv.cmpge(size).any() {
        return;
    }
    let q = &pixels[uv.y as usize * w as usize + uv.x as usize];
    if q.object != p.object || (q.depth - distance as f32).abs() > 0.012 * distance as f32 {
        return;
    }
    let xy = DVec2::new((index % w as usize) as f64, (index / w as usize) as f64) + 0.5;
    if streamed
        || mesh.revision != now.revision
        || transform != current_transform
        || old.camera != current.camera
    {
        p.motion = (uv - xy).as_vec2();
    }
    p.motion_valid = true;
}
