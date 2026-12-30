//! Receiver-independent selection of refractive objects for path guiding.
use super::{Bsdf, NodeId, PathTracer, Scene};
use glam::{DVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet};

pub(super) const LIMIT: usize = 8;
pub(super) type Targets = [[f32; 4]; LIMIT];

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum Mode {
    #[default]
    Off,
    Manual(DVec3, f32),
    Automatic,
}

pub(super) fn refractors(materials: &BTreeMap<NodeId, Bsdf>) -> BTreeSet<NodeId> {
    let mut ids = BTreeSet::new();
    for (&id, material) in materials {
        if matches!(material, Bsdf::Glass { .. } | Bsdf::Medium { .. } | Bsdf::RoughGlass { .. } | Bsdf::Boundary { .. }) {
            ids.insert(id);
        }
    }
    ids
}

#[derive(Clone, Copy)]
struct Sphere {
    center: DVec3,
    radius: f64,
}

fn select(mut candidates: Vec<Sphere>, origin: DVec3) -> Targets {
    // Prefer larger objects. Nested boundaries still participate in transport,
    // but do not need several proposals for the same angular footprint.
    candidates.sort_by(|a, b| {
        b.radius.total_cmp(&a.radius)
    });
    let mut chosen = Vec::<Sphere>::new();
    let mut targets = Targets::default();
    for sphere in candidates {
        if chosen.iter().any(|outer| {
            sphere.center.distance(outer.center) + sphere.radius <= outer.radius
        }) {
            continue;
        }
        let center = (sphere.center - origin).as_vec3();
        let radius = sphere.radius as f32;
        if !center.is_finite() || !radius.is_finite() || radius <= 0. {
            continue;
        }
        targets[chosen.len()] = center.extend(radius).to_array();
        chosen.push(sphere);
        if chosen.len() == LIMIT {
            break;
        }
    }
    targets
}

impl PathTracer {
    /// Choose up to eight visible refractive objects per shutter time.
    /// Replaces any manual guide. Disable to restore ordinary sampling.
    pub fn set_automatic_caustics(&mut self, enabled: bool) {
        let mode = if enabled {
            Mode::Automatic
        } else {
            Mode::Off
        };
        self.set_guiding(mode);
    }

    pub(super) fn set_guiding(&mut self, mode: Mode) {
        if self.guiding != mode {
            self.guiding = mode;
            self.reset();
        }
    }

    /// Number of guide spheres submitted at the most recent sample time.
    pub fn caustic_target_count(&self) -> usize {
        let Some(history) = &self.history else {
            return 0;
        };
        history.targets.iter().take_while(|sphere| {
            sphere[3] > 0.
        }).count()
    }

    pub(super) fn targets(&self, scene: &Scene, origin: DVec3) -> Targets {
        match self.guiding {
            Mode::Off => {
                return Targets::default();
            }
            Mode::Manual(center, radius) => {
                let mut result = Targets::default();
                result[0] = (center - origin).as_vec3().extend(radius).to_array();
                return result;
            }
            Mode::Automatic => {}
        }
        self.object_targets(scene, origin, &self.refractors)
    }

    pub(super) fn object_targets(
        &self,
        scene: &Scene,
        origin: DVec3,
        ids: &BTreeSet<NodeId>,
    ) -> Targets {
        let mut candidates = Vec::new();
        for draw in scene.draws() {
            if !ids.contains(&draw.id) {
                continue;
            }
            let mesh = &scene.meshes()[draw.mesh.index()];
            // Resident triangle streams can replace an unrelated placeholder.
            // Without current CPU bounds the BSDF alone covers these paths.
            if self.cache.streams.contains_key(&mesh.revision) {
                continue;
            }
            let local = mesh.bounds().center();
            let center = draw.transform.transform_point3(local);
            let mut squared = 0_f64;
            for vertex in mesh.vertices() {
                let offset = Vec3::from(vertex.position).as_dvec3() - local;
                let world = draw.transform.transform_vector3(offset);
                squared = squared.max(world.length_squared());
            }
            candidates.push(Sphere {
                center,
                radius: squared.sqrt() * 1.00001,
            });
        }
        select(candidates, origin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_and_partially_overlapping_spheres() {
        let origin = DVec3::splat(1e9);
        let mut candidates = vec![
            Sphere {
                center: origin + DVec3::X,
                radius: 0.5,
            },
            Sphere {
                center: origin,
                radius: 2.,
            },
            Sphere {
                center: origin + 2. * DVec3::X,
                radius: 1.,
            },
        ];
        let result = select(candidates.clone(), origin);
        assert_eq!(result[0], [0., 0., 0., 2.]);
        assert_eq!(result[1], [2., 0., 0., 1.]);
        assert_eq!(result[2], [0.; 4]);
        for i in 1..=12 {
            candidates.push(Sphere {
                center: origin + DVec3::Y * f64::from(i + 4),
                radius: 0.25,
            });
        }
        assert_eq!(select(candidates, origin)[LIMIT - 1][3], 0.25);
    }
}
