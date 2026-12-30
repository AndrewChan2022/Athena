//! Independent moving 3D liquid domains for every parcel leaving a rim.
//! Only the display field is downsampled. Labeling uses the full liquid grid.
use super::{Layout, Ligament, Surface};
use crate::film::Droplet;
use glam::{DQuat, DVec3, IVec3};
use std::sync::atomic::{AtomicUsize, Ordering};

const DISPLAY: Layout = Layout {
    size: IVec3::new(32, 16, 16),
};
const RATE: f64 = 8.;

struct Component {
    cells: usize,
    center: DVec3,
    velocity: DVec3,
}

impl Ligament {
    fn components(&self) -> Vec<Component> {
        // Freudenthal tetrahedra join each vertex to all positive
        // coordinate subsets and their negatives, including the body diagonal.
        let [x, y, z] = self.stride;
        let links = [x, y, z, x + y, x + z, y + z, x + y + z];
        let mut seen = vec![false; self.phi.len()];
        let mut stack = Vec::new();
        let mut groups = Vec::new();
        for &(seed, _) in &self.points {
            if seen[seed] || self.phi[seed] <= 0. {
                continue;
            }
            let mut center = DVec3::ZERO;
            let mut velocity = DVec3::ZERO;
            let mut cells = 0;
            seen[seed] = true;
            stack.push(seed);
            while let Some(i) = stack.pop() {
                cells += 1;
                let p = DVec3::new((i % y) as f64, ((i % z) / y) as f64, (i / z) as f64);
                center += p - self.grid.size.as_dvec3() * 0.5 + DVec3::new(0., 0.5, 0.5);
                for (a, d) in self.stride.into_iter().enumerate() {
                    velocity[a] += (self.velocity[i][a] + self.velocity[i - d][a]) * 0.5;
                }
                for d in links {
                    for j in [i - d, i + d] {
                        if !seen[j] && self.phi[j] > 0. {
                            seen[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            groups.push(Component {
                cells,
                center: center * (self.h * self.radius / cells as f64),
                velocity: velocity * (self.radius / (self.capillary * cells as f64)),
            });
        }
        groups
    }

    fn record(&self) -> Box<[i8]> {
        let stride = self.grid.size.x / DISPLAY.size.x;
        let mut result = vec![-127; DISPLAY.index(DISPLAY.size) + 1];
        for p in DISPLAY.cells() {
            let v = self.phi[self.grid.index(p * stride)];
            let magnitude = (v.abs() * 64.).round().clamp(1., 127.) as i8;
            result[DISPLAY.index(p)] = if v > 0. {
                magnitude
            } else {
                -magnitude
            };
        }
        result.into_boxed_slice()
    }
}

pub struct Packet {
    pub source: Droplet,
    pub children: Vec<Droplet>,
    pub resolution: usize,
    pub split_age: f64,
    pub end_age: f64,
    scale: f64,
    period: f64,
    frames: Vec<Box<[i8]>>,
}

impl Packet {
    fn solve(source: Droplet, density: f64, tension: f64, viscosity: f64, resolution: usize) -> Self {
        let mut jet = Ligament::new(source.volume, density, tension, viscosity, resolution);
        let period = jet.time_scale() / RATE;
        let mut frames = vec![jet.record()];
        let mut split = None;
        let mut groups = Vec::new();
        // Continue through recoil. Require sustained disconnection. A
        // surviving single component is reported as such, never cut by hand.
        for step in 1..=64 {
            jet.advance_to(period * f64::from(step));
            frames.push(jet.record());
            groups = jet.components();
            if groups.len() < 2 {
                split = None;
            } else {
                split.get_or_insert(step);
            }
            if step >= 40 && split.is_some_and(|s| {
                step >= s + 6
            }) {
                break;
            }
        }
        assert!(!groups.is_empty());
        let end_age = period * (frames.len() - 1) as f64;
        let birth = source.birth + end_age;
        let origin = source.position(birth);
        let velocity = source.velocity_at(birth);
        let rotation = DQuat::from_rotation_arc(DVec3::X, source.axis);
        let mut mean = DVec3::ZERO;
        let mut drift = DVec3::ZERO;
        let mut cells = 0;
        for c in &groups {
            cells += c.cells;
            mean += c.center * c.cells as f64;
            drift += c.velocity * c.cells as f64;
        }
        let mut children = Vec::with_capacity(groups.len());
        for c in groups {
            let fraction = c.cells as f64 / cells as f64;
            children.push(Droplet {
                birth,
                axis: source.axis,
                center: origin + rotation * (c.center - mean / cells as f64),
                velocity: velocity + rotation * (c.velocity - drift / cells as f64),
                volume: source.volume * fraction,
                surfactant: source.surfactant * fraction,
            });
        }
        Self {
            source,
            children,
            resolution,
            split_age: split.map_or(f64::INFINITY, |step| {
                f64::from(step) * period
            }),
            end_age,
            scale: jet.length_scale(),
            period,
            frames,
        }
    }

    /// World-space liquid mesh during breakup. After handoff use children.
    pub fn surface(&self, time: f64) -> Option<Surface> {
        let age = time - self.source.birth;
        if age < 0. || age >= self.end_age {
            return None;
        }
        let clock = age / self.period;
        let i = (clock.floor() as usize).min(self.frames.len() - 2);
        let t = clock - i as f64;
        let field: Vec<_> = self.frames[i].iter().zip(&self.frames[i + 1]).map(|(&a, &b)| {
            f64::from(a) * (1. - t) + f64::from(b) * t
        }).collect();
        let dx = self.scale * 0.5;
        let shift = DVec3::new(0., 0.5, 0.5) * (self.scale / self.resolution as f64);
        let origin = shift - DISPLAY.size.as_dvec3() * (0.5 * dx);
        let mut mesh = Surface::contour(&field, DISPLAY, origin, dx, 1e-6);
        let rotation = DQuat::from_rotation_arc(DVec3::X, self.source.axis);
        let center = self.source.position(time);
        for p in &mut mesh.vertices {
            *p = center + rotation * *p;
        }
        Some(mesh)
    }
}

pub struct LigamentSpray {
    pub packets: Vec<Packet>,
}

impl LigamentSpray {
    /// Parallel work stealing with deterministic output order. No sharing
    /// of flow solutions between packets of similar size.
    pub fn solve(sources: &[Droplet], density: f64, tension: f64, viscosity: f64) -> Self {
        let workers = std::thread::available_parallelism().map_or(1, usize::from).min(16);
        let largest = sources.iter().enumerate().max_by(|(_, a), (_, b)| {
            a.volume.total_cmp(&b.volume)
        }).map(|(i, _)| {
            i
        });
        let cursor = AtomicUsize::new(0);
        let mut results = std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for _ in 0..workers.min(sources.len()) {
                jobs.push(scope.spawn(|| {
                    let mut solved = Vec::new();
                    loop {
                        let index = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&source) = sources.get(index) else {
                            break;
                        };
                        let resolution = if largest == Some(index) {
                            8
                        } else {
                            4
                        };
                        let packet = Packet::solve(source, density, tension, viscosity, resolution);
                        solved.push((index, packet));
                    }
                    solved
                }));
            }
            let mut ordered = Vec::with_capacity(sources.len());
            for job in jobs {
                ordered.extend(job.join().expect("ligament solver worker failed"));
            }
            ordered
        });
        results.sort_unstable_by_key(|(index, _)| {
            *index
        });
        Self {
            packets: results.into_iter().map(|(_, packet)| {
                packet
            }).collect(),
        }
    }
}
