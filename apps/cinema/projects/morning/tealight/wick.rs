//! Twisted, charred cotton. Curves are fixed in material space. Only
//! their radiance changes during the short exposure and cooling interval.
use super::*;
use std::f32::consts::TAU;

const SIDES: usize = 7;

fn radial(a: f32) -> Vec3 {
    Vec3::new(a.cos(), a.sin(), 0.)
}

// A parallel-transport frame keeps the fibers from twisting at inflections.
fn strand(vertices: &mut Vec<Vertex>, steps: usize, curve: impl Fn(f32) -> (Vec3, f32), tint: u8) {
    let mut side = Vec3::X;
    let mut last = [Vertex::new(Vec3::ZERO, Vec3::Z); SIDES];
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let (p, radius) = curve(t);
        let (p0, r0) = curve((t - 0.001).max(0.));
        let (p1, r1) = curve((t + 0.001).min(1.));
        let axis = (p1 - p0).normalize();
        if axis.dot(side).abs() > 0.999 {
            side = axis.any_orthonormal_vector();
        }
        side = (side - axis * axis.dot(side)).normalize();
        let binormal = axis.cross(side);
        let taper = (r1 - r0) / p1.distance(p0);
        let mut ring = last;
        for (j, corner) in ring.iter_mut().enumerate() {
            let theta = TAU * j as f32 / SIDES as f32;
            let n = side * theta.cos() + binormal * theta.sin();
            *corner = Vertex::new(p + radius * n, (n - taper * axis).normalize());
            // Wax retained between the lowest strands changes the root
            // from black char to translucent amber near the contact line.
            let wet = (1. - (p.z / 0.064).clamp(0., 1.)).powf(0.83);
            let albedo = Vec3::new(39., 31., 26.).lerp(Vec3::splat(255.), wet);
            let [r, g, b] = (albedo * (tint as f32 / 255.)).to_array();
            corner.color = [r as u8, g as u8, b as u8, 255];
        }
        if i > 0 {
            for j in 0..SIDES {
                let k = (j + 1) % SIDES;
                vertices.extend([last[j], last[k], ring[k], last[j], ring[k], ring[j]]);
            }
        }
        if i == 0 || i == steps {
            let normal = if i == 0 {
                -axis
            } else {
                axis
            };
            let mut center = Vertex::new(p, normal);
            center.color = ring[0].color;
            for j in 0..SIDES {
                let k = (j + 1) % SIDES;
                if i == 0 {
                    vertices.extend([center, ring[k], ring[j]]);
                } else {
                    vertices.extend([center, ring[j], ring[k]]);
                }
            }
        }
        last = ring;
    }
}

fn yarn(i: usize, t: f32) -> Vec3 {
    let twist = i as f32 * TAU / 3. + 5.8 * (t - 1.);
    let spread = 0.0078 + 0.0052 * t.powi(4);
    let bend = Vec3::new(-0.006 * t + 0.009 * t.powi(3), 0.003 * t, -0.016 + 0.137 * t);
    bend + spread * radial(twist)
}

fn braid() -> Result<Mesh> {
    let mut vertices = Vec::new();
    for i in 0..3 {
        let core = |t| {
            (yarn(i, t), 0.0069 + 0.0015 * t)
        };
        strand(&mut vertices, 35, core, 174);
        for j in 0..11 {
            let phi = TAU * j as f32 / 11.;
            let seed = (i * 11 + j) as f32 * 2.39996;
            let height = 1. + 0.049 * seed.sin();
            strand(
                &mut vertices,
                40,
                |u| {
                    let t = u * height;
                    let a = phi - 13. * u + 0.26 * (23. * u + seed).sin();
                    let fray = u.powi(7) * (0.004 + 0.003 * seed.cos());
                    let center = yarn(i, t) + radial(a) * (0.008 + fray);
                    let r = 0.0019 * (1. - 0.6 * u.powi(9));
                    (center, r)
                },
                (209. + 45. * seed.sin()) as u8,
            );
        }
    }
    Mesh::new(vertices)
}

fn coals(i: usize) -> Result<Mesh> {
    let mut vertices = Vec::new();
    for j in 0..5 {
        let angle = TAU * j as f32 / 5. + i as f32;
        strand(
            &mut vertices,
            7,
            |u| {
                let t = 0.96 + u * (0.088 + 0.025 * angle.cos());
                let a = angle + 0.85 * u;
                let p = yarn(i, t) + (0.006 + 0.002 * u) * radial(a);
                let r = 0.0031 * (1. - 0.76 * u.powi(3));
                (p, r)
            },
            255,
        );
    }
    Mesh::new(vertices)
}

use super::super::pool::Surface;
use athena_prism::raytracing::path::ResidentMesh;
use impulse_fields::combustion::candle::Candle as Fuel;
use impulse_fields::compute::Kernel;
use wgpu::{Buffer, BufferDescriptor, BufferUsages, CommandEncoder, Device, util::DeviceExt};

pub(crate) struct Wick {
    tips: Surface,
    thermal: Kernel,
    temperatures: Buffer,
}

impl Wick {
    pub(super) fn install(
        device: &Device,
        scene: &mut Scene,
        lighting: &mut Lighting,
        center: DVec3,
    ) -> Result<Self> {
        let root = center + DVec3::new(WICK_X, -0.009, 0.);
        let body = add(scene, "Carbonized cotton", braid()?, root, Material::paint([164, 122, 76]));
        lighting.materials.insert(body, Bsdf::Lambert);
        let mut strands = Vec::new();
        for i in 0..3 {
            for mut vertex in coals(i)?.vertices().iter().copied() {
                vertex.color = [i as u8, 0, 0, 255];
                strands.push(vertex);
            }
        }
        let mesh = Mesh::new(strands)?;
        let tip = add(scene, "Glowing fibers", mesh.clone(), root, Material::paint([255; 3]));
        lighting.materials.insert(tip, Bsdf::VertexEmitter {
            radiance: [36., 12., 4.],
        });
        Ok(Self {
            tips: Surface::ember(device, tip, &mesh),
            thermal: Kernel::new(device, include_str!("char.wgsl"), "evolve"),
            temperatures: device.create_buffer(&BufferDescriptor {
                label: Some("Previous and current char temperatures"),
                size: 32,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
        })
    }

    pub(crate) fn advance(&self, gpu: &Headless, candle: &Fuel, dt: f32, air: f32, reset: bool) {
        let device = &gpu.device;
        let mut encoder = device.create_command_encoder(&Default::default());
        let params = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Char heat exchange"),
            contents: bytemuck::cast_slice(&[dt, air, reset as u32 as f32, 0.]),
            usage: BufferUsages::UNIFORM,
        });
        self.thermal.dispatch(
            device,
            &mut encoder,
            1,
            &[(0, candle.wick()), (1, &self.temperatures), (2, &params)],
        );
        gpu.queue.submit([encoder.finish()]);
    }

    pub(crate) fn sample(&self, device: &Device, encoder: &mut CommandEncoder, fraction: f32) -> ResidentMesh {
        self.tips.incandesce(device, encoder, &self.temperatures, fraction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tealight_wick_has_valid_triangles() -> Result<()> {
        for mesh in [braid()?, coals(0)?, coals(1)?, coals(2)?] {
            assert!(!mesh.vertices().is_empty());
            for vertex in mesh.vertices() {
                let n = Vec3::from_array(vertex.normal);
                assert!((n.length() - 1.).abs() < 0.001);
                assert!(Vec3::from_array(vertex.position).is_finite());
            }
            for tri in mesh.vertices().chunks_exact(3) {
                let a = Vec3::from_array(tri[0].position);
                let b = Vec3::from_array(tri[1].position);
                let c = Vec3::from_array(tri[2].position);
                assert!((b - a).cross(c - a).length_squared() > 1e-22);
            }
        }
        Ok(())
    }
}
