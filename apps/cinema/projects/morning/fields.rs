//! Convert live Impulse GPU simulation fields to an indexed surface or emitting medium.
use super::bridge::Stage;
use anyhow::Result;
use glam::{DVec3, Vec3, Vec4};
use athena_impulse::core::snapshot::Skin;
use athena_prism::{
    NodeId,
    capture::Headless,
    raytracing::path::{ResidentMesh, ResidentVolume, Volume},
};
use athena::geometry::meshing::height_surface;
use athena::rt::{Crown, Plume, Spray, SurfaceStream};
use impulse_fields::{CELLS, Field, Fields, SPRAY, STEPS, compute::download};

#[derive(Default)]
pub struct State {
    pub water: Skin,
    pub drops: Vec<Vec4>,
    pub plume: Option<Volume>,
    pub medium: Option<ResidentVolume>,
    pub meshes: Vec<ResidentMesh>,
    pub readback: u64,
}

pub enum CandleView {
    Studio,
    Pool,
    Runoff,
    Flame,
}

pub enum Exchange {
    Cpu,
    Fire(Plume),
    Burner {
        candle: Box<super::burner::Candle>,
        view: CandleView,
    },
    Water {
        surface: Box<SurfaceStream>,
        node: NodeId,
        crown: Option<(Box<Crown>, NodeId)>,
        spray: Option<(Spray, NodeId)>,
        cached: Option<(u32, Vec<ResidentMesh>)>,
    },
}

impl Exchange {
    pub fn new(gpu: &Headless, stage: &mut Stage, shot: u32, mode: &str) -> Result<Self> {
        let device = &gpu.device;
        match (shot, mode) {
            (_, "cpu") => Ok(Self::Cpu),
            (6, "combustion") => Ok(Self::Burner {
                candle: Box::new(super::burner::Candle::new(gpu)?),
                view: CandleView::Studio,
            }),
            (6, "coupled" | "coupled-pool" | "coupled-runoff" | "coupled-flame") => Ok(Self::Burner {
                candle: Box::new(super::burner::Candle::coupled(gpu, stage)?),
                view: match mode {
                    "coupled-pool" => CandleView::Pool,
                    "coupled-runoff" => CandleView::Runoff,
                    "coupled-flame" => CandleView::Flame,
                    _ => CandleView::Studio,
                },
            }),
            (6, "gpu") => Ok(Self::Fire(Plume::new(device)?)),
            (4, "gpu" | "surface" | "fine") => {
                let fine = mode == "fine";
                let (side, dx, slots, crown) = if fine {
                    let node = stage.add_crown();
                    (
                        impulse_fields::FINE_SIDE as usize,
                        0.015,
                        impulse_fields::FINE_SPRAY,
                        Some((Box::new(Crown::new(device)?), node)),
                    )
                } else {
                    (192, 0.03, SPRAY, None)
                };
                let spray = if mode != "surface" {
                    Some((Spray::new(device, slots, 0x8000_0000)?, stage.add_spray()))
                } else {
                    None
                };
                Ok(Self::Water {
                    surface: Box::new(SurfaceStream::water(device, [side, side], dx, -1.5)?),
                    crown,
                    node: stage.water_node(),
                    spray,
                    cached: None,
                })
            }
            _ => anyhow::bail!("gpu supports splash and candle, combustion and coupled require candle, surface and fine require splash"),
        }
    }

    pub fn advance(
        &mut self,
        gpu: &Headless,
        fields: &mut Fields,
        shot: u32,
        seconds: f32,
    ) -> Result<State> {
        let mut state = State::default();
        let device = &gpu.device;
        let queue = &gpu.queue;
        if shot == 4 {
            let time = crate::shots::splash_time(seconds);
            let step = (time * fields.steps_per_second() as f32).round() as u32;
            fields.advance(device, queue, Field::Splash, step);
            if let Self::Water {
                surface,
                node,
                crown,
                spray,
                cached,
            } = self
            {
                if let Some((tick, meshes)) = cached
                    && *tick == step
                {
                    state.meshes = meshes.clone();
                } else {
                    let mut encoder = device.create_command_encoder(&Default::default());
                    state.meshes.push(surface.encode_deformation(
                        device,
                        &mut encoder,
                        fields.current(),
                        *node,
                        1,
                    )?);
                    if let Some((sheet, id)) = crown {
                        state.meshes.push(sheet.encode(device, &mut encoder, fields.current(), *id)?);
                    }
                    if let Some((pack, id)) = spray {
                        state.meshes.push(pack.encode(
                            device,
                            &mut encoder,
                            &fields.particles,
                            *id,
                            1,
                        )?);
                    }
                    queue.submit([encoder.finish()]);
                    *cached = Some((step, state.meshes.clone()));
                }
                if spray.is_some() {
                    return Ok(state);
                }
            } else {
                let grid = download::<Vec4>(device, queue, fields.current(), 192 * 192);
                state.readback += 192 * 192 * 16;
                let mut heights = Vec::with_capacity(grid.len());
                for cell in grid {
                    heights.push(cell.x);
                }
                state.water = height_surface([192, 192], &heights, 0.03, -1.5)?;
            }
            state.readback += u64::from(SPRAY) * 32;
            let particles = download::<[Vec4; 2]>(device, queue, &fields.particles, SPRAY as usize);
            for [position, _] in particles {
                // Preserve launch slots. Inactive drops are culled by the scene.
                state.drops.push(position);
            }
        } else if shot == 6 {
            if let Self::Burner { candle, .. } = self {
                let (volume, wax) = candle.sample(gpu, seconds)?;
                state.medium = Some(volume);
                state.meshes.extend(wax);
                return Ok(state);
            }
            let step = (seconds * STEPS as f32).round() as u32 + 80;
            fields.advance(device, queue, Field::Fire, step);
            if let Self::Fire(pack) = self {
                let mut encoder = device.create_command_encoder(&Default::default());
                state.medium = Some(pack.encode(device, &mut encoder, fields.current())?);
                queue.submit([encoder.finish()]);
                return Ok(state);
            }
            let grid = download::<Vec4>(device, queue, fields.current(), CELLS as usize);
            state.readback += CELLS * 16;
            state.plume = Some(plume(&grid));
        }
        Ok(state)
    }
}

fn plume(grid: &[Vec4]) -> Volume {
    let mut cells = Vec::with_capacity(grid.len());
    for (index, cell) in grid.iter().enumerate() {
        let z = (index / 4096) as f32;
        let smoke = cell.x.max(0.);
        let heat = ((cell.y - 0.065) / 0.64).clamp(0., 1.) * (z / 2.3).min(1.);
        let flame = Vec3::new(49., 6. + 19. * heat, 0.36 + 3. * heat) * heat;
        let base = Vec3::new(0.4, 8., 31.) * heat * (-0.58 * z).exp();
        cells.push((flame + base).extend(22. * smoke + 3. * heat).to_array());
    }
    // 2.5 cm lateral cells, 5 cm vertical. Cell (31.5,31.5,0) is the wick.
    Volume {
        min: DVec3::new(-0.8, -0.8, 1.425),
        max: DVec3::new(0.8, 0.8, 4.625),
        size: [64; 3],
        cells,
        albedo: [0.73, 0.81, 0.9],
    }
}
