//! Measure actual connected regions of the reconstructed isosurface.
//! All measurements use the same model-space window for each solve.
use super::*;
use crate::offline::liquid::Capillary;
use impulse_fields::grid::Method;

fn front_span(field: &[[f32; 4]], floor: f32) -> (u32, usize, usize) {
    let mut live = vec![false; field.len()];
    let mut sectors = vec![0u16; field.len()];
    let [nx, ny, nz] = SIZE.map(|size| {
        size as usize
    });
    let mut total = 0;
    for z in 1..nz - 1 {
        if ORIGIN[2] + z as f32 * CELL < floor {
            continue;
        }
        for y in 1..ny - 1 {
            let front = -(ORIGIN[1] + y as f32 * CELL);
            if front <= 0. {
                continue;
            }
            for x in 1..nx - 1 {
                let i = (z * ny + y) * nx + x;
                if field[i][3] < 0.5 {
                    continue;
                }
                let dx = ORIGIN[0] + x as f32 * CELL;
                if dx.abs() > front || !(0.18..0.85).contains(&dx.hypot(front)) {
                    continue;
                }
                let angle = dx.atan2(front) / std::f32::consts::FRAC_PI_2 + 0.5;
                let bin = (12. * angle) as u32;
                sectors[i] = 1 << bin.min(11);
                live[i] = true;
                total += 1;
            }
        }
    }
    // Require face adjacency. Touching by a single corner does not count.
    let mut stack = Vec::new();
    let mut largest = (0, 0);
    for start in 0..field.len() {
        if !live[start] {
            continue;
        }
        stack.push(start);
        live[start] = false;
        let mut mask = 0u16;
        let mut voxels = 0;
        while let Some(i) = stack.pop() {
            mask |= sectors[i];
            voxels += 1;
            for stride in [1, nx, nx * ny] {
                for next in [i - stride, i + stride] {
                    if live[next] {
                        live[next] = false;
                        stack.push(next);
                    }
                }
            }
        }
        largest = largest.max((mask.count_ones(), voxels));
    }
    (largest.0, largest.1, total)
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn measure_front_continuity() -> Result<()> {
    measure_modes(&[Capillary::Rim, Capillary::Continuous])
}

#[test]
#[ignore = "requires Vulkan ray queries"]
fn measure_calibrated_front() -> Result<()> {
    measure_modes(&[Capillary::Calibrated])
}

fn measure_modes(modes: &[Capillary]) -> Result<()> {
    let gpu = pollster::block_on(Headless::open_rt())?;
    let d = &gpu.device;
    for &mode in modes {
        let mut liquid = Liquid::for_mode(&gpu, Method::Flip(0.94), mode);
        let mut surface = Surface::new(d, &liquid);
        for tick in std::iter::once(174).chain((204..=240).step_by(3)) {
            surface.advance(&gpu, &mut liquid, tick as f32)?;
            let read = || {
                download::<[f32; 4]>(d, &gpu.queue, &surface.filtered, COUNT as usize)
            };
            let field = read();
            for floor in [0.06, 0.10] {
                println!("span {mode:?} {tick} {floor} {:?}", front_span(&field, floor));
            }
            if let Some(sheet) = surface.sheet.take() {
                // Same particle state and committed history. Recompute the
                // contour without the plane fit, leaving the sweep keys alone.
                let mut encoder = d.create_command_encoder(&Default::default());
                surface.prepare_contour(d, &mut encoder, surface.density.committed(), &liquid);
                gpu.queue.submit([encoder.finish()]);
                let control = read();
                surface.sheet = Some(sheet);
                for floor in [0.06, 0.10] {
                    println!("span Unfitted {tick} {floor} {:?}", front_span(&control, floor));
                }
                for (before, after) in control.iter().zip(&field) {
                    assert_eq!(before[..3], after[..3]);
                    assert!(after[3].is_finite() && after[3] + 1e-6 >= before[3]);
                }
            }
        }
    }
    Ok(())
}
