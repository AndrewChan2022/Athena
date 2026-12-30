//! Sparse 8³ bricks. X stores a bitcast offset, Y a local tracking rate
//! including a one-cell halo for trilinear interpolation across boundaries.
use super::Volume;

pub(super) fn pack(volume: &Volume, emission_floor: f32) -> Option<Vec<[f32; 4]>> {
    let [nx, ny, nz] = volume.size.map(|n| {
        n as usize
    });
    if volume.cells.len() < 4096 {
        return None;
    }
    let count = nx.div_ceil(8) * ny.div_ceil(8) * nz.div_ceil(8);
    let mut table = vec![[0.; 4]; count];
    let mut page = 0;
    for z in (0..nz).step_by(8) {
        for y in (0..ny).step_by(8) {
            for x in (0..nx).step_by(8) {
                let mut rate = 0.0_f32;
                let mut occupied = false;
                for k in z.saturating_sub(1)..(z + 9).min(nz) {
                    for j in y.saturating_sub(1)..(y + 9).min(ny) {
                        for i in x.saturating_sub(1)..(x + 9).min(nx) {
                            let [r, g, b, extinction] = volume.cells[i + nx * (j + ny * k)];
                            if r.max(g).max(b) > 0. {
                                rate = rate.max(emission_floor);
                            } else if extinction == 0. {
                                continue;
                            }
                            rate = rate.max(extinction);
                            occupied |= i.wrapping_sub(x) < 8
                                && j.wrapping_sub(y) < 8
                                && k.wrapping_sub(z) < 8;
                        }
                    }
                }
                table[page][1] = rate;
                if occupied {
                    let start = table.len();
                    if start + 512 >= volume.cells.len() {
                        return None;
                    }
                    table[page][0] = f32::from_bits(start as u32);
                    table.resize(start + 512, [0.; 4]);
                    let width = (nx - x).min(8);
                    for k in 0..(nz - z).min(8) {
                        for j in 0..(ny - y).min(8) {
                            let src = x + nx * (y + j + ny * (z + k));
                            let dst = start + 8 * (j + 8 * k);
                            table[dst..dst + width].copy_from_slice(&volume.cells[src..src + width]);
                        }
                    }
                }
                page += 1;
            }
        }
    }
    Some(table)
}

#[test]
fn partial_brick_carries_empty_neighbour_majorant() {
    let mut v = Volume {
        size: [17, 16, 16],
        min: glam::DVec3::ZERO,
        max: glam::DVec3::ONE,
        cells: vec![[0.; 4]; 17 * 16 * 16],
        albedo: [0.; 3],
    };
    v.cells[16] = [1., 0., 0., 2.];
    let packed = pack(&v, 8.).unwrap();
    assert_eq!(packed.len(), 12 + 512);
    assert_eq!(packed[0], [0.; 4]);
    assert_eq!(packed[1], [0., 8., 0., 0.]);
    assert_eq!(packed[2][0].to_bits(), 12);
    assert_eq!(packed[12], v.cells[16]);
    v.cells.fill([0., 0., 0., 1.]);
    assert!(pack(&v, 8.).is_none());
}
