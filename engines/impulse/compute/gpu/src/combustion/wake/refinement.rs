//! Sparse two-level Eulerian transport over the projected wake.
//! The map holds one-based slots. Zero selects the parent reconstruction.
mod coupling;
use super::{Buffer, CommandEncoder, Device, Kernel, Wake, storage};
use crate::compute::{download, uniform};
use coupling::Coupling;

const SOURCE: &str = include_str!("../../../../../gas/wake_refine.wgsl");

#[derive(Clone, Copy, Debug)]
pub struct RefinementSettings {
    pub focus: [f32; 3],
    pub radius: f32,
    pub gradient: f32,
    pub spin: f32,
    pub relaxation: f32,
    pub capacity: u32,
}

pub struct Refinement {
    coupling: Option<Coupling>,
    layers: u32,
    settings: RefinementSettings,
    blocks: u32,
    ranks: Buffer,
    counts: Buffer,
    tiles: Buffer,
    maps: [Buffer; 2],
    fields: [Buffer; 2],
    provisional: Buffer,
    current: usize,
    mark: Kernel,
    assign: Kernel,
    predict: Kernel,
    balance: Kernel,
}

impl Refinement {
    /// Construct after setting the vertical extent of the base wake.
    pub fn new(device: &Device, wake: &Wake, settings: RefinementSettings) -> Self {
        for x in settings.focus {
            assert!(x.is_finite());
        }
        for x in [settings.gradient, settings.spin, settings.relaxation] {
            assert!(x > 0. && x.is_finite());
        }
        assert!(settings.radius.is_finite() && settings.radius >= 0.);
        let layers = wake.layers;
        let blocks = 64 * 20 * layers.div_ceil(4);
        let n = u64::from(blocks);
        let bytes = u64::from(settings.capacity) * 512 * 16;
        assert!((1..=blocks).contains(&settings.capacity));
        assert!(bytes <= u64::from(device.limits().max_storage_buffer_binding_size));
        Self {
            coupling: None,
            layers,
            settings,
            blocks,
            ranks: storage(device, n * 8),
            counts: storage(device, (n / 256) * 16),
            tiles: storage(device, u64::from(settings.capacity) * 4),
            maps: [storage(device, n * 4), storage(device, n * 4)],
            fields: [storage(device, bytes), storage(device, bytes)],
            provisional: storage(device, bytes),
            current: 0,
            mark: Kernel::new(device, SOURCE, "mark"),
            assign: Kernel::new(device, SOURCE, "assign_tiles"),
            predict: Kernel::new(device, SOURCE, "predict_children"),
            balance: Kernel::new(device, SOURCE, "balance_children"),
        }
    }

    /// Enable before the first tick. Use Wake::advance_coupled to step both levels.
    pub fn enable_coupling(&mut self, device: &Device) {
        self.coupling = Some(Coupling::new(device, self.settings.capacity));
    }

    pub fn coupled(&self) -> bool {
        self.coupling.is_some()
    }

    /// Concentration is a nonnegative u32 count per wake cell. Only the
    /// tagging criterion depends on it. This pass never changes marker mass.
    pub fn advance(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        wake: &Wake,
        concentration: &Buffer,
        reset: bool,
    ) {
        assert!(!self.coupled(), "Use Wake::advance_coupled for two-way coupling");
        let params = self.prepare(device, encoder, wake, concentration, reset, &wake.velocity);
        self.reconcile(device, encoder, wake, &params, &self.provisional);
    }

    pub(super) fn finish(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        wake: &Wake,
        params: &Buffer,
    ) {
        self.coupling.as_ref().unwrap().finish(device, encoder, self, params, wake);
    }

    pub(super) fn prepare(
        &mut self,
        device: &Device,
        encoder: &mut CommandEncoder,
        wake: &Wake,
        concentration: &Buffer,
        reset: bool,
        input: &Buffer,
    ) -> Buffer {
        assert_eq!(self.layers, wake.layers);
        assert_eq!(concentration.size(), u64::from(self.layers) * 256 * 80 * 4);
        let substeps = if self.coupled() {
            2
        } else {
            1
        };
        let mut step = wake.dt / substeps as f32;
        if reset {
            self.current = 0;
            encoder.clear_buffer(&self.maps[0], 0, None);
            step = 0.;
        }
        let old = self.current;
        self.current = 1 - old;
        let next = self.current;
        let cfg = self.settings;
        let [hx, hy, hz] = wake.spacing;
        let [x, y, z] = cfg.focus;
        let params = uniform(
            device,
            &[
                [hx, hy, hz, step],
                [
                    x / hx - 0.5,
                    (y - wake.span[1] / 4.) / hy - 0.5,
                    (z - wake.bottom) / hz - 0.5,
                    cfg.radius,
                ],
                [
                    f32::from_bits(self.layers),
                    f32::from_bits(self.blocks),
                    f32::from_bits(cfg.capacity),
                    0.,
                ],
                [cfg.gradient, cfg.spin, cfg.relaxation, (substeps - 1) as f32],
            ],
        );
        encoder.clear_buffer(&self.tiles, 0, None);
        self.mark.dispatch(
            device,
            encoder,
            self.blocks,
            &[
                (0, &params),
                (1, input),
                (2, concentration),
                (3, &self.maps[old]),
                (4, &self.ranks),
                (5, &self.counts),
            ],
        );
        self.assign.dispatch(
            device,
            encoder,
            self.blocks,
            &[
                (0, &params),
                (4, &self.ranks),
                (5, &self.counts),
                (6, &self.maps[next]),
                (7, &self.tiles),
            ],
        );
        for stage in 0..substeps {
            let history = if stage == 0 {
                &self.fields[old]
            } else {
                // The first substep already landed in the new atlas.
                encoder.copy_buffer_to_buffer(
                    &self.maps[next],
                    0,
                    &self.maps[old],
                    0,
                    self.maps[next].size(),
                );
                &self.fields[next]
            };
            let destination = if stage + 1 == substeps {
                &self.provisional
            } else {
                &self.fields[next]
            };
            self.predict.dispatch(
                device,
                encoder,
                cfg.capacity * 512,
                &[
                    (0, &params),
                    (1, input),
                    (3, &self.maps[old]),
                    (6, &self.maps[next]),
                    (7, &self.tiles),
                    (8, &wake.faces),
                    (9, history),
                    (10, destination),
                ],
            );
        }
        if let Some(coupling) = &self.coupling {
            // Curl storage is dead after the vortex and LES passes.
            coupling.restrict(device, encoder, self, &params, input, &wake.vortices);
        }
        params
    }

    fn reconcile(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        wake: &Wake,
        params: &Buffer,
        prediction: &Buffer,
    ) {
        let next = self.current;
        let cfg = self.settings;
        self.balance.dispatch(
            device,
            encoder,
            (cfg.capacity * 64).next_multiple_of(256),
            &[
                (0, params),
                (1, &wake.velocity),
                (6, &self.maps[next]),
                (7, &self.tiles),
                (8, &wake.faces),
                (10, &self.fields[next]),
                (11, prediction),
            ],
        );
    }

    pub fn buffers(&self) -> (&Buffer, &Buffer) {
        (&self.maps[self.current], &self.fields[self.current])
    }

    /// Optional blocking inspection after submission. Counts requested blocks
    /// before the capacity limit, in descending priority order.
    pub fn requested(&self, device: &Device, queue: &wgpu::Queue) -> [u32; 4] {
        let groups = download::<[u32; 4]>(device, queue, &self.counts, (self.blocks / 256) as usize);
        let mut sum = [0; 4];
        for group in groups {
            for k in 0..4 {
                sum[k] += group[k];
            }
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::{headless, upload};
    use athena_impulse::airflow::{Airflow, Boundary};

    const N: usize = 256 * 80 * 17;
    type Row = [f32; 4];

    fn setup() -> (Device, wgpu::Queue, Wake, RefinementSettings) {
        let (device, queue, _) = pollster::block_on(headless()).unwrap();
        let mut wake = Wake::new(&device, [4., 1.25, 7.], 1. / 192.);
        wake.configure(&device, &Airflow::default(), &Boundary::default(), 3.84375);
        assert_eq!(wake.layers, 17);
        let cfg = RefinementSettings {
            focus: [2., 0.625, 4.10],
            radius: 0.09,
            gradient: 16.,
            spin: 32.,
            relaxation: 56.,
            capacity: 128,
        };
        (device, queue, wake, cfg)
    }

    fn step(
        level: &mut Refinement,
        wake: &Wake,
        device: &Device,
        queue: &wgpu::Queue,
        concentration: &[u32],
        reset: bool,
    ) -> (Vec<u32>, Vec<Row>) {
        let mass = upload(device, concentration);
        let mut encoder = device.create_command_encoder(&Default::default());
        level.advance(device, &mut encoder, wake, &mass, reset);
        queue.submit([encoder.finish()]);
        let (map, data) = level.buffers();
        (
            download(device, queue, map, level.blocks as usize),
            download(device, queue, data, level.settings.capacity as usize * 512),
        )
    }

    fn tile(x: usize, y: usize, z: usize) -> usize {
        x / 4 + 64 * (y / 4 + 20 * (z / 4))
    }

    fn cell(x: usize, y: usize, z: usize) -> usize {
        x + 256 * (y + 80 * z)
    }

    fn offset(map: &[u32], x: usize, y: usize, z: usize) -> Option<usize> {
        let slot = map[tile(x, y, z)] as usize;
        if slot == 0 {
            return None;
        }
        let local = x % 4 + 4 * (y % 4 + 4 * (z % 4));
        Some((slot - 1) * 512 + local * 8)
    }

    fn transfer_errors(
        map: &[u32],
        data: &[Row],
        rows: &[Row],
        spacing: [f32; 3],
    ) -> (f32, f32, f32, usize) {
        let mut flux = 0_f32;
        let mut scalar = 0_f32;
        let mut divergence = 0_f32;
        let mut checked = 0;
        for z in 1..16 {
            for y in 1..79 {
                for x in 1..255 {
                    let Some(j) = offset(&map, x, y, z) else {
                        continue;
                    };
                    let i = cell(x, y, z);
                    let center = rows[i];
                    let mut sum = [0_f32; 4];
                    let mut coarse = 0.;
                    let adjacent = [
                        offset(&map, x - 1, y, z),
                        offset(&map, x, y - 1, z),
                        offset(&map, x, y, z - 1),
                    ];
                    let strides = [1, 256, 20480];
                    for axis in 0..3 {
                        coarse += (center[axis] - rows[i - strides[axis]][axis]) / spacing[axis];
                    }
                    for k in 0..8 {
                        let mut div = 0.;
                        sum[3] += data[j + k][3] / 8.;
                        assert!(data[j + k][3] >= 0.);
                        for axis in 0..3 {
                            let high = data[j + k][axis];
                            let bit = 1 << axis;
                            let low = if k & bit != 0 {
                                sum[axis] += high / 4.;
                                data[j + k - bit][axis]
                            } else if let Some(q) = adjacent[axis] {
                                data[q + k + bit][axis]
                            } else {
                                rows[i - strides[axis]][axis]
                            };
                            div += 2. * (high - low) / spacing[axis];
                        }
                        assert!(div.is_finite());
                        divergence = divergence.max((div - coarse).abs());
                    }
                    for axis in 0..3 {
                        flux = flux.max((sum[axis] - center[axis]).abs());
                    }
                    scalar = scalar.max((sum[3] - center[3]).abs());
                    checked += 1;
                }
            }
        }
        (flux, scalar, divergence, checked)
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn coupled_uniform_flow_and_feedback_on_moving_patches() {
        let (device, queue, wake, mut cfg) = setup();
        cfg.spin = 1e6;
        let mut fine = Refinement::new(&device, &wake, cfg);
        fine.enable_coupling(&device);
        let mut cells = vec![[0.25_f32, -0.125, 0.0625, 0., 0., 0.75, 0., 0.]; 128_usize.pow(3)];
        let parent = upload(&device, &cells);
        let advance = |level: &mut Refinement, reset: bool, x: usize| {
            let mut marker = vec![0u32; N];
            marker[cell(x, 32, 9)] = 500;
            let density = upload(&device, &marker);
            let mut encoder = device.create_command_encoder(&Default::default());
            wake.advance_coupled(&device, &mut encoder, &parent, reset, level, &density);
            queue.submit([encoder.finish()]);
            let (map, field) = level.buffers();
            let map = download::<u32>(&device, &queue, map, level.blocks as usize);
            let fine_rows =
                download::<Row>(&device, &queue, field, level.settings.capacity as usize * 512);
            let velocity = download::<Row>(&device, &queue, wake.field(), N);
            let errors = transfer_errors(&map, &fine_rows, &velocity, wake.spacing);
            eprintln!(
                "coupled flux {}, thermal {}, divergence {}, cells {}",
                errors.0, errors.1, errors.2, errors.3
            );
            assert!(errors.0 < 2e-6 && errors.1 < 2e-6 && errors.2 < 1e-4 && errors.3 > 1000);
            velocity
        };
        advance(&mut fine, true, 32);
        let constant = advance(&mut fine, false, 36);
        for row in constant {
            for (u, expected) in row.into_iter().zip([0.25, -0.125, 0.0625, 0.75]) {
                assert!((u - expected).abs() < 2e-5);
            }
        }
        for (i, entry) in cells.iter_mut().enumerate() {
            entry[0] = 0.3 * ((i / 128 % 128) as f32 * 0.31).sin();
            entry[1] = 0.25 * ((i % 128) as f32 * 0.57).cos();
        }
        queue.write_buffer(&parent, 0, bytemuck::cast_slice(&cells));
        let replay = |level: &mut Refinement| {
            advance(level, true, 32);
            advance(level, false, 36);
            advance(level, false, 40)
        };
        let coupled = replay(&mut fine);
        let repeated = replay(&mut fine);
        assert_eq!(coupled, repeated);
        let mut encoder = device.create_command_encoder(&Default::default());
        for tick in 0..3 {
            wake.advance(&device, &mut encoder, &parent, tick == 0);
        }
        queue.submit([encoder.finish()]);
        let baseline = download::<Row>(&device, &queue, wake.field(), N);
        let mut feedback = 0_f32;
        for (new, old) in coupled.iter().zip(baseline) {
            for j in 0..3 {
                feedback = feedback.max((new[j] - old[j]).abs());
            }
        }
        eprintln!("MAC feedback {feedback}");
        assert!(feedback > 1e-5 && feedback < 0.1);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn tags_follow_interfaces_spin_and_budget() {
        let (device, queue, wake, mut cfg) = setup();
        cfg.radius = 0.03;
        cfg.capacity = 75;
        let mut fine = Refinement::new(&device, &wake, cfg);
        let uniform = [0.25_f32, -0.125, 0.0625, 0.75];
        let mut rows = vec![uniform; N];
        queue.write_buffer(wake.field(), 0, bytemuck::cast_slice(&rows));
        let mut density = vec![0_u32; N];
        density[cell(34, 18, 10)] = 18;
        let (a, field) = step(&mut fine, &wake, &device, &queue, &density, true);
        let j = offset(&a, 34, 18, 10).unwrap();
        assert_eq!(field[j..j + 8], [uniform; 8]);
        assert_eq!(fine.requested(&device, &queue)[2], 1);
        density[cell(34, 18, 10)] = 12;
        density[cell(50, 58, 10)] = 12;
        let (b, _) = step(&mut fine, &wake, &device, &queue, &density, false);
        assert!(offset(&b, 34, 18, 10).is_some());
        assert!(offset(&b, 50, 58, 10).is_none());
        density[cell(34, 18, 10)] = 0;
        density[cell(50, 58, 10)] = 90;
        let (c, _) = step(&mut fine, &wake, &device, &queue, &density, false);
        assert!(offset(&c, 34, 18, 10).is_none());
        assert!(offset(&c, 50, 58, 10).is_some());
        // Oversubscribe spin requests. The focus and interface must survive.
        for (i, row) in rows.iter_mut().enumerate() {
            row[1] = (i % 2) as f32;
        }
        queue.write_buffer(wake.field(), 0, bytemuck::cast_slice(&rows));
        let (d, _) = step(&mut fine, &wake, &device, &queue, &density, true);
        assert!(fine.requested(&device, &queue)[3] > cfg.capacity);
        assert!(offset(&d, 128, 40, 8).is_some());
        assert!(offset(&d, 50, 58, 10).is_some());
        let mut active = Vec::new();
        for slot in &d {
            if *slot != 0 {
                active.push(*slot);
            }
        }
        active.sort_unstable();
        assert_eq!(active, (1..=cfg.capacity).collect::<Vec<_>>());
        let (again, _) = step(&mut fine, &wake, &device, &queue, &density, true);
        assert_eq!(d, again);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn flux_and_heat_survive_sparse_transport() {
        let (device, queue, wake, cfg) = setup();
        let mut fine = Refinement::new(&device, &wake, cfg);
        let mut rows = vec![[0_f32; 4]; N];
        for (i, row) in rows.iter_mut().enumerate() {
            let x = (i % 256) as f32;
            let y = (i / 256 % 80) as f32;
            let z = (i / 20480) as f32;
            *row = [
                0.23 * (y * 0.2 + z * 0.4).sin() + 0.0003 * x,
                0.16 * (x * 0.25 + z * 0.45).cos(),
                0.19 * (x * 0.35 + y * 0.3).sin(),
                0.5 + 0.49 * (y * 0.25 + x * 0.4).sin(),
            ];
        }
        queue.write_buffer(wake.field(), 0, bytemuck::cast_slice(&rows));
        let mut density = vec![0; N];
        let mut flux = 0_f32;
        let mut scalar = 0_f32;
        let mut divergence = 0_f32;
        let mut checked = 0;
        let mut history_change = 0_f32;
        let mut first: Option<f32> = None;
        for tick in 0..3 {
            density[cell(10 + tick * 4, 14, 10)] = 100;
            let (map, data) = step(&mut fine, &wake, &device, &queue, &density, tick == 0);
            if let Some(initial) = first {
                let j = offset(&map, 128, 40, 8).unwrap();
                history_change = history_change.max((data[j][3] - initial).abs());
            } else {
                first = Some(data[offset(&map, 128, 40, 8).unwrap()][3]);
            }
            let errors = transfer_errors(&map, &data, &rows, wake.spacing);
            flux = flux.max(errors.0);
            scalar = scalar.max(errors.1);
            divergence = divergence.max(errors.2);
            checked += errors.3;
        }
        eprintln!(
            "AMR cells {checked}, flux {flux}, heat {scalar}, divergence {divergence}, history {history_change}"
        );
        assert!(checked > 1000 && history_change > 1e-6);
        assert!(flux < 1e-6 && scalar < 1e-6 && divergence < 5e-5);
    }

    #[test]
    #[ignore = "requires compute adapter"]
    fn refinement_retreats_from_cut_faces_and_replays() {
        use athena_impulse::airflow::{Obstacle, Point};

        let (device, queue, mut wake, cfg) = setup();
        let floor = Boundary {
            solids: vec![Obstacle::Plane {
                point: Point::new(0., 0., 4.095),
                normal: Point::new(0., 0., 1.),
            }],
            thickness: 0.,
            drag: 0.,
        };
        wake.configure(&device, &Airflow::default(), &floor, 3.84375);
        let mut level = Refinement::new(&device, &wake, cfg);
        let input = vec![[0.5_f32, 0., 0., 0.75]; N];
        queue.write_buffer(wake.field(), 0, bytemuck::cast_slice(&input));
        let density = vec![0; N];
        let (map, initial) = step(&mut level, &wake, &device, &queue, &density, true);
        let cut = offset(&map, 128, 40, 8).unwrap();
        let open = offset(&map, 128, 40, 9).unwrap();
        assert_eq!(initial[cut][3], -1.);
        assert_eq!(initial[open], input[0]);
        let mut moved = density.clone();
        moved[cell(246, 20, 10)] = 700;
        step(&mut level, &wake, &device, &queue, &moved, false);
        let (reset, final_rows) = step(&mut level, &wake, &device, &queue, &density, true);
        assert_eq!(reset, map);
        for slot in map {
            if slot != 0 {
                let first = (slot - 1) as usize * 512;
                assert_eq!(initial[first..first + 512], final_rows[first..first + 512]);
            }
        }
    }
}
