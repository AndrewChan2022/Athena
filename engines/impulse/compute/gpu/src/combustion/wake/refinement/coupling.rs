//! Factor the composite projection into a fine smoother, global wake
//! pressure solve and local zero-mean divergence correction.
use super::*;

const COMPOSITE: &str = concat!(
    include_str!("../../../../../../gas/wake_refine.wgsl"),
    "\n",
    include_str!("../../../../../../gas/wake_coupled.wgsl"),
);
const SWEEPS: usize = 6;

pub(super) struct Coupling {
    divergence: Kernel,
    relax: Kernel,
    reflux: Kernel,
    lift: Kernel,
    rhs: Buffer,
    impulse: [Buffer; 2],
}

impl Coupling {
    pub(super) fn new(device: &Device, capacity: u32) -> Self {
        let bytes = u64::from(capacity) * 512 * 4;
        Self {
            divergence: Kernel::new(device, COMPOSITE, "fine_divergence"),
            relax: Kernel::new(device, COMPOSITE, "fine_relax"),
            reflux: Kernel::new(device, COMPOSITE, "reflux"),
            lift: Kernel::new(device, COMPOSITE, "lift_response"),
            rhs: storage(device, bytes),
            impulse: [storage(device, bytes), storage(device, bytes)],
        }
    }

    pub(super) fn restrict(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        level: &Refinement,
        params: &Buffer,
        input: &Buffer,
        register: &Buffer,
    ) {
        let n = level.settings.capacity * 512;
        let map = &level.maps[level.current];
        let field = &level.provisional;
        self.divergence.dispatch(
            device,
            encoder,
            n,
            &[(0, params), (1, input), (6, map), (7, &level.tiles), (11, field), (13, &self.rhs)],
        );
        encoder.clear_buffer(&self.impulse[0], 0, None);
        let groups = [0, 1].map(|i| {
            self.relax.bind(
                device,
                &[
                    (0, params),
                    (6, map),
                    (7, &level.tiles),
                    (11, field),
                    (12, &self.impulse[i]),
                    (13, &self.impulse[1 - i]),
                    (14, &self.rhs),
                ],
            )
        });
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for sweep in 0..SWEEPS {
                self.relax.run(&mut pass, &groups[sweep % 2], n);
            }
        }
        self.reflux.dispatch(
            device,
            encoder,
            level.layers * 256 * 80,
            &[
                (0, params),
                (1, input),
                (6, map),
                (10, register),
                (11, field),
                (12, &self.impulse[SWEEPS % 2]),
            ],
        );
    }

    pub(super) fn finish(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        level: &Refinement,
        params: &Buffer,
        wake: &Wake,
    ) {
        // The old atlas is dead after the second substep.
        let lifted = &level.fields[1 - level.current];
        self.lift.dispatch(
            device,
            encoder,
            level.settings.capacity * 512,
            &[
                (0, params),
                (1, &wake.velocity),
                (6, &level.maps[level.current]),
                (7, &level.tiles),
                (10, lifted),
                (11, &level.provisional),
                (12, &self.impulse[SWEEPS % 2]),
                (15, &wake.vortices),
            ],
        );
        level.reconcile(device, encoder, wake, params, lifted);
    }
}
