# Athena framework

Athena is the layer between an application’s simulation clock and Prism’s render samples. It can be used without Cinema. The [architecture guide](../../docs/Athena-Architecture.md) documents the data structures and algorithms.

## Pick a representation

- Use [motion records](core/mod.rs) and [clips](cache/mod.rs) for random access to analytic motion with stable slots. The [standalone test](tests/standalone.rs) shows a split at 0.375 seconds between fixed ticks.
- Use [`Bridge`](scene/snapshot/mod.rs) for indexed skins or changing instance populations. Supply stable keys for instances and a new surface epoch when remeshing.
- Use [resident particles](rendering/resident.rs) or [RT adapters](rendering/rt/mod.rs) to keep simulation buffers on the graphics device. The [cantilever example](examples/live_fem.rs) renders a deforming beam without feeding shutter samples back into the solver.
- For changing liquid topology, track [local correspondence](geometry/topology/mod.rs) and [sample a time-dependent contour](animation/sweep.rs). Commit graph history on simulation checkpoints.

## Run an example

Run from the workspace root. The first command needs no GPU. The second needs hardware ray queries.

~~~sh
cargo test --release --locked -p athena --test standalone
cargo run --release --locked -p athena --features rt --example live_fem -- target/live-fem
~~~

| At rest | Under load |
|---|---|
| ![Straight cantilever](../../docs/images/beam-000.png) | ![Deflected cantilever](../../docs/images/beam-009.png) |

For a shot-oriented client, follow [Cinema’s motion source](../../apps/cinema/projects/morning/motion.rs) through [scene publication](../../apps/cinema/projects/morning/bridge.rs).
