# Impulse

Impulse is a headless multiphysics engine. Its [CPU library](lib.rs) runs without a renderer. [GPU fields](compute/gpu/src/lib.rs) adds wgpu compute paths. The [architecture guide](../../docs/Impulse-Architecture.md) covers solver assumptions, spatial search, pressure projection and coupling.

## Examples

From the workspace root, the mechanism example writes a fixed-step trace to standard output.

~~~sh
cargo run --release --locked -p athena-impulse --example mechanism
cargo test --release --locked -p athena-impulse
~~~

The [broad-phase benchmark](benchmarks/broad_phase.rs) and [Poisson benchmark](benchmarks/poisson.rs) isolate spatial search and linear systems. The [solid examples](examples/solids) and [multiphysics examples](examples/multiphysics) illustrate how to combine components.

For GPU comparisons on a native adapter, run the opt-in tests serially.

~~~sh
cargo test --release --locked -p impulse-fields -- --include-ignored --test-threads=1
~~~

See the [Athena framework](../../frameworks/athena) for surface conversion and visualization.
