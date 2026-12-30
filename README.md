# Athena

**A Rust framework for procedural 3D scenes, physics simulation and rendering.**

Athena connects the Impulse physics engine to the Prism renderer. Use it to turn a simulation into a scene, follow moving objects across frames and render the result in a viewport or with an offline path tracer. Cinema is a working example of that pipeline.

[Quick start](#quick-start) · [Architecture](docs/Athena-Architecture.md) · [Physics](docs/Impulse-Architecture.md) · [Ray tracing](docs/Prism-RT-Architecture.md) · [Contributing](CONTRIBUTING.md)

![A wooden worktop breaks into a splash of wood-grained liquid in side light](docs/images/production.png)

*After the drop* from *An Unlikely Morning*. A frame from Cinema’s wooden splash sequence, rendered with Prism RT. The liquid surface carries the grain as it moves.

## Quick start

Install a current stable Rust toolchain with Cargo and a native linker. Run these commands from the repository root.

~~~sh
git clone https://github.com/AndrewChan2022/Athena.git
cd Athena
cargo run --release --locked -p athena-impulse --example mechanism
~~~

The example swings a hinged arm through a stack of blocks. It prints a CSV trace of the simulation for 1,200 ticks and needs no graphics device.

### Explore a scene

With a native graphics adapter and a desktop session, run the Prism viewer.

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --scene coupling
~~~

| Mechanical assembly | Section through a flange | Scalar field |
|---|---|---|
| ![An assembled mechanical coupling](engines/prism/showcase/images/coupling.png) | ![Sectioned flange with an open bore](engines/prism/showcase/images/section.png) | ![Scalar values on a discretized beam](engines/prism/showcase/images/beam.png) |

Use `--list` to inspect available examples. Use `--mesh path/to/mesh.msh` to open a supported binary Gmsh mesh.

### Render an image

The following example uses the optional `rt` feature and needs a Vulkan device and driver with ray-query support. It produces a PNG in the build directory.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene cornell --size 384x384 --spp 32 --capture target/cornell.png
~~~

For a native GPU preview without ray queries, see [Cinema](apps/cinema/README.md). For a deforming solid rendered directly from GPU buffers, see the [live cantilever](frameworks/athena/examples/live_fem.rs).

## Workspace

| Package | Role | Start here |
|---|---|---|
| [`athena`](frameworks/athena) | Motion caches, scene publication, geometry reconstruction, camera and compositing | [Standalone client](frameworks/athena/tests/standalone.rs) |
| [`athena-impulse`](engines/impulse) | Rigid contact, deformable bodies, fracture, liquids, gases and heat | [Examples](engines/impulse/examples) |
| [`impulse-fields`](engines/impulse/compute/gpu) | GPU solvers and device-resident state | [Compute tests](engines/impulse/compute/gpu/tests) |
| [`athena-prism`](engines/prism) | Engineering visualization, mesh inspection and optional Prism RT path tracing | [Renderer guide](engines/prism/README.md) |
| [`athena-cinema`](apps/cinema) | Morning and Aurum scene programs, render jobs and validation | [Shot guide](apps/cinema/README.md) |

The framework is a Rust library. Projects assemble scenes in code. The desktop UI belongs to Prism. A general visual node editor is outside the current release.

## Use Athena from Rust

For a local checkout next to your project, add this dependency to your project’s manifest.

~~~toml
[dependencies]
athena = { path = "../Athena/frameworks/athena" }
~~~

Add `features = ["rt"]` inside the braces for hardware ray tracing. A simulation-only client can depend directly on `athena-impulse` at `../Athena/engines/impulse`.

## Tests

~~~sh
cargo test --locked --release -p athena-impulse
cargo test --locked --release -p athena --test standalone
cargo test --locked --release --workspace --all-targets --features rt
~~~

The last command builds the RT code and runs the default test selection. [Contributing](CONTRIBUTING.md) covers opt-in device tests and Cinema validation.

## License

Athena’s original software is released under the [MIT License](LICENSE). The CIE-derived spectral data has a [separate attribution and license](THIRD_PARTY.md).
