# Athena

**Build a scene in Rust. Simulate it with Impulse. See it in Prism or render a film with Prism RT.**

[**Live examples ↗**](https://andrewchan2022.github.io/Athena/) · [Example source](showcase/README.md) · [First frame](docs/Getting-Started.md) · [Python & WebGPU](docs/Bindings.md) · [Build it yourself](docs/Rebuilding-Athena.md) · [Architecture](#architecture) · [License](#license)

<p align="center">
    <a href="https://andrewchan2022.github.io/Athena/tealight/film.html">
        <img src="showcase/tealight/after.png" width="100%" alt="After the flame · Smoke curls left from the glowing wick of a tea light on a mirror.">
    </a>
</p>

**[▶ After the flame · 4 seconds](https://andrewchan2022.github.io/Athena/tealight/film.html)** &nbsp;·&nbsp; [Render the shot](showcase/tealight/README.md) &nbsp;·&nbsp; [Scene in Rust](apps/cinema/projects/morning/tealight.rs) &nbsp;·&nbsp; [Try the interactive study](https://andrewchan2022.github.io/Athena/tealight/index.html#flame)

A gust puts out the flame. [Smoke](showcase/tealight/after.png) curls from the glowing wick. Impulse simulates the burn and the drifting plume. Prism RT traces the light through the plume and off the mirror. [Compare with the camera footage](showcase/tealight/README.md#after-the-flame).

**[Candle airflow implementation guide](docs/physics/airflow/README.md)** · Follow the gust from the inlet to the smoke plume, with the CFD equations, turbulence models, GPU kernels and validation exercises.

Athena is a procedural 3D framework for engineering visualization and animation. Use one engine on its own, or bring simulation, geometry, lighting and camera motion together in an Athena project. Cinema is the included production application. Scenes are authored in code.

## First frame

Install stable Rust with Cargo and a native linker. From a terminal with access to a graphics adapter, try the built-in coupling.

~~~sh
git clone https://github.com/AndrewChan2022/Athena.git
cd Athena
cargo run --release --locked -p athena-prism --bin prism -- --scene coupling
~~~

Drag to orbit. Click a part to pick it. To write a PNG without opening a window, add `--size 800x600 --capture target/coupling.png`. For a CPU-only first run, use `cargo run --release --locked -p athena-impulse --example mechanism`.

| [Inspect an assembly](engines/prism/src/samples/cad.rs) | [Cut through a flange](engines/prism/src/geometry/section.rs) | [Read a scalar field](engines/prism/src/samples/cae.rs) |
|---|---|---|
| ![Coupling](showcase/images/coupling.png) | ![Section](showcase/images/section.png) | ![Beam](showcase/images/beam.png) |
| `--scene coupling` | `--scene section` | `--scene beam` |

**Borrow an example** from the [showcase](showcase/README.md). In the [live gallery](https://andrewchan2022.github.io/Athena/), open any of the 17 Prism scenes and select **View code** to copy a working HTML page, Python snippet or Cargo command. Each links to its Rust source. The two tea light examples include a standalone WebGPU shader and a filmed comparison.

## Prism RT gallery

[Material study](showcase/README.md#still-life) · [Mug, egg and candle](docs/images/still-life.png) · [Source](apps/cinema/projects/morning/materials)

| [Nested glass](showcase/README.md#glass-and-caustics) | [Frosted transmission](showcase/README.md#glass-and-caustics) | [Fluted vessels](showcase/README.md#fluted-vessels) |
|---|---|---|
| ![Glass and an air bubble](docs/images/glass.png) | ![Rough amber glass](docs/images/frosted.png) | ![Glazed vessels with metal lids](docs/images/vessels.png) |
| [Gear train](showcase/README.md#gears-and-bearing) | [Bearing](showcase/README.md#gears-and-bearing) | [Focused light](showcase/README.md#glass-and-caustics) |
| ![Polished steel and brass gears](docs/images/gears.png) | ![Ball bearing and cage](docs/images/bearing.png) | ![Caustic under a sphere](docs/images/caustic.png) |

To render a small glass study, use the optional `rt` feature on a **Vulkan device with ray queries**.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene glass --size 480x320 --spp 64 --bounces 12 --capture target/glass.png
~~~

[![A sheet of liquid wood rises from the tabletop, carrying the grain into the splash](docs/images/production.png)](docs/Athena-Architecture.md#6-liquid-reconstruction-and-shutter-sampling)

*After the drop* · A frame from *An Unlikely Morning*. The liquid carries the grain as the surface stretches. [Follow the reconstruction algorithm](docs/Athena-Architecture.md#6-liquid-reconstruction-and-shutter-sampling).

## Architecture

![Impulse advances the simulation. Athena builds a renderable scene. Prism draws the viewport or traces a film.](docs/images/architecture.svg)

The diagram follows one frame. A CAD client can go straight to Prism. A solver can stop at a CSV trace. The Cargo workspace keeps each library and application at its own package boundary.

| Component | Capabilities | Start in the source |
|---|---|---|
| [Impulse](docs/Impulse-Architecture.md) | Rigid contact, joints, fracture, XPBD, FEM, FLIP/APIC, SPH, MPM, gases and heat | [CPU library](engines/impulse/lib.rs) · [GPU compute](engines/impulse/compute/gpu) |
| [Athena](docs/Athena-Architecture.md) | Event-aware motion caches, surface reconstruction, materials, lights, lenses and compositing | [Library](frameworks/athena/lib.rs) · [Standalone client](frameworks/athena/tests/standalone.rs) |
| [Prism](docs/Prism-Architecture.md) | Scene graph, CAD lines, Hex8 fields, section caps, picking, animation and frame inspection | [Scene](engines/prism/src/scene.rs) · [GPU passes](engines/prism/src/gpu/schedule.rs) |
| [Prism RT](docs/Prism-RT-Architecture.md) | Ray-query diagnostics, path tracing, optical media, caustics, shutter sampling and linear film output | [Acceleration](engines/prism/src/raytracing/acceleration.rs) · [Integrator](engines/prism/src/raytracing/path/integrator.wgsl) |
| [Cinema](apps/cinema/README.md) | Shot evaluation, rendering and validation for Morning and Aurum | [Shot controller](apps/cinema/projects/morning/mod.rs) · [Production scripts](apps/cinema/production) |

## Choose a starting point

- **Rust** · [Write a renderer client](docs/Getting-Started.md#use-prism-from-rust), [run a CPU simulation](engines/impulse/examples/mechanism.rs) or [draw a GPU-resident beam](frameworks/athena/examples/live_fem.rs).
- **Python** · [Build the native extension](docs/Bindings.md#python) and [read pixels and graph attachments as NumPy arrays](engines/prism/examples/first_frame.py).
- **Browser** · [Build the WASM package](docs/Bindings.md#webgpu) and [copy a single HTML page](showcase/web/starter.html). Both bindings expose the Prism viewport. Prism RT runs natively.
- **Implementers** · [Rebuild the pipeline in stages](docs/Rebuilding-Athena.md), from a face table and a contact impulse to a path integral and an EXR.
- **Contributors** · [Build, test and validate](CONTRIBUTING.md).

## License

Athena is source-available under [MITNC-1.0](LICENSE) (`LicenseRef-MITNC-1.0`). The license includes an exclusion for Anthropic and its affiliates and conditions on redistribution. Read the terms before reusing code or examples. The [CIE spectral data and third-party components](THIRD_PARTY.md) retain their own licenses.
