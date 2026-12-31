# Athena showcase

[Home](../README.md) · [WebGPU setup](../docs/Bindings.md#webgpu) · [Python setup](../docs/Bindings.md#python) · [Prism RT gallery](#prism-rt)

[**Launch the interactive gallery**](https://andrewchan2022.github.io/Athena/) · [Build locally](../docs/Bindings.md#webgpu) · [Download the Prism starter](https://andrewchan2022.github.io/Athena/prism.zip)

## Tea light

[**Watch the native film**](https://andrewchan2022.github.io/Athena/tealight/film.html) · [Reproduce the shot](tealight/README.md) · [Rust scene](../apps/cinema/projects/morning/tealight.rs)

<p align="center">
    <a href="https://andrewchan2022.github.io/Athena/tealight/film.html">
        <img src="tealight/filmstrip.svg" width="100%" alt="After the flame · A vertical strip of Prism RT renders with a burning tea light above and smoke curling from the wick below.">
    </a>
</p>

The film uses the native Impulse solver and Prism RT. The interactive examples below use a smaller procedural shader that runs in a browser.

[Flame](https://andrewchan2022.github.io/Athena/tealight/index.html#flame) · [Smoke](https://andrewchan2022.github.io/Athena/tealight/index.html#smoke) · [Shader and source](tealight/README.md) · [Download example](https://andrewchan2022.github.io/Athena/tealight.zip)

| Procedural WebGPU flame | Procedural WebGPU smoke |
|---|---|
| [![Live flame](tealight/flame.png)](https://andrewchan2022.github.io/Athena/tealight/index.html#flame) | [![Live smoke](tealight/smoke.png)](https://andrewchan2022.github.io/Athena/tealight/index.html#smoke) |

Use **Blow out**, **Relight** and **Draft** to control the shader. **Show filmed reference** displays one of the two [original film frames and credits](tealight/README.md#reproduce-the-filmed-frames).

## Explore a live scene

Open [the coupling](https://andrewchan2022.github.io/Athena/viewer.html#coupling) in a WebGPU browser. **View code** opens the smallest example for the selected scene. Copy the HTML, Python or command-line version. Each starts at the scene’s default pose. The HTML needs the generated `pkg/` folder. Without WebGPU you can still browse posters and read the code.

[![Prism WebGPU gallery showing an interactive section plane, controls and frame graph](../docs/images/webgpu.png)](https://andrewchan2022.github.io/Athena/viewer.html#section)

The thumbnails below open their Rust scene builders. To use any scene in the desktop viewer, replace `section` with its ID.

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --scene section
~~~

| [![Assembly](images/coupling.png)](../engines/prism/src/samples/cad.rs) | [![Sectioned flange](images/section.png)](../engines/prism/src/geometry/section.rs) | [![Ghost housing](images/ghost.png)](../engines/prism/src/samples/cad.rs) |
|---|---|---|
| [`coupling`](https://andrewchan2022.github.io/Athena/viewer.html#coupling) · Orbit and pick a fastener | [`section`](https://andrewchan2022.github.io/Athena/viewer.html#section) · Move the cut through a bore | [`ghost`](https://andrewchan2022.github.io/Athena/viewer.html#ghost) · Inspect inner races |
| [![Animated gears](images/gears.png)](../engines/prism/src/samples/cad.rs) | [![Scalar field](images/beam.png)](../engines/prism/src/samples/cae.rs) | [![Vector field](images/vortex.png)](../engines/prism/src/samples/cae.rs) |
| [`gears`](https://andrewchan2022.github.io/Athena/viewer.html#gears) · Scrub the motion | [`beam`](https://andrewchan2022.github.io/Athena/viewer.html#beam) · Probe the tip | [`vortex`](https://andrewchan2022.github.io/Athena/viewer.html#vortex) · Read direction in 3D |

| Try these IDs | What to change | Code to borrow |
|---|---|---|
| `bearing`, `explode` | Share a mesh, then move only the instances | [Assembly builders](../engines/prism/src/samples/cad.rs) |
| `contours`, `grid` | Compare creases, silhouette, hidden and mesh edges | [Line rendering](../engines/prism/src/gpu/lines.rs) |
| `bands`, `annulus`, `sequence` | Change scalar bands or sweep order at a fixed time | [Engineering fields](../engines/prism/src/samples/cae.rs) |
| `materials`, `matcap`, `normals`, `shadow` | Isolate shading, normals, key shadow and ambient occlusion | [Scene selection](../engines/prism/src/samples/demo.rs) |

## Copy a small program

| Goal | Starting file | First edit |
|---|---|---|
| Render a custom Rust mesh | [offscreen.rs](../engines/prism/examples/offscreen.rs) | Change the metal tint and re-render `target/flange.png` |
| Put a viewer on a web page | [starter.html](web/starter.html) | Replace the ID in `player.load` |
| Inspect NumPy pixels | [first_frame.py](../engines/prism/examples/first_frame.py) | Pass `beam` as the first argument |
| Simulate contact on CPU | [mechanism.rs](../engines/impulse/examples/mechanism.rs) | Change the mass of the hinged arm |
| Sample motion around an event | [standalone.rs](../frameworks/athena/tests/standalone.rs) | Move the split and its timeline key together |

## Prism RT

Run commands at the workspace root with a Vulkan ray-query device. These are native examples. Most commands use preview settings to make iteration cheaper. The gallery includes archived project renders, so exposure, noise and framing can differ across revisions. Increase `--spp` after fixing the camera. The positional arguments for individual examples vary.

### Still life

[![Ceramic, eggshell, wax, brass and wood](../docs/images/still-life.png)](../apps/cinema/projects/morning/materials/board.rs)

The [board builder](../apps/cinema/projects/morning/materials/board.rs) places the props. The [material library](../apps/cinema/projects/morning/materials/mod.rs) associates the surfaces with optical properties. This is the command used for the image above. For a quick check, change `1280 1280` to `320 8`. The arguments are width and samples per pixel.

~~~sh
cargo run --release --locked -p athena-cinema --features rt --bin cinema -- study materials 0 1280 1280 target/still spatial 0 7.1 auto
~~~

Open `target/still/materials-000.png`. Compare the wide ceramic highlight with the sharp metal rim.

### Material laboratory

[![Copper, colored ceramic, glass, brass and porcelain spheres](../docs/images/materials.png)](../engines/prism/src/samples/path.rs)

Find `laboratory` in the [scene library](../engines/prism/src/samples/path.rs). Change one material and keep the lights and camera fixed.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene laboratory --size 1080x540 --spp 128 --bounces 8 --capture target/laboratory.png
~~~

### Glass and caustics

| Transparent interfaces | Rough transmission | Light on a diffuse receiver |
|---|---|---|
| ![Nested glass](../docs/images/glass.png) | ![Frosted glass](../docs/images/frosted.png) | ![Sphere caustic](../docs/images/caustic.png) |

Trace the stripe through both spheres. [Material Studio](../engines/prism/examples/material_studio.rs) writes `clear.png` and `frosted.png` in one run. Its `frosted_glass` function binds a roughness texture. The [caustic scene](../engines/prism/src/samples/path.rs) isolates a bright region under glass. Compare `auto` with `off` at the same sample count and use separate filenames.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene glass --size 480x320 --spp 64 --bounces 12 --capture target/glass.png
cargo run --release --locked -p athena-prism --features rt --example material_studio -- target/optics 32
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene caustic --caustics auto --size 640x480 --spp 256 --bounces 12 --capture target/caustic.png
~~~

### Fluted vessels

[![Green and amber vessels with brushed metal lids](../docs/images/vessels.png)](../engines/prism/examples/material_finish.rs)

[Material Finish](../engines/prism/examples/material_finish.rs) renders both `plain.png` and `fluted.png`. Compare their silhouettes at grazing angles. Arguments are directory, samples and width.

~~~sh
cargo run --release --locked -p athena-prism --features rt --example material_finish -- target/vessels 32 648
~~~

### Gears and bearing

| [Polished assembly](../engines/prism/examples/rt_studio.rs) | [Product lighting](../engines/prism/src/samples/path.rs) |
|---|---|
| ![Gears](../docs/images/gears.png) | ![Bearing](../docs/images/bearing.png) |

`rt_studio` modifies the shadow assembly, renders diagnostic passes and writes `beauty.png`. For the bearing, inspect `product` and the studio lighting in `path.rs`.

~~~sh
cargo run --release --locked -p athena-prism --features rt --example rt_studio -- target/gears
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene product --size 960x640 --spp 128 --bounces 8 --capture target/bearing.png
~~~

### Flame and smoke

| Burning wick | Extinction |
|---|---|
| ![Lit pillar candle](../docs/images/flame.png) | ![Residual smoke](../docs/images/smoke.png) |

These are Cinema renders. The [filmed tea light by Giles Laurent](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) is a separate reference for the extinction study. Follow [shot evaluation](../apps/cinema/projects/morning/mod.rs) into the [volume fields](../apps/cinema/projects/morning/fields.rs). For the default study, frame 18 shows the flame and frame 51 shows the smoke.

~~~sh
cargo run --release --locked -p athena-cinema --features rt --bin cinema -- study candle 18 960 64 target/wick spatial
cargo run --release --locked -p athena-cinema --features rt --bin cinema -- study candle 51 960 64 target/wick spatial
~~~

For the full sequence workflow see [Cinema](../apps/cinema/README.md). Review [reuse terms](../LICENSE) before redistributing any example.
