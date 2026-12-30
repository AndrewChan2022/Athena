# Athena showcase

[Home](../README.md) · [WebGPU setup](../docs/Bindings.md#webgpu) · [Python setup](../docs/Bindings.md#python) · [Prism RT gallery](#prism-rt)

## Explore a live scene

[Build and serve the viewer](../docs/Bindings.md#webgpu) once. Open [the local gallery](http://127.0.0.1:8000/#coupling) in a WebGPU browser. **View code** opens the smallest example for the selected scene. Copy the HTML, Python or command-line version. Each starts at the scene’s default pose. The HTML needs the generated `pkg/` folder. Without WebGPU you can still browse posters and read the code.

[![Prism WebGPU gallery showing an interactive section plane, controls and frame graph](../docs/images/webgpu.png)](../docs/Bindings.md#webgpu)

The thumbnails below open their Rust scene builders. To use any scene in the desktop viewer, replace `section` with its ID.

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --scene section
~~~

| [![Assembly](../engines/prism/showcase/images/coupling.png)](../engines/prism/src/samples/cad.rs) | [![Sectioned flange](../engines/prism/showcase/images/section.png)](../engines/prism/src/geometry/section.rs) | [![Ghost housing](../engines/prism/showcase/images/ghost.png)](../engines/prism/src/samples/cad.rs) |
|---|---|---|
| [`coupling`](http://127.0.0.1:8000/#coupling) · Orbit and pick a fastener | [`section`](http://127.0.0.1:8000/#section) · Move the cut through a bore | [`ghost`](http://127.0.0.1:8000/#ghost) · Inspect inner races |
| [![Animated gears](../engines/prism/showcase/images/gears.png)](../engines/prism/src/samples/cad.rs) | [![Scalar field](../engines/prism/showcase/images/beam.png)](../engines/prism/src/samples/cae.rs) | [![Vector field](../engines/prism/showcase/images/vortex.png)](../engines/prism/src/samples/cae.rs) |
| [`gears`](http://127.0.0.1:8000/#gears) · Scrub the motion | [`beam`](http://127.0.0.1:8000/#beam) · Probe the tip | [`vortex`](http://127.0.0.1:8000/#vortex) · Read direction in 3D |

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
| Put a viewer on a web page | [starter.html](../engines/prism/web/starter.html) | Replace the ID in `player.load` |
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
