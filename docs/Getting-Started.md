# Your first scene, simulation and film frame

[Home](../README.md) · [Showcase](../showcase/README.md) · [Bindings](Bindings.md) · [How it works](Rebuilding-Athena.md)

Work from the checkout root. Install stable Rust with Cargo, a native linker and platform build tools. The workspace uses Rust 2024. On Windows use the MSVC toolchain and C++ build tools. On Linux install a C toolchain, pkg-config and development libraries for your window system. The first release build compiles graphics dependencies and can take several minutes.

~~~sh
git clone https://github.com/AndrewChan2022/Athena.git
cd Athena
cargo metadata --locked --no-deps --format-version 1
~~~

You should see five workspace packages. The examples below are independent. Skip directly to the one that fits your hardware.

## 1. Watch a mechanism on the CPU

~~~sh
cargo run --release --locked -p athena-impulse --example mechanism
~~~

A hinged arm falls onto a stack. Each printed row gives the tick, two coordinates of the moving body, broad-phase candidates, contacts, impact events and sleeping count. Output is intentionally sparse. The [example](../engines/impulse/examples/mechanism.rs) runs for five simulated seconds and prints every 24 ticks or on impact.

**Try an experiment.** Save the output with `> before.csv`. Change the mass of the arm from `3.0` to `1.5` and rerun with `> after.csv`. Compare the arm position at matching ticks before and after contact. Compare ticks, since impacts can change which rows appear. Restore the value before comparing against the bundled example again.

## 2. Inspect a mesh on the GPU

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --list
cargo run --release --locked -p athena-prism --bin prism -- --scene section
cargo run --release --locked -p athena-prism --bin prism -- --scene coupling --size 800x600 --capture target/coupling.png
~~~

Close the interactive window before running the capture command in the same terminal. Open `target/coupling.png`. A headless capture still requires a graphics adapter.

![Section through a flange with an open center and bolt holes](../engines/prism/showcase/images/section.png)

In `section`, inspect the orange cut face and the central bore. In `beam`, inspect the displacement at both ends. That sample uses an analytic field. For a simulated beam see [live_fem.rs](../frameworks/athena/examples/live_fem.rs).

For your own mesh, replace the built-in scene argument with `--mesh path/to/part.msh`. The [reader](../engines/prism/src/geometry/hex.rs) accepts the supported binary Gmsh 2.2 Hex8 layout. For an in-memory mesh see [the eight-node example](Bindings.md#send-a-hex8-cell). To inspect a single frame, supply a directory to `--inspect`.

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --scene coupling --size 320x240 --inspect target/inspection
~~~

Open `target/inspection/frame.svg` for the pass graph. Compare the attachment previews with `buffers.tsv` for names and formats.

## Use Prism from Rust

Start by running [the complete offscreen program](../engines/prism/examples/offscreen.rs).

~~~sh
cargo run --release --locked -p athena-prism --example offscreen
~~~

The program prints its frame plan and writes `target/flange.png`. To turn it into a separate application, create a sibling directory with `cargo new --bin ../flange-view`. In that project's `Cargo.toml`, add the following entries under its existing `[dependencies]` header.

~~~toml
athena-prism = { path = "../Athena/engines/prism", default-features = false, features = ["native"] }
glam = "0.30"
anyhow = "1"
pollster = "0.4"
~~~

Copy [offscreen.rs](../engines/prism/examples/offscreen.rs) into the application's `src/main.rs`. Run `cargo run --release` from that project. The output path is relative to the process working directory. If you use a custom Cargo target directory, create a local `target` directory for the image first. Keep the [license notice](../LICENSE) when redistributing code.

Read the program in three pieces.

1. **Create the host.** `Headless::open` supplies a device and queue. Create a `Renderer` once. Keep it alive across frames.
2. **Build geometry.** Add the flange once with `Scene::add_mesh`. `Scene::add` gives each instance a name, mesh handle, optional parent, transform and material. To add a second flange, insert this block before the call to `Camera::fit`.

~~~rust
    let offset = DMat4::from_translation(glam::DVec3::X * 3.0);
    scene.add(
        "Second flange",
        Some(mesh),
        None,
        offset,
        Material::metal([214, 156, 76]),
    );
~~~

3. **Draw and read back.** Fit the camera after both instances exist. Reuse a `Viewport` for the same output. Read back only when you need CPU pixels. Both flanges now share a mesh and can have different materials.

To add higher-level scene tools to a sibling project, add `athena = { path = "../Athena/frameworks/athena" }`. A solver-only client can use `athena-impulse = { path = "../Athena/engines/impulse" }`. Cargo replaces hyphens with underscores in Rust import paths.

## 3. Preserve a motion event

~~~sh
cargo test --release --locked -p athena --test standalone
~~~

Open [the small client](../frameworks/athena/tests/standalone.rs). Its `MotionSource` emits a moving ball. At 0.375 seconds a second ball appears. The sampling schedule inserts that event between 0.25 and 0.5 seconds. The test checks which times were evaluated and how the clip plays back. This is the minimum example for preserving a topology change without a film project.

## 4. Render a shot

A quick [Cinema preview](../apps/cinema/README.md) uses a native GPU without hardware ray queries.

~~~sh
cargo run --release --locked -p athena-cinema --bin cinema -- impact 30 320 8 target/preview
~~~

For offline rendering, use a Vulkan adapter and driver with ray queries. Begin with a diagnostic pass. If normals look correct, trace a small frame. Increase the sample count only after the framing and materials work.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer rt --rt-pass normals --scene grid --size 384x256 --spp 4 --capture target/normals.png
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene cornell --size 384x384 --spp 32 --bounces 6 --capture target/cornell.png
~~~

Use `--capture target/cornell.exr` for a linear master. Compare a display transform of the EXR to the PNG. Raw linear values look different on a display. Continue with [glass, wax and metal](../showcase/README.md#prism-rt) or [bake and replay a hammer shot](../apps/cinema/README.md).

## When something fails

| Symptom | Check |
|---|---|
| No window on a remote host | Use `--capture` with an available adapter, or run the CPU example |
| Raster works but RT fails | Confirm `--features rt`, the Vulkan driver and ray-query support |
| Import fails | Verify mesh format, element type and connectivity. Try the one-cell Python case |
| Browser shows a poster | Check the browser's WebGPU support and serve from localhost or HTTPS |
| Film looks noisy | Fix the view and seed policy, raise samples, and inspect linear data before grading |
