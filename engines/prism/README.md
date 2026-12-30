# Prism

Prism provides a native engineering viewer, a WebGPU browser front end and an optional offline ray tracer. See [Prism architecture](../../docs/Prism-Architecture.md) for the viewport, [Prism RT architecture](../../docs/Prism-RT-Architecture.md) for light transport and [material models](docs/rt-materials.md) for optical overrides.

[Showcase](../../showcase/README.md) · [First program](../../docs/Getting-Started.md) · [Python and WebGPU tutorial](../../docs/Bindings.md)

## Native viewer

Run from the workspace root. Use `--help` to see the full command line.

~~~sh
cargo run --release --locked -p athena-prism --bin prism -- --list
cargo run --release --locked -p athena-prism --bin prism -- --scene section
cargo run --release --locked -p athena-prism --bin prism -- --scene coupling --size 640x480 --capture target/coupling.png
~~~

The [catalog](src/samples/catalog.rs) contains built-in scenes. The viewer accepts a compatible binary Gmsh mesh through `--mesh`. Use `--inspect target/inspection` to export a frame graph and attachment previews.

## Prism RT

A Vulkan ray-query adapter is required. For a diagnostic capture, use `--renderer rt` with a pass such as `normals`. Use `--renderer pathtrace` for film output. PNG stores a display image. EXR retains linear data.

~~~sh
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer rt --rt-pass normals --scene grid --size 384x256 --spp 4 --capture target/normals.png
cargo run --release --locked -p athena-prism --features rt --bin prism -- --renderer pathtrace --scene cornell --size 384x384 --spp 64 --bounces 6 --color-space acescg --capture target/cornell.exr
~~~

The [examples](examples) include sampling comparisons, optical boundaries, moving caustics and experimental reservoir reuse. Each example selects its own scene and sampling policy.

## Browser viewer

[Try the live examples](https://andrewchan2022.github.io/Athena/) or [read the gallery source](../../showcase/web).

Install the Rust `wasm32-unknown-unknown` target and `wasm-bindgen-cli` version 0.2.130. The [site builder](../../showcase/build_web.py) compiles the browser library, generates bindings and copies the public scene posters. Use a WebGPU-capable browser on localhost.

~~~sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
python showcase/build_web.py
python -m http.server 8000 --bind 127.0.0.1 --directory target/site
~~~

## Python

The optional [Python host](python/prism) uses the `python` feature and maturin. In a Python virtual environment with maturin, change to `engines/prism` and run `maturin develop --release`. The Python module is named `prism`.
