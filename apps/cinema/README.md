# Cinema

Cinema is an example production application built on Athena, Impulse and Prism. Its two Rust executables are [Cinema](main.rs) for *An Unlikely Morning* and [Aurum](projects/aurum/main.rs) for the second scene program.

## Preview a shot

Run these commands from the workspace root. The positional preview uses the project’s [preview renderer](projects/morning/legacy/mod.rs) on a native graphics adapter. It does not require Vulkan ray queries.

~~~sh
cargo run --release --locked -p athena-cinema --bin cinema -- impact 30 320 8 target/preview
cargo run --release --locked -p athena-cinema --bin aurum -- bounce 40 320 1 target/preview
~~~

The first command writes `impact-030.png`. Morning also accepts `hammer`, `pencils`, `splash`, `bubbles`, `candle` and `dawn`. The frame argument is a zero-based index from 0 to 95 or `all`. Width must be a multiple of 16. A preview uses a different sampling path from the production still in the [workspace guide](../../README.md).

## Bake motion and trace it

With the `rt` feature, the `bake` command records hammer or pencil motion to a binary clip. The `path` command renders the clip using Prism RT on a Vulkan ray-query device.

~~~sh
cargo run --release --locked -p athena-cinema --features rt --bin cinema -- bake hammer target/hammer.bin
cargo run --release --locked -p athena-cinema --features rt --bin cinema -- path target/hammer.bin 32 320 8 target/hammer
~~~

The [motion schedule](projects/morning/motion.rs) supplies exact event times. The [Morning controller](projects/morning/mod.rs) also exposes `study` for live simulation and `develop` for applying a look to linear masters.

## Validate the production tools

Build the binaries from the workspace root. For the Python checks, use Python 3.10 or later in a virtual environment with FFmpeg and FFprobe on PATH. Use a recent FFmpeg build with `-fps_mode` support. Some integration tests exercise the native renderer.

~~~sh
cargo build --release --locked -p athena-cinema --features rt --bins
cd apps/cinema
python -m pip install -r requirements.txt
python -m unittest discover -s validation -v
~~~

The [production tools](production) work with local outputs. The [material generator](production/studio_assets.py) reproduces the supplied studio assets. Full edit and photographic comparison scripts require additional source renders or reference footage. Those inputs are not included. Some delivery presets use Windows fonts and need a local font choice on other systems.
