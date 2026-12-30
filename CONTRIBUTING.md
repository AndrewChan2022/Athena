# Contributing to Athena

Start from the smallest component that demonstrates the problem. Include the command, expected result and actual result in a bug report. For device issues, add the operating system, adapter, driver and graphics backend. Avoid attaching private geometry or caches.

Read the [MITNC-1.0 terms](LICENSE) before contributing or redistributing examples. Keep third-party attribution and usage terms with any contributed data.

## Development

Run from the repository root. The workspace uses Rust 2024. Use a recent stable toolchain and keep the shared lockfile in version control.

~~~sh
cargo test --release --locked -p athena-impulse
cargo test --release --locked -p athena --test standalone
cargo test --release --locked --workspace --features rt --all-targets
~~~

The desktop viewer needs a native window system. On Linux, install the development packages for the native linker and the graphics and windowing backends before building the viewer.

## Opt-in device tests

A compatible native adapter is required. Prism RT and Athena RT tests also require Vulkan ray queries. Run these suites serially on a device with enough memory for the selected scenes.

~~~sh
cargo test --release --locked -p impulse-fields -- --include-ignored --test-threads=1
cargo test --release --locked -p athena --features rt --all-targets -- --include-ignored --test-threads=1
cargo test --release --locked -p athena-prism --features rt --all-targets -- --include-ignored --test-threads=1
~~~

The [Cinema guide](apps/cinema/README.md) has separate Python and shot validation instructions. Some ignored Cinema tests are long-running measurement studies that write large outputs. Select individual studies by name.

## Changes

- Add a small reproducible test for a solver, geometry or image regression. State the quantity under test and the tolerance.
- Preserve separation between solver state, conversion and rendering. A shutter sample should not advance the solver twice.
- Keep generated frames and caches outside Git. Include provenance and licensing information for new data.
- Use four spaces for indentation and explicit multiline control flow. Keep unrelated formatting changes out of the patch.
