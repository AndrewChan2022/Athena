# Prism in Python and the browser

[First scene](Getting-Started.md) · [Showcase](../showcase/README.md) · [Architecture](Prism-Architecture.md)

Both bindings reuse Prism's Rust scene builders, camera, sampling policy and viewport. Python is a native host suitable for batch rendering and inspecting arrays. The browser host uses WebAssembly for Rust code and WebGPU for drawing. Neither binding exposes the full Athena simulation framework or the native Prism RT path tracer.

## Python

Install stable Rust and Python 3.10 or newer. Use one active environment. If a Conda environment is already active, deactivate it before activating a virtual environment for maturin. From the repository root, create a virtual environment.

~~~sh
python -m venv .venv
~~~

In PowerShell run `.\.venv\Scripts\Activate.ps1`. In bash or zsh run `source .venv/bin/activate`. Then build the native extension for that environment.

~~~sh
python -m pip install "maturin>=1.9,<2" "numpy>=1.23"
cd engines/prism
maturin develop --locked --release
cd ../..
python engines/prism/examples/first_frame.py coupling
~~~

The distribution is `athena-prism`. The import name is `prism`. [first_frame.py](../engines/prism/examples/first_frame.py) prints the pass schedule and saves `target/frame.npy`. The [wrapper](../engines/prism/python/prism/__init__.py) handles array shapes and the [PyO3 session](../engines/prism/src/python.rs) owns the device and scene. Rebuild after Rust changes.

### Capture and inspect

~~~python
import numpy as np
from prism import Renderer, scenes

assert "coupling" in scenes()
renderer = Renderer("coupling")
rgba = renderer.render((640, 400))
assert rgba.shape == (400, 640, 4)
assert rgba.dtype == np.uint8
print(renderer.adapter, rgba[200, 320])

frame = renderer.inspect((640, 400))
print(frame.graph)
print(frame.object_at(320, 200))
print(frame.resident_bytes)
~~~

- Sizes are `(width, height)`. Arrays use `[y, x]`. Pixels are read-only snapshots of CPU bytes. Call `rgba.copy()` to modify them.
- `render` returns display RGBA. `inspect` captures extra attachments and can change the graph's resource lifetimes. Use `frame.buffers` to discover which attachments exist.
- A background object ID yields `None`. MSAA object lookup uses the pixel center. With 2× supersampling in each dimension, use doubled coordinates in the object buffer.
- Reuse one renderer per worker thread. Use `renderer.load("beam")` for a new built-in scene, `renderer.load_mesh(path)` for supported binary Hex8 data, or `renderer.seek(t)` for an animated study.

### Send a Hex8 cell

Use Gmsh corner ordering with zero-based indices. This cube has one cell, so a field update contains one scalar. The bottom ring comes first, then the top ring in the same order.

~~~python
import numpy as np
from prism import Renderer

points = np.array([
    [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
], dtype=np.float64)
cells = np.arange(8, dtype=np.uint32).reshape(1, 8)
renderer = Renderer()
renderer.hex8(points, cells)
renderer.cell_values([0.2], 0.0, 1.0)
cold = renderer.render((320, 240))
renderer.cell_values([0.8], 0.0, 1.0)
hot = renderer.render((320, 240))
assert np.any(cold != hot)
~~~

The second update changes the scalar buffer while retaining the extracted boundary. Keep the range fixed across time to make colors comparable. Run `python -m unittest discover -s engines/prism/python/tests -v` to check the binding on a GPU host.

## WebGPU

[Open the live gallery](https://andrewchan2022.github.io/Athena/) or [download a prebuilt starter](https://andrewchan2022.github.io/Athena/prism.zip). Unzip the starter, run `python -m http.server 8000 --bind 127.0.0.1` in that folder and open [starter.html](http://127.0.0.1:8000/starter.html). To build the complete gallery yourself, follow the steps below.

Install stable Rust, Python 3 and a WebGPU-capable browser. The CLI version must match the [locked wasm-bindgen dependency](../engines/prism/Cargo.toml). Build and serve from the root.

~~~sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
python showcase/build_web.py
python -m http.server 8000 --bind 127.0.0.1 --directory target/site
~~~

1. Open [the starter](http://127.0.0.1:8000/starter.html). The status should read **Rendered with Prism**.
2. Open [the section study](http://127.0.0.1:8000/#section). Move the cut, then choose **View code**. Each scene has a stable hash link.
3. Choose **WebGPU · HTML** and copy the page into your own directory as `index.html`. Copy the complete `target/site/pkg/` beside it. Include `LICENSE.txt` when redistributing the package and read the [terms](../LICENSE). The JavaScript module and WASM binary must come from the same build. Serve that directory on localhost or HTTPS with the MIME type `application/wasm` for WASM files.
4. Change `player.load("section")` to `player.load("gears")`. To animate the gear study, replace the single render call inside the starter with this loop.

~~~js
const origin = performance.now();
function draw(now) {
    const time = ((now - origin) / 4000) % 1;
    player.render(canvas.width, canvas.height, time, 0, true);
    requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
~~~

The last three arguments are the timeline position, the sequence lane (0–3) and whether the view is moving. For a static scene draw only on changes. The [full host](../showcase/web/app.js) also handles resize, orbit, picking, a quality change after motion stops and a poster fallback. The [Rust player](../engines/prism/src/browser/mod.rs) validates dimensions, updates the scene and submits the frame.

Keep source edits under [web](../showcase/web). The [builder](../showcase/build_web.py) overwrites the generated site. A static preview means the WebGPU player did not start. Check the displayed error, browser support, driver and secure origin. The standalone starter requires WebGPU and has no poster fallback.
