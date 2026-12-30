# Prism architecture

[Workspace](../README.md) · [First frame](Getting-Started.md) · [Bindings](Bindings.md) · [Prism RT](Prism-RT-Architecture.md)

Prism is the engineering renderer in Athena. This document brings the original **08-rendering** design into the public workspace and describes the code as shipped. The early design emphasized small, reusable scene and frame graphs, scientific visualization, animation and direct interaction. Today the native, Python and browser hosts share that core. Film rendering has its own optional implementation.

![How simulation and scene publication reach the two Prism rendering paths](images/architecture.svg)

## 1. Boundaries

The [Rust library](../engines/prism/src/lib.rs) uses `glam` for math, `wgpu` for graphics and WGSL for shaders. An application supplies the device, queue, scene, view and output size. The core can run without a window. The default desktop feature adds an eframe host.

| Responsibility | Owner | What changes |
|---|---|---|
| Scene graph | [Scene](../engines/prism/src/scene.rs) | Meshes, nodes, hierarchy, transforms, appearance and visibility |
| Frame graph | [Graph](../engines/prism/src/graph.rs) and [schedule](../engines/prism/src/gpu/schedule.rs) | Passes, texture dependencies, outputs and storage lifetimes |
| Task or simulation schedule | Client, [Impulse](../engines/impulse/core/scheduler.rs) or [Athena](../frameworks/athena/pipeline) | Which operation runs, when to advance time and which state to publish |

A solver can advance repeatedly without drawing. Two cameras can draw the same scene using separate views and viewports. Scrubbing a recorded event does not require the renderer to execute the original engineering task.

## 2. Feature map

| Area | Implementation and example |
|---|---|
| Geometry | Procedural [solids](../engines/prism/src/geometry/solids.rs), reusable triangle meshes, [closed section caps](../engines/prism/src/geometry/section.rs) and [binary Gmsh 2.2 Hex8 import](../engines/prism/src/geometry/hex.rs) |
| Inspection | Studio, MatCap, scalar and world-normal [view modes](../engines/prism/src/view.rs), focus and camera control, object and element [picking](../engines/prism/src/interaction.rs) |
| Lighting | [GGX studio shading](../engines/prism/src/shaders/lighting.wgsl), environment reflections, a key-light shadow map and screen-space ambient occlusion |
| Engineering overlays | Mesh edges, feature lines, visible and hidden strokes, selection, weighted transparency and [ghost housings](../engines/prism/src/samples/cad.rs) |
| Scientific data | Per-vertex values, point and element labels, continuous and banded fields, [vector glyphs](../engines/prism/src/samples/cae.rs) |
| Motion | Absolute-time [transform tracks](../engines/prism/src/animation.rs), mesh deformation and patches, shared geometry and per-instance updates |
| Sampling | FXAA, supersampling, forward, deferred and selective 4× MSAA, interactive [quality presets](../engines/prism/src/quality.rs) |
| Diagnostics | Graph plans, slot lifetimes, optional GPU timestamps, [native readback](../engines/prism/src/gpu/readback.rs) and [NumPy snapshots](Bindings.md#capture-and-inspect) |
| Native offline rendering | [Ray-query passes and path tracing](Prism-RT-Architecture.md), separate lighting, optical boundaries, media and film output |

## 3. From geometry to a draw

**Mesh storage.** A `Vertex` carries position, normal, barycentric edge data, scalar value, color and source labels. A mesh owns triangle corners. Duplicating corners allows discontinuous cell colors and separate face normals. The edge payload can suppress an internal triangulation diagonal. `Mesh::deform`, `patch` and `patch_many` expose distinct update sizes.

**Scene instances.** A node has a local double-precision transform, optional mesh and parent, material and visibility. Several nodes may share a `MeshId`. A `NodeId` identifies a scene node. A source element label identifies an engineering cell. A nonzero material ID can identify a look across frames. Keep those identities separate when exporting data or implementing selection.

**Coordinate precision.** The Hex8 importer retains double precision until rebasing a part around a local origin. It groups faces by sorted corner IDs and emits the exterior of the selected cells. Keep the original winding for normals and restore the part placement with its transform. The [section algorithm](../engines/prism/src/geometry/section.rs) clips in local space and triangulates nested contours. It expects a closed manifold. The bolt holes in `section` make a useful regression case.

**GPU synchronization.** The [synchronizer](../engines/prism/src/gpu/sync.rs) maintains geometry and instance streams. Reusing a mesh lets the assembly change pose without reconstructing its triangles. A CPU mesh edit needs a corresponding revision change. GPU-resident instance producers can instead use `Renderer::render_instances` on the same device.

## 4. Frame planning and execution

Create one [Renderer](../engines/prism/src/gpu/mod.rs) for the device and keep a `Viewport` per target. A `View` stores the camera and presentation choices. A viewport holds the compiled plan and textures. The host prepares the model, submits a frame, then presents or reads the exported texture.

1. The [schedule](../engines/prism/src/gpu/schedule.rs) derives a variant from dimensions, mode, shading options, transparency, sampling and overlays.
2. Each pass declares named reads and writes. A resource has one producer or comes from an import. The compiler traces dependencies back from exports and orders the required passes. Missing producers and cycles produce errors.
3. Each output receives a first and last use. An existing texture slot can be reused only when the descriptor matches and the prior last use is **strictly earlier** than the next write. This prevents an input and output aliasing in one pass. Exports stay live beyond the final pass.
4. The GPU code binds [target textures](../engines/prism/src/gpu/targets.rs) and [pipelines](../engines/prism/src/gpu/pipelines.rs) for the plan. The native host can read back the output, while the browser presents it. Inspecting intermediate attachments can keep more textures live.

For a concrete trace, run `cargo run --release --locked -p athena-prism --example offscreen`. The flange uses the forward multisample path. Its key shadow writes `sun`. Center visibility supplies normal, flags and depth to ambient occlusion and resolve. Forward shading consumes AO and the shadow map, producing multisample color and depth. The resolve writes `output`. Change the view and compare the plan again.

## 5. Choosing a shading path

The schedule is conditional. There is no universal deferred pipeline.

| Input | Path | Reason |
|---|---|---|
| Studio at single sample | Opaque G-buffer, optional AO and key shadow, lighting, composition and finish | Share visibility and surface data between passes |
| Forward MSAA | Center metadata as needed, multisampled forward shading, resolve | Capture edge coverage with compact shading storage |
| Deferred or selective MSAA | Multisampled G-buffer with per-sample or shared lighting | Preserve discontinuities while allowing coherent samples to share work |
| Scalar mode | Field colors, flags and depth, optional IDs, overlays | Preserve the mapping between a field value and its diagnostic color |
| Native ray queries | BLAS/TLAS and dedicated ray shaders | Intersect scene geometry beyond the current screen |

In studio shading, normal, view and light directions determine the microfacet response. The [shader](../engines/prism/src/shaders/lighting.wgsl) combines GGX, a Smith visibility term and Fresnel with environment lighting. Key visibility tests a light-space depth map. Ambient occlusion estimates nearby obstruction from screen information. It cannot account for hidden surfaces outside the view.

Ghost geometry accumulates weighted color and a revealage term before composition. That approximation supports overlapping translucent engineering parts. Use the RT optical interface model for refracting glass. The [line pass](../engines/prism/src/gpu/lines.rs) distinguishes mesh and feature strokes from the legacy edge treatment.

**Interactive quality.** Under `Quality`, motion uses FXAA and settling normally selects forward 4× MSAA. A sufficiently large opaque studio model with AO and no edges can switch to selective 4×. The threshold is the greater of 200,000 triangles and one quarter of the pixel count rounded up. `Ultra` renders at twice the width and height. Scalar mode disables the general AA choice. These details live in [quality.rs](../engines/prism/src/quality.rs) and the [variant constructor](../engines/prism/src/gpu/schedule.rs).

## 6. Interaction and time

[CPU picking](../engines/prism/src/interaction.rs) constructs a camera ray, transforms it into each candidate's local space and keeps the closest eligible intersection. A hit can report the node, triangle, nearest point, edge, element, position and field value. The caller decides whether to include ghosts. A separate object-ID attachment describes the rendered opaque pixel and can be read through the Python inspector.

[Track](../engines/prism/src/animation.rs) validates finite values and strictly increasing times. Sampling brackets a time, smooths the normalized fraction with `u²(3 − 2u)`, then uses linear translation and spherical quaternion interpolation. Replaying at an earlier time evaluates the same keys. The [sample model](../engines/prism/src/samples/demo.rs) coordinates transform tracks, scalar updates and multi-lane studies.

## 7. Hosts and extension points

| Cargo feature | Entry point | Destination |
|---|---|---|
| `desktop` by default | [CLI](../engines/prism/src/main.rs) and [Studio](../engines/prism/src/studio) | Native interactive window |
| `native` | [Headless](../engines/prism/src/capture.rs) | CPU readback or files |
| `python` | [PyO3](../engines/prism/src/python.rs) | Native session and NumPy |
| `browser` on wasm32 | [Player](../engines/prism/src/browser/mod.rs) | WebGPU canvas |
| `rt` on native | [Ray tracing](../engines/prism/src/raytracing) | Vulkan ray-query diagnostics and offline film |

To add a study, build a `Model` in [CAD](../engines/prism/src/samples/cad.rs) or [CAE](../engines/prism/src/samples/cae.rs), dispatch its ID in [demo.rs](../engines/prism/src/samples/demo.rs) and register its metadata in the [catalog](../engines/prism/src/samples/catalog.rs). A browser entry also needs a [poster and catalog row](../engines/prism/showcase/images), an exercise and the correct source link. Test the model through the native viewer before exposing it to other hosts.

To add a pass, start with named inputs, output descriptors and a test of the compiled plan. Then add the pipeline, bindings and WGSL. Compare both `render` and `inspect` paths. Use [the implementation tutorial](Rebuilding-Athena.md) for small independent checks.
