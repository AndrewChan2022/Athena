# Prism RT Architecture

**Athena workspace · Implementation reference**

Prism RT is the native ray-tracing subsystem of Prism. It renders diagnostic views, progressive stills and offline film exposures from Prism scenes. Impulse advances the physical state. Cinema uses [Athena](../frameworks/athena/README.md) to turn that state into geometry, materials, lighting and camera samples. Prism estimates radiance. The film tools develop the exposures, assemble the edit and verify the delivered frames.

[Architecture](#1-system-architecture) · [Feature list](#2-feature-list) · [Frame execution](#3-frame-execution) · [Light transport](#4-light-transport) · [Materials and media](#5-materials-and-media) · [Sampling and reconstruction](#6-sampling-and-reconstruction) · [Simulation](#7-simulation-and-cinema) · [Production](#8-production-and-delivery) · [Operation](#9-operation-and-verification) · [Evidence](#10-evidence-and-limits)

[Prism source](../engines/prism/src/lib.rs) · [Athena architecture](Athena-Architecture.md) · [Impulse architecture](Impulse-Architecture.md) · [Prism guide](../engines/prism/README.md)

![A frame from the delivered film showing a wood-grained liquid crown and detached droplets on a side-lit worktop](images/production.png)

*After the drop* is a sequence from *An Unlikely Morning*. The still shows the wood-grained liquid crown from the production render.

## 1. System architecture

### Rendering targets

The project serves two workloads. Interactive CAD needs predictable response, selection, sectioning and engineering lines. Cinematic output needs converged lighting, optical materials and integration over an exposure. The two workloads share scene data and use separate rendering pipelines. There is also a native ray-query preview for checking geometry and illumination.

| Entry point | Intended use | Execution model |
|---|---|---|
| `--renderer raster` | Default CAD and CAE viewer, desktop and browser | Prism raster frame graph, viewport effects and inspection passes |
| `--renderer rt` | Headless diagnosis of a scene on a native device | Compute shader with hardware ray queries for beauty, normals, occlusion, shadows or reflection |
| `--renderer pathtrace` | Offline stills, reference images and progressive rendering | Camera paths, optional light paths, linear accumulation and optional film buffers |
| Cinema with the `rt` feature | Animated shots and film production | Evaluates scenes over time and calls the same Prism path tracer |

The offline integrator traces primary and secondary rays through scene geometry. Its depth, normal and material images guide reconstruction and inspection. It does not require a raster G-buffer, a deferred shading pass, a voxel lighting cache, baked light maps or a real-time global illumination system. The original [Cinema software tracer](../apps/cinema/projects/morning/legacy/mod.rs) remains a separate comparison path.

### Ownership and data flow

```mermaid
flowchart TD
    CAD["CAD, CAE and scene tools"] --> S["Prism Scene and View"]
    I["Impulse solver state or cached motion"] --> D["Athena scene and animation tools"]
    D --> C["Cinema shot evaluation"]
    C --> S
    C --> X["Lighting, lens, meshes and volumes"]
    S --> R["Raster frame graph"]
    R --> V["Interactive viewport"]
    S --> A["Object geometry and instances"]
    X --> A
    A --> Q["BLAS and TLAS"]
    Q --> P["RT diagnostic passes"]
    Q --> T["PathTracer"]
    X --> T
    T --> F["Linear accumulation and optional Film"]
    F --> D["Reconstruction and EXR output"]
    D --> E["Exposure pairing, grade and encode"]
    E --> M["Verified chapters and movie"]
```

| Responsibility | Implementation | Boundary |
|---|---|---|
| Scene, object identity, hierarchy, transforms and camera | [scene.rs](../engines/prism/src/scene.rs), [view.rs](../engines/prism/src/view.rs) | Scene authors own object identity. Renderers consume evaluated draws. |
| Device acquisition and backend selection | [capture.rs](../engines/prism/src/capture.rs), [main.rs](../engines/prism/src/main.rs) | The caller explicitly requests native RT. Unsupported requests return an error. |
| Geometry cache and preview | [raytracing](../engines/prism/src/raytracing/mod.rs), [acceleration.rs](../engines/prism/src/raytracing/acceleration.rs) | Both ray paths use the same acceleration code. Each renderer owns its cache. |
| Transport, optical overrides and exposure | [path](../engines/prism/src/raytracing/path/mod.rs), [integrator.wgsl](../engines/prism/src/raytracing/path/integrator.wgsl) | The renderer consumes scene snapshots and knows nothing about the shot timeline. |
| Simulation | [Impulse](../engines/impulse/lib.rs), [GPU fields](../engines/impulse/compute/gpu/src) | Solvers own physical time, particles, constraints and conserved quantities. |
| Scene preparation | [Athena](../frameworks/athena/lib.rs), [resident adapters](../frameworks/athena/rendering/rt/mod.rs) | Athena samples motion and converts simulation buffers into Prism resources. |
| Shot evaluation | [Cinema offline](../apps/cinema/projects/morning/mod.rs), [bridge.rs](../apps/cinema/projects/morning/bridge.rs) | Cinema maps solver units and time to visible geometry, optical properties and lighting. |
| Masters, editing and verification | [masters.py](../apps/cinema/production/masters.py), [final_cut.py](../apps/cinema/production/final_cut.py) | Python schedules jobs and checks artifacts. Rust and WGSL perform transport. |

### Runtime requirements

The native `rt` feature uses wgpu 24 on Vulkan. [`Headless::open_rt`](../engines/prism/src/capture.rs) requires both `EXPERIMENTAL_RAY_QUERY` and `EXPERIMENTAL_RAY_TRACING_ACCELERATION_STRUCTURE`. WGSL compute kernels issue ray queries against hardware acceleration structures. The ordinary raster device does not request those features. The offline path has no browser backend.

For resident simulation, the producer and tracer use the same device. Wavefront scheduling and light-side transport each require at least nine storage-buffer bindings per shader stage. Device storage binding limits constrain the resolution, film guides, history banks, materials, geometry and volume buffers. Reducing image resolution helps with pixel buffers. It does not reduce the memory occupied by a simulation grid.

## 2. Feature list

**Default** denotes base `PathTracer` behavior. **Available** denotes an implemented capability selected by a caller. **Research** denotes an opt-in estimator or execution path with narrower operating conditions. **Shot** denotes a Cinema or Impulse implementation with scene-specific assumptions.

| Area | Implemented features | Use |
|---|---|---|
| Ray queries | Object-space triangle acceleration, transformed instances, streamed geometry, particle prototypes, geometry statistics | Default geometry path |
| Surface transport | Multibounce RGB paths, next-event estimation, multiple importance sampling (MIS), Russian roulette | Default |
| Lighting | Rectangular lights, HDR environments, portals, textured mesh emitters, emitter hierarchy, luminous volumes | Available |
| Camera | Perspective and orthographic scene views, physical thin lens, aperture sampling, bokeh, focus distance and shutter integration | Available |
| Surface materials | Lambert, principled, anisotropic GGX, clearcoat, emission, wood, rough and smooth dielectrics, subsurface scattering | Available |
| Optical effects | Refraction, absorption, priority-based overlapping media, thin-film interference, scattering and emitting grids | Available |
| Texture sampling | Corner UVs, normal and height maps, mipmaps, anisotropic footprints, dynamic texture updates | Available |
| Sampling | Independent paths, filtered camera samples, randomized Halton, fixed and adaptive budgets | Independent by default |
| Reconstruction | Spatial wavelets, robust and coverage-aware filters, patch filtering, temporal reprojection, external OIDN | Available |
| Light reuse | ReSTIR direct lighting, indirect and path replay, spatial reconnection and hybrid shifts | Research |
| Caustics | Camera-side guiding, photon mapping, focused launches, stochastic progressive photon mapping and bidirectional connections | Available on selected workloads |
| Scheduling | Megakernel, general wavefront and specialized queues | Megakernel by default |
| Simulation effects | Fracture, elastic rods, liquid sheets and spray, foam and rupture, wax, flame, smoke | Shot |
| Output | Linear RGB, diagnostic layers, OpenEXR, PNG, per-frame telemetry, resumable rendering and chaptered AVC | Available |

A feature being implemented does not imply that every film chapter enabled it. In particular, **MIS is on by default, ReSTIR is off by default**, and the final splash uses camera paths with a filtered camera and spatial reconstruction.

## 3. Frame execution

### Scene and resource contracts

| Input | Required interpretation |
|---|---|
| `Scene`, `View` | A scene revision, visible mesh draws, object transforms and camera. Use stable `NodeId` values for persistent objects. |
| `Lighting` | An environment, rectangular lights and a `NodeId → Bsdf` override map. Scene properties supply base color, metallic fraction and roughness. |
| [`SceneSample`](../engines/prism/src/raytracing/path/camera.rs) | The scene, view, lighting, optional lens and optional CPU volume for one instant. |
| [`ResidentSample`](../engines/prism/src/raytracing/path/resident.rs) | A scene sample plus same-device mesh snapshots and an optional resident volume. Use a single volume source for a sample. |
| `ResidentMesh` | Node, epoch, GPU buffer and instance flag. Keep triangle ordering stable inside a correspondence epoch. Change the epoch when the old mapping ceases to be valid. |
| `Film` | Optional scene-linear estimates and geometric guides. Motion correspondence and radiometric history acceptance are separate outputs. |

A resident triangle corner occupies 32 bytes. It carries position, a packed color or material coordinate, normal and a final metadata word. Ordinary triangles require consistent object IDs across their corners. A UV stream packs two half-floats into the color word. Transported oak instead packs material coordinates and uses the last word for substrate coverage. These encodings are mutually exclusive. An instanced stream uses 32-byte rows containing a prototype position, radius, reserved fields and an object ID.

### Geometry and acceleration

1. Traverse the visible scene in draw order. Reuse object-space geometry by mesh revision. A bottom-level acceleration structure (BLAS) represents a mesh, and a top-level acceleration structure (TLAS) references transformed instances.
2. Upload changed shading attributes and build the required geometry. [Instance packing](../engines/prism/src/raytracing/instances.rs) handles repeated prototypes without expanding every copy into a separate CPU mesh.
3. Reuse unchanged geometry and instance state. A paint edit can leave both structures intact. A transform edit can preserve the BLAS and require a TLAS build. A changed mesh can require both.
4. Inspect `Stats` for triangle and instance counts, BLAS and TLAS builds and uploaded static shading vertices. A zero upload count alone says nothing about acceleration builds or solver work.

The cache measurements distinguish skipped builds and reused allocations from hardware refitting. The tested wgpu-core 24.0.5 update path still rebuilt changed acceleration structures.

### Still and animated rendering

For a still, construct `PathTracer` with a device, queue and lighting. Set textures, lens, sampling and any optional estimators before rendering. `render` starts a new accumulation. `accumulate` extends it by 1–16 samples per batch with compatible inputs. Reservoir and light-path experiments restrict the batch to one sample. Use `samples()` to track progress and `read_linear()` for averaged RGB. To retrieve guides, call `set_sampling(Some(Sampling::Fixed))` before rendering and `read_film()` afterward. The still key includes scene revision, camera, size and transport settings. Reset the accumulation when changing untracked inputs.

For animation, `render_exposure` and `render_resident_exposure` evaluate the scene at shutter times supplied to the callback. Each instant gets a consistent scene for primary, shadow, reflection and refraction rays. A stateful producer must support the callback order and avoid advancing twice for a repeated instant. Cinema caches a prepared first sample when it needs that sample to establish material bindings.

The [camera implementation](../engines/prism/src/raytracing/path/camera.rs) divides a uniform exposure into equal intervals. With frame rate `f`, shutter angle `θ`, open time `t₀` and `K` intervals,

```text
duration = θ / (360 f)
time(j)  = t₀ + (j + 0.5) duration / K       for 0 ≤ j < K
samples per interval = samples per exposure / K
```

The sample count must be positive and divisible by `K`. Exposure stays fixed through the shutter. Film guides describe the exact midpoint. With an even number of intervals the renderer can refresh midpoint geometry without adding radiance. This distinction matters at a moving silhouette, where color integrates several surfaces but the midpoint identifies only one.

## 4. Light transport

### Reference estimator

The [transport step](../engines/prism/src/raytracing/path/integrator.wgsl) carries accumulated radiance, RGB throughput, previous sampling density, ray state and medium membership. The default `path::Settings` selects six scattering events, seed 17 and MIS. The supported bounce limit is 1–32. Cinema selects a budget for the shot.

1. Generate a camera ray through a subpixel sample and, when enabled, a lens sample. Find the next visible optical boundary or light. Process the medium along the segment before shading its endpoint.
2. Accumulate visible emission. When an earlier continuation could also have sampled that light explicitly, evaluate the competing light density for the actual hit.
3. At eligible surface or volume events, propose a light direction, trace visibility and accumulate a direct-light estimate. Evaluate reflectance or the scattering phase function in the same measure as the proposal.
4. Sample a continuation direction. For a continuous surface lobe, multiply throughput by `f × |n·ω| / p`, where `f` is the bidirectional scattering distribution function (BSDF) and `p` is the sampled direction density. Perfect reflection and refraction use discrete branch probabilities.
5. Terminate on escape, absorption or the event limit. For eligible paths from depth three onward, Russian roulette clamps the survival probability to 0.05–0.95 and divides surviving throughput by that probability. The layered film branch can defer roulette to retain dim reflected paths.

**MIS.** The [power heuristic](../engines/prism/src/raytracing/path/lights.wgsl) combines light sampling and scattering-based continuation. For one sample of each strategy with solid-angle densities `pₐ` and `pᵦ`, the first strategy gets weight `pₐ² / (pₐ² + pᵦ²)`. The hit path evaluates the reciprocal case. A smooth delta event has no competing continuous direction sample. Disabling `mis` provides a BSDF-only reference for applicable surface tests.

### Light selection

| Source | Sampling algorithm | Important implementation detail |
|---|---|---|
| Rectangle | Sample the panel and convert its area density to solid angle. Optional selection mixes 90% emitted power with 10% uniform probability. | Use the same selection mass when a continuation hits the panel. [Panel distribution](../engines/prism/src/raytracing/path/lights.rs) |
| HDR environment | Build a cumulative distribution proportional to luminance times exact texel solid angle. Invert it to select a region on the sphere. | Account for latitude. A window portal guides directions without adding radiance. [Environment sampling](../engines/prism/src/raytracing/path/lights.wgsl) |
| Emissive meshes | Build a spatial median tree over emitter bounds and flux. Traverse with receiver-dependent probabilities and propose a direction toward a leaf. | A cone sample still needs visibility. The reverse traversal recovers the competing density. [Tree](../engines/prism/src/raytracing/path/hierarchy.rs) · [Shader](../engines/prism/src/raytracing/path/emission.wgsl) |
| Luminous gas | Use an emission bound to propose directions and integrate emission along the sampled segment. | Account for attenuation and competition with ordinary continuation. [Volume transport](../engines/prism/src/raytracing/path/volume.wgsl) |

### Caustics and bidirectional transport

Start with camera MIS. For small, bright patterns formed by glass, compare the following [light transport options](../engines/prism/src/raytracing/path/light_paths.rs) at equal GPU time. Keep exposure, reference image and crop fixed.

| Mode | Algorithm | Limitation |
|---|---|---|
| `auto` or manual guide | Direct a fraction of camera continuations toward refractive bounds. Automatic selection finds up to eight targets. | Automatic bounds use CPU-backed geometry. A resident surface can use an explicit bound. |
| `photon` | Trace light paths through smooth optical events and gather flux from a GPU spatial grid with a weighted disk. | Fixed radius smooths fine detail and introduces density-estimation bias. |
| `focused` | Aim most panel launches into cones and sky launches onto projected disks. Retain broad proposals and evaluate the full mixture density. | Rebuild proposals and the photon grid at each time. Reusing sample coordinates across frames does not reuse illumination. |
| `sppm` | Stochastic progressive photon mapping updates each pixel's effective count and gather radius. | Restart the radius and count for each shutter interval. |
| `bdpt` | Connect eligible camera vertices to sampled panel-light subpaths, evaluating both BSDFs, geometry and visibility. | Restricted bidirectional estimator. It omits camera splats and full all-strategy weighting. |
| `combined` | Use progressive merging and eligible bidirectional connections in the same iteration. | More work per iteration. Compare noise at equal time. |

For `M` accepted photons and previous effective count `N`, the progressive update uses `N′ = N + ⅔ M` and `R′² = R² N′ / (N + M)`. An empty neighborhood keeps its radius. The static study and moving-lens study measure different objectives. Focused photons reduced floor and temporal error in the moving test. Power-weighted camera MIS produced the lowest whole-frame error there.

### Reservoir reuse and scheduling

**Reservoir-based spatiotemporal importance resampling (ReSTIR)** uses weighted reservoir selection to retain one candidate and its normalization from a stream of proposals. The receiving pixel re-evaluates the selected sample under its own geometry and lighting. The renderer stores fresh proposals in alternating history banks to limit recursive reuse. These histories are distinct from the denoiser's image history.

- **`Direct`** evaluates four fresh proposals, same-pixel history and up to four compatible neighbors. It tests the selected direction for visibility. With motion, it can reproject the last sampled geometry of one exposure into the first sample of the next. [Direct reuse](../engines/prism/src/raytracing/path/direct_reuse.wgsl)
- **`Indirect` and `Path`** store seeds and replay paths at the receiver. Scoring uses indirect or full path contributions. [Replay](../engines/prism/src/raytracing/path/replay.wgsl)
- **`Reconnect` and `Hybrid`** shift eligible paths to a neighboring receiver. Reconnection uses the secondary vertex. Hybrid can replay a short specular prefix and rotate a glossy half-vector. Unsupported cases revert to replay. [Shift algorithms](../engines/prism/src/raytracing/path/shift.wgsl) · Measurements

The megakernel follows an entire path in one invocation. The [general wavefront scheduler](../engines/prism/src/raytracing/path/wavefront.rs) generates a tile, advances one event per dispatch, compacts survivors into a second queue and issues GPU-sized indirect dispatches. The [specialized scheduler](../engines/prism/src/raytracing/path/specialized.rs) routes compact slot indices to material and shadow work lists. Optical paths can finish in the shared integrator to keep medium state local. Mesh emitters or spectral panel visibility select the general wavefront implementation. Inspect `active_backend()` after submission.

| Requested combination | Enforced constraints |
|---|---|
| Adaptive sampling | Film guides, one shutter interval and the megakernel. Light paths and reservoir reuse must be disabled. |
| Reservoir reuse | Megakernel, MIS, one iteration per submission. Disable Halton, light paths and power-weighted panel selection. Only `Direct` supports motion or a fixed-sample film. |
| Light-side transport | Megakernel, fixed sampling, MIS, one camera iteration per batch. Disable resampling and caustic clipping. Requires a panel or environment and surface transport. Panel subpath connections need a panel. |
| Wavefront or specialized | Fixed-sample beauty only. Disable film guides, reservoir reuse and light-side transport. Cinema requires raw delivery. |

The Phase 34 benchmark found specialized queues faster than the general wavefront scheduler on the tested RTX 5060 Ti. The megakernel finished first in all four measured scenes. It remains the production default.

## 5. Materials and media

### Shading and textures

Optical overrides live in [`Bsdf`](../engines/prism/src/raytracing/path/mod.rs). Each uses the scene's surface data where applicable. The [material guide](../engines/prism/docs/rt-materials.md) gives binding examples and parameter ranges.

| Material family | Implementation |
|---|---|
| `Lambert`, `Principled` | Diffuse reflection, metallic and dielectric response, GGX visible-normal sampling, Fresnel and Smith masking. [BSDF](../engines/prism/src/raytracing/path/bsdf.wgsl) |
| `Layered` | Signed anisotropy aligned with the UV tangent, frame rotation and a dielectric clearcoat with index of refraction 1.5. [Layers](../engines/prism/src/raytracing/path/layers.wgsl) |
| `Glass`, `Medium`, `RoughGlass`, `Boundary` | Smooth or microfacet reflection and transmission, total internal reflection, absorption and optional priority. Rough interfaces share a GGX density between direct and continuation sampling. [Interfaces](../engines/prism/src/raytracing/path/interface.wgsl) |
| `Subsurface`, `Diffusion` | The first samples exponential free flights and isotropic scattering inside a closed solid. The second estimates thickness-dependent transmission for selected direct sources. |
| `ThinFilm`, `SpectralFilm` | Two-sided sheet interference. The spectral model reads a simulated thickness field in nanometres. |
| `Wood`, `FiguredWood`, `Oak` | Object-space rings, irregular fibres or transported material coordinates. The transported variant lets grain move with a deforming sheet. |
| `Emitter` | Two-sided scene-linear radiance with optional textured modulation. |

[TextureSet](../engines/prism/src/raytracing/path/texture.rs) shares image mip chains across nodes. Decode pigment from sRGB and keep data maps and HDR radiance linear. Static UVs follow triangle-corner order. Tangent-space normals use +Y. The [texture shader](../engines/prism/src/raytracing/path/texture.wgsl) filters in linear light with up to eight taps along the major footprint axis and approximates secondary footprints with ray cones. A same-size texture update invalidates accumulation. Rebuild the binding snapshot for a new layout.

### Optical interfaces and volumes

For a homogeneous absorbing segment of length `d`, Beer–Lambert attenuation is `T = exp(−σₐ d)` per color channel. Scattering survival is sampled separately. Use reciprocal scene units for coefficients. The renderer assumes that camera and light rays start in air.

The [medium stack](../engines/prism/src/raytracing/path/media.wgsl) tracks up to 32 overlapping closed volumes. Highest priority wins, with the most recently entered volume winning a tie. A buried crossing updates membership without consuming a scattering event. Reflection preserves the incident medium. Transmission crosses into the newly active medium. Give each solid its own node, consistent outward winding and unit opacity. For a liquid-filled glass, overlap the liquid slightly with the glass wall and give the wall higher priority. Avoid coincident faces. Boundary tests

The [thin-film shader](../engines/prism/src/raytracing/path/film.wgsl) integrates unpolarized Airy reflectance against D65 and the CIE 1931 observer at 81 wavelengths from 380 to 780 nm. Thickness variation can attenuate high interference harmonics over a footprint. The result returns to RGB for the remaining path. This spectral calculation is confined to the interface.

A [volume](../engines/prism/src/raytracing/path/volume.rs) represents one axis-aligned, cell-centered grid in world space. X varies fastest. RGB stores emission per unit length and the fourth component stores extinction. The extended resident format carries scattering and anisotropy. Sparse 8³ brick bounds enable empty-space skipping. Each bound must cover the interpolation footprint, including its halo. An underestimated bound can remove energy or miss smoke.

The [volume shader](../engines/prism/src/raytracing/path/volume.wgsl) supports exponential tracking, ratio-tracked visibility and anisotropic phase sampling. For resolved smoke, trilinear extinction along a ray is cubic within an interpolation cell. Two-point Gaussian quadrature integrates that segment's optical depth. The solver can invert accumulated depth for a collision. The homogeneous priority stack and the heterogeneous grid are separate mechanisms.

## 6. Sampling and reconstruction

### Camera and convergence

The [thin lens](../engines/prism/src/raytracing/path/camera.rs) takes focal length and vertical sensor size in millimetres, focus distance in metres and a positive f-number. Aperture radius in metres is `0.0005 × focal_mm / f_number`. Rays sampled on the aperture converge on the focal plane. Defocused highlights and bokeh therefore participate in visibility and shading. Removing the lens restores the scene camera.

| Sequence | Behavior |
|---|---|
| `Independent` | Pseudorandom path samples with a box pixel footprint. |
| `Filtered` | A shifted four-dimensional additive sequence drives the lens and an overlapping tent footprint on the image plane. [Camera sampling](../engines/prism/src/raytracing/path/camera_samples.wgsl) |
| `Halton` | Per-dimension prime bases with digit permutations and per-pixel shifts. Sample keys contain pixel, ordinal and path depth so queue compaction preserves sampling identity. [Sequence](../engines/prism/src/raytracing/path/sequence.wgsl) |

Fixed sampling gives every shutter interval its assigned budget. Adaptive sampling checks whether luminance standard error falls to or below `absolute + relative × mean_luminance` at eight-sample boundaries. The configured minimum must be a positive multiple of eight. Independent samples use the running second central moment. Adaptive Halton interleaves eight independent randomizations and requires at least 32 samples. At balanced checkpoints, the variance of the mean is the sum of squared deviations of the eight replicate means divided by 56. Convergence tests

### Film, motion and denoising

[`Film::pixels`](../engines/prism/src/raytracing/path/capture.rs) exposes beauty, lighting components, albedo, normal, depth, roughness, object and material identity, sample counts, estimated variance, streamed coverage and motion diagnostics. The following equations describe **two alternative decompositions** of raw beauty. Adding both sets together would double-count light.

```text
beauty = emission + volume + direct  + indirect
beauty = emission + volume + diffuse + specular + transmission
```

1. [Motion](../engines/prism/src/raytracing/path/motion.rs) maps a current point to the preceding frame using camera and object state or compatible stream data. The vector is **previous pixel minus current pixel**. In a full EXR, `Motion.Valid` distinguishes a stationary hit from a missing match. `History` records actual reuse. A valid correspondence does not guarantee that old lighting is reusable.
2. [Spatial reconstruction](../engines/prism/src/raytracing/path/denoise.rs) applies variance-guided à-trous filtering with a B-spline kernel. Surface guides constrain cross-edge mixing. Coverage-aware and robust alternatives address shutter boundaries and bright outliers.
3. [Patch reconstruction](../engines/prism/src/raytracing/path/denoise/patch.rs) uses noise-corrected neighborhood differences. The [temporal patch filter](../engines/prism/src/raytracing/path/denoise/temporal_patch.rs) and SVGF-style temporal moments reject inconsistent history. Reset at cuts and lighting discontinuities. Inspect `motion_valid` separately from `accepted`.
4. [Open Image Denoise](../engines/prism/src/raytracing/path/oidn.rs) is an optional external filter using linear PFM exchange. The renderer can also return unfiltered radiance for comparisons.

[OpenEXR export](../engines/prism/src/raytracing/path/export.rs) supports linear sRGB and ACEScg. `Beauty` writes half-float RGB, `Composite` adds lighting and geometric passes, and `Full` retains the complete diagnostic set. A display PNG includes a view transform. Use the linear output for exposure pairing, quantitative radiance comparisons and subsequent grading.

## 7. Simulation and Cinema

Cinema separates simulation time from exposure time. Cached shots can replay stored poses. A live solver advances to the required physical state, then the reconstruction code evaluates the geometry visible at the requested shutter time. This keeps the physical timestep independent of frame rate and allows several rays to share a geometry evaluation.

### Rigid, deformable and fractured geometry

[Athena motion caches](../frameworks/athena/cache/mod.rs) and the [scene bridge](../apps/cinema/projects/morning/bridge.rs) convert sampled primitives and poses to reusable Prism meshes. A rigid instance can change its transform while retaining mesh identity. The [strand sweep](../frameworks/athena/geometry/procedural/strand.rs) converts a deforming centerline into a shaded tube for the pencil shot.

The [fracture solver](../engines/impulse/fracture/voronoi.rs) clips a solid against a common three-dimensional Voronoi diagram. Adjacent fragments share cut triangles with opposite winding. Integration over oriented tetrahedra gives fragment properties. Cinema assigns exterior and newly exposed interior finishes separately. The fracture study describes the hammer and shell geometry. Some trajectories and event timing are authored for the shot.

### Wooden liquid and spray

The [final splash](../apps/cinema/projects/morning/still_life.rs) uses the calibrated FLIP preset. The same scene supports affine particle-in-cell (APIC) transfers for comparison. The following sequence identifies where each part of the result originates.

| Stage | Algorithm and invariant |
|---|---|
| Initial state | [Liquid setup](../apps/cinema/projects/morning/liquid.rs) seeds 768,000 equal-volume markers in the bottom 15 layers of an 80 × 80 × 60 staggered grid. Cell width is 0.028 model units. Physical ticks run at 600 Hz with smaller steps under the Courant limit. Shot time slows the rise and accelerates the return. |
| Impact and rebound | A pressure-coupled moving sphere exchanges impulse with the liquid. A reduced cavity model estimates closure and jet launch. [Crest calibration](../apps/cinema/projects/morning/closure.rs) redistributes fast surface flow through tilt and shear. Projection and body recoil enforce the modeled entry momentum and energy budgets. |
| Particle and grid update | [Transfer](../engines/impulse/compute/gpu/src/grid/transfer.wgsl) maps markers to grid velocities. FLIP blends the change in grid velocity with a direct velocity sample, using 0.94 for the FLIP fraction. APIC carries an affine velocity field per marker. The [pressure solve](../engines/impulse/compute/gpu/src/grid/pressure.rs) uses multigrid-preconditioned conjugate gradients. |
| Thin features | The shot requests three levels of [local sheet refinement](../engines/impulse/compute/gpu/src/grid/refine.wgsl), retaining the coarse pressure solve and matching flux at coarse interfaces. [Ligament dynamics](../engines/impulse/compute/gpu/src/grid/ligament.wgsl) use the wavelength factor `2kr√(1 − (kr)²)` in the unstable range, with wavenumber `k` and radius `r`. Local thinning takes over below half the original radius. |
| Spray exchange | [Spray logic](../apps/cinema/projects/morning/spray.rs) reserves bulk markers for detached parcels. Mergers preserve ownership. Reentry returns their material to the bulk. The ledger checks `withdrawn = returned + airborne` throughout the solve. |
| Surface recovery | The [reconstruction shader](../frameworks/athena/geometry/reconstruction/reconstruct.wgsl) fits a local plane only where compatible material samples support two tangent directions. It preserves the advected coordinates. A later neck pass can still cut a ligament. Recovered thickness changes visible volume without creating liquid markers. |
| Motion and grain | [Topology tracking](../frameworks/athena/geometry/topology/topology.wgsl) identifies a surface vertex by birth sample and cell, then matches displaced candidates. A [time sweep](../frameworks/athena/animation/sweep.rs) uses bounded cubics and a common tetrahedral subdivision. The shader reads transported oak coordinates instead of anchoring grain to the world. |

The final shot uses a camera-side guide near initial contact, a caustic contribution limit of 3, a common seed across frames, ten allowed scattering events, filtered camera samples and spatial filtering. The limit trades some bright-path energy for fewer outliers. The film uses no photon pass or reservoir history for this shot. The solver ledger and matched image measurements answer different questions. Conserved marker ownership does not establish a photographic match.

### Soap films, contacts and foam

The [soap adapter](../apps/cinema/projects/morning/soap.rs) supplies film thickness, shape and contact state to Prism. The model evolves drainage and surfactant transport. It can initiate rupture from thinning, retract a rim, shed liquid, exchange gas across separators and merge bubbles. Contact pressure bends the shared patch. Post-merger oscillations damp toward a relaxed shape.

The [ligament solver](../engines/impulse/particles/film_ligament.rs) resolves individual emitted parcels on local free-surface grids. Connected components separate during recoil and become droplets. The [surface adapter](../apps/cinema/projects/morning/soap_surface.rs) samples compressed fields for wide shots. This is a reduced wet-foam model with bounded contacts and a separator failure threshold. The breakup and coalescence study documents its limits.

The modeled [kitchen](../apps/cinema/projects/morning/kitchen) gives reflections a spatially consistent environment. Film thickness, interface filtering, geometry and the playback correction affect different sources of shimmer. The delivered *Breath* chapter uses the foam network. Other rupture and isolated ligament studies are separate demonstrations.

### Candle, flame and smoke

The coupled [burner](../apps/cinema/projects/morning/burner.rs) exchanges heat and fuel between [gas](../engines/impulse/gas/combustion.wgsl) and [wax and wick](../engines/impulse/gas/wax.wgsl). Heat melts wax, liquid feeds the wick, vapor feeds reaction, and gas transfers heat back to the solid. The model includes runoff, droplets, wick erosion and surface recession. A prescribed wind pulse drives extinction.

The high-resolution configuration advances a dense 128³ gas grid at 192 Hz. The [conversion pass](../frameworks/athena/rendering/rt/convert.wgsl) derives optical coefficients and emission from the field. The renderer can skip empty bricks even though the solver advances a dense grid. The thermal balance, gas resolution and smoke playback reports isolate simulation, rendering and quantization effects.

## 8. Production and delivery

### Final edit

The original *An Unlikely Morning* edit ran for 28 seconds at 24 fps. The following sequence illustrates the project’s use of the renderer. The public source package includes the scene builders and example stills. The original shot caches and encoded films are separate production artifacts.

| Time | Frames | Chapter | Origin of delivered frames |
|---|---|---|---|
| 00:00 | 0–95 | Suspended | Phase 38D impact, 384 samples per pixel |
| 00:04 | 96–191 | Unbroken | Phase 38D hammer fracture, 384 samples per pixel |
| 00:08 | 192–287 | Soft lead | Phase 38D flexible pencils, 384 samples per pixel |
| 00:12 | 288–383 | After the drop | Final Phase 32B calibrated splash, 348 samples per source exposure |
| 00:16 | 384–479 | Breath | Phase 36M foam with Phase 38E reflection correction |
| 00:20 | 480–575 | Last light | Phase 37D candle with Phase 38E smoke correction |
| 00:24 | 576–671 | Dawn | Phase 38D fractured shell, 768 samples per pixel |

The 38D render established the four new studio chapters. 38E revised foam and smoke. The final edit replaces only the splash in 38E. This provenance explains why one global preset cannot reproduce all seven chapters.

### From a render job to a verified film

1. **Identify the job.** [Master configuration](../apps/cinema/production/masters.py) records the renderer digest, image settings, solver, lens, environment and applicable asset hashes. A configuration digest selects a master directory. An exclusive lock protects updates.
2. **Render and checkpoint.** [Production](../apps/cinema/production/jobs.py) validates headers, dimensions, exposure and telemetry, then records file sizes and hashes. A resumed job checks its existing frames and renders missing or invalid ranges. A different binary or configuration creates a different job.
3. **Develop in linear light.** The splash produces 192 ungraded linear-sRGB EXRs at 48 fps, with f/6.3, a 270° shutter and 29 shutter times. Each time receives 12 paths per pixel. [Development](../apps/cinema/projects/morning/develop.rs) combines adjacent exposures before the neutral display grade. The result is 96 output frames, each integrating 696 paths per pixel across the two source exposures.
4. **Encode the chapter.** The [encoder](../apps/cinema/production/cinematic.py) uses full-range BT.709, 8-bit 4:2:0 H.264 at 24 fps. Chapter boundaries are keyframes. The edit preserves the original fades.
5. **Assemble and seal.** [Chapter assembly](../apps/cinema/validation/playback_review.py) verifies the old chapter frames, substitutes the new clip, stream-copies the remaining chapters and checks the expected order. [Verification](../apps/cinema/validation/verification.py) separates writing a new manifest from read-only verification. The [final-cut validator](../apps/cinema/production/final_cut.py) rejects changed retained frames, missing or repeated splash frames, wrong presets and mismatched chapter exports.
6. **Audit playback.** [Delivery analysis](../apps/cinema/production/splash_delivery.py) reproduces the developed frames, compares individual exposures with the study and measures decoded paired frames. It checks quiet regions on all 95 adjacent transitions in the splash. It does not classify motion along thin highlights as static noise.

Keep the movie manifest, decoded checksums, standalone splash and the 38E control with their verification records. Regrading and re-running the photographic audit additionally require the original linear frames, matching executable and study inputs.

## 9. Operation and verification

### Render a diagnostic pass and a still

From [`engines/prism`](../engines/prism), build with the native RT feature. The first command checks the ray-query path and surface orientation. The second exercises the path integrator, film, spatial filter and EXR writer.

```powershell
cargo run --release --locked --features rt --bin prism -- --renderer rt --rt-pass normals --scene grid --size 384x256 --spp 4 --capture target/rt-normals.png
if ($LASTEXITCODE) {
    throw "Preview failed"
}
cargo run --release --locked --features rt --bin prism -- --renderer pathtrace --scene cornell --size 384x384 --spp 64 --bounces 6 --denoise spatial --color-space acescg --capture target/cornell-rt.exr
```

The [renderer README](../engines/prism/README.md) covers physical camera controls, HDR environments, caustics, adaptation and output formats. The [optical boundary example](../engines/prism/examples/optical_boundaries.rs), [ReSTIR direct-light example](../engines/prism/examples/restir_di.rs) and [moving caustics benchmark](../engines/prism/examples/moving_caustics.rs) exercise specialized paths.

### Render a Cinema preview

From the repository root, run a compact preview on a native graphics adapter. The [Cinema guide](../apps/cinema/README.md) describes which rendering path this selects.

~~~sh
cargo run --locked --release -p athena-cinema --bin cinema -- impact 30 320 8 target/preview
~~~

### Diagnose a discrepancy

| Symptom | First check | Discriminating test |
|---|---|---|
| Missing or inverted surfaces | Draw visibility, winding, normals and current mesh revision | Capture the normals pass, then inspect triangle and instance counts. |
| Accumulation restarts or stale lighting | Still key, changed bindings, topology epoch and temporal history | Hold the camera and scene constant, inspect `samples()` and reset history at a cut. |
| Unexpectedly dark glass | Overlap priority, face separation, absorption units and bounce limit | Compare a single closed shell with the nested boundary test. |
| Speckled caustics | Sampling variance versus filter error | Compare raw linear crops at matched seeds, then compare energy and error at equal GPU time. |
| Shimmer or ghosting | Correspondence, streamed coverage, exposure pairing and output quantization | Compare raw exposure, filtered output, paired frame and decoded chapter at the same event. Inspect motion validity and history acceptance separately. |
| Film differs after assembly | Source edition, chapter range, timestamps and color range | Compare decoded hashes against the sealed chapter and control before re-rendering. Never regenerate expected hashes during verification. |

When adding a feature, put reusable transport in Prism, physical evolution in Impulse, shot-specific conversion in Cinema and packaging in the film tools. Give a new estimator an explicit option, define unsupported combinations, and test it against a fixed reference before changing a default. Record [GPU transport time](../engines/prism/src/raytracing/path/profile.rs) separately from scene preparation, acceleration builds, readback and encoding.

## 10. Evidence and limits

### Test boundaries

The [renderer tests](../engines/prism/tests) compare radiance estimates, optical boundaries, material responses, mesh updates and sample sequences. The [Cinema tests](../apps/cinema/validation) check application behavior and delivery. A still-frame comparison alone cannot establish temporal stability.

### Color data

The spectral thin-film path uses a separate [D65 quadrature table](../engines/prism/data/d65.in). The [data notice](../THIRD_PARTY.md) describes its provenance and regeneration.
