# Athena Architecture

**Athena workspace · Implementation reference**

Athena (雅典娜) is a procedural digital content creation (DCC) framework. It turns simulation results and authored motion into scenes that Prism can draw or ray trace. It also develops linear image sequences into display frames. A client can be a short engineering program that visualizes a finite element solution or a production application such as Cinema.

[Architecture](#1-system-architecture) · [Feature list](#2-feature-list) · [Motion](#3-time-motion-and-cache-format) · [Scene publication](#4-scene-publication-and-identity) · [Geometry](#5-procedural-geometry) · [Liquids](#6-liquid-reconstruction-and-shutter-sampling) · [GPU and volumes](#7-device-resident-geometry-and-volumes) · [Camera and materials](#8-camera-lighting-and-materials) · [Production](#9-exposure-development-and-production) · [Verification](#10-operation-and-verification)

[Library](../frameworks/athena/lib.rs) · [Examples](../frameworks/athena/examples) · [Cinema](../apps/cinema/README.md) · [Impulse architecture](Impulse-Architecture.md) · [Prism RT architecture](Prism-RT-Architecture.md)

## 1. System architecture

### Responsibility and dependency direction

The **application** chooses the time to evaluate. **Impulse** advances physical state. **Athena** preserves the identity of objects and surfaces as it converts that state into a representation **Prism** can render. This division matters when a camera asks for several views of the same simulation tick. Rendering one extra sample must leave the next physical state unchanged.

```mermaid
flowchart TD
    C["Cinema · Morning and Aurum"] --> A["Athena · athena"]
    E["Engineering examples and sandbox"] --> A
    C --> I["Impulse · athena-impulse"]
    C --> P["Prism · athena-prism"]
    A --> I
    A --> G["Impulse GPU · impulse-fields"]
    G --> I
    A --> P
    P --> R["Prism RT · optional feature"]
```

Arrows show which code uses which dependency. The [Athena manifest](../frameworks/athena/Cargo.toml) names the package `athena`. Rust imports it as `athena`. The crate lives in `frameworks/athena`. [Cinema](../apps/cinema/Cargo.toml) enables the Athena `rt` feature for its ray-traced work and can configure Impulse and Prism directly. The engines have no dependency on a film project.

| Component | Owns | Hands to the next stage |
|---|---|---|
| [Impulse](../engines/impulse/lib.rs) and [GPU fields](../engines/impulse/compute/gpu/src/lib.rs) | Physical state, integration, solver convergence and accepted steps | Indexed skins, transforms, particle pools and sampled fields |
| [Athena](../frameworks/athena/README.md) | Motion records, sampling, mesh construction, correspondence, device adapters, reusable looks and exposure integration | Prism scenes, resident meshes and volumes, display frames |
| [Prism](../engines/prism/README.md) | Scene resources, drawing, acceleration structures, light transport and film buffers | Preview images, linear radiance, auxiliary image channels and display conversion |
| [Cinema](../apps/cinema/README.md) | Shot definitions, solver settings, event times, lighting choices, camera direction, output schedules and editing | Configured render jobs, validation results and delivered films |

A project composes these operations through Rust functions and types. The implemented graph in the liquid code records geometric correspondence between samples. A visual node editor, a general dependency evaluator and an interactive asset browser are outside the current library.

### Choosing a data path

| Requirement | Entry point | State the caller must preserve |
|---|---|---|
| Seek repeatedly through a small analytic animation | [`cache::bake` and `Clip::load`](../frameworks/athena/cache/mod.rs) | Clip ID, exact timeline and stable primitive order |
| Display an indexed surface or changing populations on the CPU | [`Bridge::publish_tracked`](../frameworks/athena/scene/snapshot/mod.rs) | Prototype order, instance keys and surface epochs |
| Draw a large opaque particle population | [`ResidentParticles`](../frameworks/athena/rendering/resident.rs) | Shared device, pool capacity, prototype and bounds |
| Trace a deforming mesh with fixed faces | [`SurfaceStream`](../frameworks/athena/rendering/rt/surface.rs) or [`LiveFem`](../frameworks/athena/rendering/rt/fem.rs) | Original point numbering, connectivity, node and epoch |
| Trace a sheet that can split or merge | [`Topology`](../frameworks/athena/geometry/topology/mod.rs) and [`Sweep`](../frameworks/athena/animation/sweep.rs) | Accepted field history and adjacent tick samples |
| Change a look or combine existing EXR exposures | [`pipeline::develop`](../frameworks/athena/pipeline/develop.rs) | Ordered linear masters, dimensions and exposure scales |

For example, a bending beam keeps its exterior faces. Upload its connectivity once and update positions. A liquid bridge can pinch off between frames. Sample its density over time and extract a new boundary at each requested time. Reusing last frame’s triangle numbers would give unrelated pieces a shared motion history.

## 2. Feature list

The default build links native Prism, Impulse and `impulse-fields`. A client can use the motion and CPU geometry APIs without opening a graphics device. The optional `rt` feature activates Prism RT and the additional Athena modules below. Feature selection controls compilation. Device requirements depend on the operation.

| Area | Implemented features | Build |
|---|---|---|
| [Core](../frameworks/athena/core/mod.rs) and [dynamics](../frameworks/athena/dynamics/mod.rs) | Fixed ticks, exact event keys, application-defined motion sources, camera and primitive capture | Default |
| [Cache](../frameworks/athena/cache/mod.rs) and [animation](../frameworks/athena/animation/mod.rs) | Validated binary clips, direct seeks, interpolation and discontinuous changes | Default |
| [Scene](../frameworks/athena/scene/mod.rs) | Balls, ellipsoids, frustums, triangles, strand markers, tracked balls and a stackless preview BVH | Default |
| [Snapshot bridge](../frameworks/athena/scene/snapshot/mod.rs) | Static meshes, dynamic skins, shared prototypes, per-instance materials, scalar values and topology checks | Default |
| [Procedural geometry](../frameworks/athena/geometry/procedural/mod.rs) and [meshing](../frameworks/athena/geometry/meshing/mod.rs) | Bead prototype, swept tubes and closed height surfaces | Default |
| [Camera](../frameworks/athena/camera/mod.rs) and [pipeline](../frameworks/athena/pipeline/mod.rs) | Sampled framing and bounded frame selection | Default |
| [Resident drawing](../frameworks/athena/rendering/resident.rs) | GPU instance packing and indirect opaque drawing | Default, GPU |
| [Liquid geometry](../frameworks/athena/geometry/reconstruction/mod.rs) | Surface nets, sheet recovery, neck constraints, tracked contours and subframe isosurfaces | `rt` |
| [Resident RT](../frameworks/athena/rendering/rt/mod.rs) | Spray instances, streamed water and FEM surfaces, rim sweeps and live deformation | `rt` |
| [Volumes](../frameworks/athena/volume/mod.rs) | Smoke, combustion, thermal emission, aerosol detail and tracking bounds | `rt` |
| [Lighting](../frameworks/athena/lighting/mod.rs) and [materials](../frameworks/athena/materials/mod.rs) | Physical lens conversion, studio lighting, optical finishes, texture sets and object-space projection | `rt` |
| [Compositing](../frameworks/athena/compositing/mod.rs) and [development](../frameworks/athena/pipeline/develop.rs) | Scene-linear grading, glow, luminance shaping, EXR integration and PNG output | `rt`, CPU development |

The [crate root](../frameworks/athena/lib.rs) re-exports `Bridge`, `bead` and `resident`. With `rt` it also exposes `rt` and `volume`. The [impact fixture](../frameworks/athena/fixtures/drop_scene.rs) and [sandbox](../frameworks/athena/sandbox/main.rs) are working clients. The sandbox retains its executable name `impulse-effects`.

## 3. Time, motion and cache format

### Sampling policy

A [`MotionSource`](../frameworks/athena/dynamics/mod.rs) evaluates a requested time in seconds and returns an Athena `Scene` and `Camera`. The client owns integration, initial conditions and any rewind policy. `Sample::capture` copies the camera framing, converts the scene items to primitive records in insertion order and retains any live tracking map. The source may accept extra drop records. The version-one baker supplies an empty slice.

[`Timeline::new(rate_hz, ticks, events)`](../frameworks/athena/core/mod.rs) generates inclusive keys from zero to `ticks / rate_hz`. It checks for a positive rate and tick count, strictly increasing representable tick times and finite events inside the interval. It merges the events into the tick list, sorts by time and removes exact duplicates. Two nearby but distinct floating-point times remain distinct.

The [Morning schedule](../apps/cinema/projects/morning/motion.rs) makes this concrete. It uses the [Impulse rate](../engines/impulse/lib.rs) of 240 Hz for four seconds. Pencils (ID 3) has 961 keys including the endpoint. Hammer (ID 2) adds [contact at 1.36 s](../apps/cinema/projects/morning/shots.rs), between ticks 326 and 327, for 962 keys. The event key lets a fracture appear at the requested instant. Cinema supplies those IDs and the event time.

### Version-one motion file

[`PRSMOT01`](../frameworks/athena/cache/mod.rs) stores little-endian binary data. The clip ID selects an external schedule. The file contains a time in each header, but no global key count or independent description of the schedule.

| Record | Size | Contents |
|---|---:|---|
| File prefix | 12 bytes | Eight ASCII magic bytes followed by a `u32` clip ID |
| Key header | 36 bytes | Eight `f32` values for seconds, eye XYZ, target XYZ and framing height, then a `u32` primitive count |
| Primitive | 64 bytes | Four `Vec4` words for geometry, type and paint |
| Entire key | `36 + 64N` bytes | Header and exactly `N` primitive records, with `N ≤ 8192` |

The writer validates each key. It rejects tracked instances because this format has no identity table. Only the recorded framing survives from the camera. Aperture, light setup, floor properties, solver state and GPU buffers remain application data. A motion file supports presentation and replay. Restarting a simulation requires a separate solver checkpoint.

The loader calls the schedule callback with the clip ID, then reads the entire sequence and checks each time against its expected `f32` value. It checks finite vectors, positive framing height, count limits, primitive tags and end of file. A missing event, truncated record or extra trailing byte invalidates the load. A successful load establishes the preconditions for random access.

### Interpolation and event boundaries

[`Clip::sample`](../frameworks/athena/animation/mod.rs) bounds the requested time and finds the last key at or before it by binary partition. An exact hit returns that key. Between times $t_a$ and $t_b$, the fraction is $u=(t-t_a)/(t_b-t_a)$. Eye, target and height use linear interpolation. Geometry follows stricter rules.

1. If the primitive counts differ, hold the entire earlier geometry until the later key.
2. For equal counts, compare each slot’s type and full paint vector. A mismatch holds that slot at its earlier value.
3. For compatible slots, interpolate the first three words and preserve the type tag. The paint remains constant.

Equal type and paint cannot distinguish two identical-looking objects that exchange slots. Use the live path with stable keys when a client compacts its particle array.

The [standalone test](../frameworks/athena/tests/standalone.rs) is independent of Cinema. At 4 Hz with three ticks and an extra event at 0.375 s, its keys are 0, 0.25, 0.375, 0.5 and 0.75 s. A seek to 0.374 s returns one ball. At 0.375 s it returns two. A later seek back to 0.125 s still interpolates the first ball and camera correctly.

## 4. Scene publication and identity

### Analytic scene and preview traversal

The [analytic scene](../frameworks/athena/scene/mod.rs) stores an axis-aligned bound for each primitive. Its portable motion record uses the fourth component of the third geometry word as a tag.

| Tag | Shape | Representation |
|---|---|---|
| 1 | Ellipsoid or sphere | Center and three radii. A ball has equal radii. |
| 2 | Frustum | Two endpoints with a radius at each end |
| 3 | Triangle | Origin and two edge vectors relative to it |

The remaining paint word travels with the primitive. `mark_strand` uses spare coordinates on the proxy records to mark a strand and its first element. `tracked_ball` records a 64-bit key against the current item index in a separate map.

`Scene::build` computes a bounding volume hierarchy (BVH) by splitting along the largest extent and selecting the median of primitive bound centers. A depth-first traversal stores each subtree contiguously. The fourth component of the lower bound points to the first node after that subtree. A missed box can therefore skip all descendants without a traversal stack.

**Capture before building the preview BVH.** Partitioning reorders the items in place. Insertion order is part of the motion and tracking contract. A preview list can be built from a separate copy when the original order must survive.

### Persistent Prism scene

The [snapshot bridge](../frameworks/athena/scene/snapshot/mod.rs) maintains one Prism scene across updates. Register static meshes with `add_static`, one hidden mesh slot per surface with `add_surface` and reusable instance prototypes with `add_group`. Snapshot surfaces and groups must follow registration order. The [Morning stage](../apps/cinema/projects/morning/bridge.rs) handles the project-specific conversion of analytic samples to that layout.

| Identity | Scope | What survives an update |
|---|---|---|
| Surface slot | Registered surface | Scene node and mesh handle, even while empty |
| Surface epoch | Period of stable indexed corners | Deformation history while the epoch and ordered corner identities match |
| Instance key | One prototype group | The node associated with a logical instance through reordering, temporary absence and re-entry |
| Material label | Shading assignment | A material can change through `set_instance_material` while retaining the instance node |

`publish` derives keys from slot numbers and supplies no surface epochs. `publish_tracked` accepts explicit keys and epochs. It first checks time, layout, key counts, uniqueness within a group, finite poses, positive scales and normalized rotations. It stages every surface update before mutating the scene. Invalid data in a later surface therefore leaves earlier surfaces unchanged.

For a nonempty surface, continuity requires a matching `Some(epoch)`, equal corner counts and equal point and element identifiers at **every** corner. The bridge calls `Mesh::deform` only for that case. Otherwise it builds a fresh mesh in the existing slot. An empty skin hides the node and clears the epoch. Change the epoch whenever connectivity or semantic point identity changes, including a remesh that happens to reproduce the old indices.

For each instance group, the bridge hides previous nodes and then looks up or creates one per current key. It updates scale, rotation and translation and makes that node visible. A returning key reuses its node. Assign a fresh key to a newly born object. A long-lived group retains entries for keys it has seen.

### Surface attributes and normals

An Impulse `Skin` supplies double-precision positions, indexed triangles and optional per-point scalar values. The conversion validates face indices and attributes, then accumulates corner-angle-weighted unit face normals. For edge vectors $u$ and $v$ at one corner,

$$
\theta = \operatorname{atan2}(\lVert u \times v \rVert, u \cdot v), \qquad
n_i = \operatorname{normalize}\left(\sum_{f \ni i}\theta_{if}\,\hat n_f\right).
$$

This weighting reduces the influence of thin triangles on a smooth highlight. A degenerate accumulated normal falls back to positive Z. Each face expands to three Prism vertices with one-based point and element IDs, a scalar value or zero, and a one-hot edge coordinate. The [GPU normal pass](../frameworks/athena/rendering/rt/convert.wgsl) uses the same angle weighting with a precomputed adjacency table.

## 5. Procedural geometry

### Shared prototypes and strands

[`bead()`](../frameworks/athena/geometry/procedural/mod.rs) builds a unit sphere with 16 longitude intervals and 10 latitude bands. It omits the degenerate triangle at each polar cell. The resulting 288 triangles form a reusable prototype. Particle transforms can supply the position and radius for each instance.

[`Strand::sweep`](../frameworks/athena/geometry/procedural/strand.rs) builds a tube from centerline knots. The procedure keeps the same vertex order while the curve bends.

1. Interpolate each interval with a cubic Hermite curve. Endpoint tangents use one-sided differences. Interior tangents use half the difference between adjacent knots.
2. Sample four subintervals per span and normalize the analytic derivative. A collapsed tangent or nonpositive radius invalidates the sweep.
3. Choose a lateral reference axis for the first ring. Rotate it through the shortest arc between successive tangents and re-orthogonalize the frame.
4. Place 24 points on each circular section. Join neighboring rings with two triangles per side and wrap across the seam.

For $K$ knots the tube has $4(K-1)+1$ rings. With a fixed knot count, the faces keep their indices. Both ends are open because the pencil assembly seats them inside its tip and ferrule. A client needing a closed volume must supply caps or adjoining geometry.

### Closed height surfaces

[`height_surface`](../frameworks/athena/geometry/meshing/mod.rs) accepts absolute Z heights, a positive horizontal spacing and a flat bed below all sample heights. X varies fastest and the XY grid is centered at the origin. Each dimension must be at least two. A mirrored grid at bed level closes the bottom with reversed winding. Boundary quads close the perimeter.

For a grid of width $W$ and height $H$, the mesh contains $2WH$ points and $4(WH-1)$ triangles. The orientation test checks that every directed edge has a reverse partner and integrates signed volume for a known grid. A height surface can represent a single free height per XY location. Overhangs, cavities and detached drops need a three-dimensional field or an independent mesh.

## 6. Liquid reconstruction and shutter sampling

A splash has two kinds of continuity. Wood grain should follow material as the sheet stretches. The surface must also be free to separate when the liquid neck empties. Athena tracks local surface neighborhoods to stabilize the material, then evaluates a time-varying scalar field to determine the visible boundary.

```mermaid
flowchart TD
    A["Impulse particles and velocities"] --> B["Project density, motion and material displacement"]
    B --> C["Filter and constrain the contour"]
    C --> D["Fit and relax surface-net vertices"]
    H["Last committed graph"] --> E["Nominate and reconcile matches"]
    D --> E
    E -->|"Accepted checkpoint only"| H
    C --> F["Capture two adjacent field keys"]
    E --> F
    F --> G["Evaluate field at shutter time"]
    G --> M["March tetrahedra and emit corners"]
    M --> P["Prism resident mesh"]
```

The [reconstruction library](../frameworks/athena/geometry/reconstruction/mod.rs) supplies WGSL source, storage allocation, tracking and interpolation. The [Morning controller](../apps/cinema/projects/morning/reconstruct.rs) allocates the grid, advances [its liquid model](../apps/cinema/projects/morning/liquid.rs), schedules passes, selects optional recovery modes and adds ballistic drops. The current kernels include wood-specific coordinates and a stationary tabletop transition. A new material or differently oriented substrate needs an appropriate mapping.

### Contour reconstruction at a solver key

The [surface kernels](../frameworks/athena/geometry/reconstruction/reconstruct.wgsl) consume a regular lattice. The first three components of each field sample carry material displacement. The fourth is density. A density of 0.5 defines the boundary.

| Pass | Algorithm | Artifact it addresses |
|---|---|---|
| `filter_contour` | Smooth density before sign classification and restrict mixing across discontinuous material coordinates | Rapid changes in the set of crossed cells |
| `recover_sheet` | Fit a local plane from nearby samples. Require support in two tangent directions and limit recovery to that disk | Holes in a stretched sheet and false surfaces around isolated drops |
| `thin_contour` | Apply a minimum against the supplied local neck profile after recovery | A wide density kernel filling a gap that has already opened |
| `cells` | Find edge crossings and assign a shared surface-net vertex to each crossed cell | Disconnected per-face estimates at a common vertex |
| `relax` | Exchange estimates between cells joined by surface faces. Invalidate vacated entries in the alternating buffers | Grid imprint and smoothing through separated sheets |
| `project_contour` | Evaluate a Catmull–Rom field and its analytic gradient at the relaxed point. Take a bounded Newton correction where safe | Shrinkage of convex tips and thinning caused by relaxation |

The direct surface-net path can emit one quad per sign-changing grid edge. The shutter path uses the tracked network for normals and material coordinates and extracts triangles separately. In Morning the controller performs four relaxation passes before projection. Optional sheet recovery precedes the neck constraint so a draining bridge can still separate.

### Persistent local topology

[`Topology::encode`](../frameworks/athena/geometry/topology/mod.rs) clears the winner buffer, dispatches `nominate`, then dispatches `reconcile`. A [track](../frameworks/athena/geometry/topology/topology.wgsl) stores a position, compressed material coordinates and normal, a connectivity mask and an identity derived from birth sample and birth cell.

1. **Trace backward.** Estimate a prior position from confidence-weighted measured displacement. Ignore candidates without sufficient motion evidence and search the 27 cells around the estimated origin.
2. **Choose one predecessor.** Reject mismatches in normal direction, normal offset and material coordinates. Rank the remaining candidates by position error, normal disagreement and material drift.
3. **Resolve collisions.** Pack a ten-bit score and a 22-bit cell index into a single unsigned word. An atomic maximum chooses at most one successor for each predecessor, including a deterministic tie break. The host consequently limits the graph to $2^{22}$ entries.
4. **Check the neighborhood.** A surviving identity requires at least two links that agree with the old graph. Retaining a quad diagonal also requires a consistent previous face. Four nearby vertices alone are insufficient.
5. **Transfer attributes.** Apply confidence-weighted tangential correction while giving the current measured surface priority along the normal. Blend the prior normal only when compatible. Further attenuate material reuse when coordinates disagree.

The graph has committed and candidate storage. `encode` writes a candidate. `commit` swaps the two buffers. Sampling a shutter pose does not itself commit history. Morning advances the committed graph at three-tick intervals and captures intermediate keys as needed. Its forward controller rejects a rewind beyond available keys. Replaying an earlier interval requires restored or rebuilt history.

### Continuous time and changing connectivity

[`Sweep`](../frameworks/athena/animation/sweep.rs) alternates two endpoint buffers by tick parity. Each lattice key occupies 16 bytes and stores signed density, a rate and packed normal and material information. The rate comes from local motion where reliable. Otherwise the secant supplies the slope.

For normalized time $u$ and endpoint levels $a,b$, let $d=b-a$. The [interpolation kernel](../frameworks/athena/animation/interpolate.wgsl) limits each measured rate $r$ to a slope $m$ in the direction of change.

$$
m=\operatorname{sign}(d)\,\operatorname{clamp}(\operatorname{sign}(d)r,0,1.5|d|)
$$

$$
F(u)=a+(b-a)u^2(3-2u)+u(1-u)\big[(1-u)m_a-u m_b\big].
$$

The bound orders the cubic control values, so a single lattice point cannot oscillate through the threshold within one interval. Exact integer phases use the stored key. Material interpolation weights each endpoint by occupied support. This prevents an empty endpoint from pulling a newly exposed grain coordinate toward zero.

For extraction, each cube uses six tetrahedra sharing its low-to-high body diagonal. A generated table covers all 256 corner masks. Canonical edge ordering makes adjacent cells evaluate the same crossing. The shader refines an edge root with a bounded step, skips zero-area triangles and appends the surviving corners. Connectivity can change inside the exposure.

A triangle consumes 96 bytes. The atomic counter records requested triangles even when the destination fills. The caller must check the count before publishing. Morning reads back the count, checks the capacity and copies the active range on the GPU to a buffer that can outlive the next extraction. It appends separately generated spray geometry. This path avoids downloading the bulk mesh while retaining a synchronization point for sizing.

## 7. Device-resident geometry and volumes

### Resource lifetime and submission

A resident resource stays in device memory between simulation and drawing. The solver, converter and renderer must share a wgpu device. Create long-lived connectivity and scratch buffers once. Encode simulation work before conversion, submit the encoded commands and retain the resulting sample until Prism has consumed it.

The [opaque particle adapter](../frameworks/athena/rendering/resident.rs) returns an `InstanceStream` that borrows reusable instance and indirect buffers. The [RT adapters](../frameworks/athena/rendering/rt/mod.rs) produce `ResidentMesh` or `ResidentVolume` outputs suitable for a sampled exposure. Applications must distinguish reusable working memory from a sample that several shutter evaluations may still reference.

| Adapter | Data conversion | Identity and limits |
|---|---|---|
| [`ResidentParticles`](../frameworks/athena/rendering/resident.wgsl) | Pack live particle transforms, material data and indirect draw arguments for a prototype | Caller supplies the mesh and bounds. Capacity must fit storage and dispatch limits. |
| [`Spray`](../frameworks/athena/rendering/rt/mod.rs) | Pack a center, radius and object label for each sphere instance | Fixed slots or pool permutation with a birth generation. Inactive radii disable instances. |
| [`SurfaceStream`](../frameworks/athena/rendering/rt/surface.rs) | Upload face indices and ordered neighbor pairs once. Compute point normals and expand to triangle corners on the GPU. | Preserve original point order. Replace the stream for a connectivity change. |
| [`Crown`](../frameworks/athena/rendering/rt/surface.rs) | Sweep an 80-point closed section through the simulated rim samples and wrap both seams | Fixed grid connectivity supports a continuous rim. Separation uses the field path in Section 6. |
| [`LiveFem`](../frameworks/athena/rendering/rt/fem.rs) | Advance the Impulse GPU FEM system and add displacement to rest positions | Global node order includes interior nodes. Only exterior faces enter the render mesh. |

A compacted particle index is temporary. [`pool_spray`](../frameworks/athena/rendering/rt/convert.wgsl) writes the compacted record back to its stable slot. For a live particle of generation $g$ in slot $s$, its label is $I_0+s+(g-1)C$ for capacity $C$. Rebirth therefore changes the label even when storage is reused. Reserve a nonoverlapping label range and reset before exhausting 32-bit IDs.

For GPU water, supply one four-float record per top point, with height in the first component. The bed stays fixed. For FEM supply displacement vectors in global solver order. `LiveFem::step` invalidates the cached render mesh. The first `sample` after a step regenerates the exterior. Subsequent calls return the cached geometry until the next step.

### Gas and optical fields

Impulse evolves gas composition and velocity. Athena samples those fields and converts them into quantities that Prism can integrate along a ray. These adapters have fixed lattice layouts and world bounds for the existing studies.

| Constructor | Input grid | Optical grid | Detail and sampling |
|---|---:|---:|---|
| [`Plume::new`](../frameworks/athena/volume/mod.rs) | 64³ | 64³ | Smoke and heat conversion with a fresh global tracking bound |
| [`Flame::new`](../frameworks/athena/volume/combustion.rs) | 64³ | 64³ | Combustion conversion with local brick bounds |
| `Flame::thermal` | 64³ | 128³ | Reconstructed thermal optics, advected material coordinates and an optional fine aerosol field |
| `Flame::resolved` | 128³ | 128³ | Native high-resolution gas, thermal optics and emission sampling without auxiliary flow or tracer grids |

[`encode_with_reaction`](../frameworks/athena/volume/combustion.rs) validates input storage and a fraction in $[0,1]$. It interpolates physical quantities before the nonlinear temperature response. The [conversion shader](../frameworks/athena/rendering/rt/convert.wgsl) uses a calibrated three-band incandescent response, separate soot and cooled-aerosol coefficients and an optional reaction term for blue emission.

Thermal sampling uses two complementary bounds. A brick covers $8^3$ cells and its extinction bound includes neighboring samples that can contribute under interpolation. A separate reduction computes an emission-weighted center and spatial extent to guide light sampling. Emission outside that suggested region still contributes.

When using the thermal detail path, advance [smoke coordinates](../frameworks/athena/volume/smoke.rs) and any enabled [fine aerosol](../frameworks/athena/volume/aerosol.rs) once per coupled gas tick, including warm-up. Multiple evaluations of the same interval read the bracketing fields. Increasing shutter samples must leave the smoke’s advection time unchanged.

## 8. Camera, lighting and materials

### From framing to a physical lens

An Athena [`Camera`](../frameworks/athena/camera/mod.rs) includes eye, target, framing height, aperture and project parameters. The `framed_lens` helper preserves the vertical framing on a 24 mm sensor. For distance $D$, framing height $H$ in the same units and scale $s$, it sets

$$
f_{\mathrm{mm}} = 24\,D\,s/H.
$$

At a distance of 2 m with 1 m of framing height and unit scale, this gives 48 mm. The caller supplies an f-number and may override focus distance. The default focus is the given distance, in meters. Pass positive physical dimensions. The helper constructs a Prism lens directly. Prism takes the aperture samples used for depth of field and bokeh.

[`lighting::studio`](../frameworks/athena/lighting/mod.rs) provides a uniform environment and three rectangular emitters with separate radiance values and orientations. A project may replace that rig with modeled surroundings such as [Morning’s kitchen](../apps/cinema/projects/morning/kitchen). The application chooses placement and intensities. Prism handles visibility, light selection and transport.

### Optical finishes

[`Finish::surface`](../frameworks/athena/materials/mod.rs) returns a modified base material and a Prism scattering model. The table records implementation defaults. They give a reproducible starting point for look development and depend on the project’s scene scale.

| Finish | Base roughness | Optical behavior |
|---|---:|---|
| Ceramic | 0.26 | Layered dielectric with index 1.48 and a strong smooth clearcoat |
| Wood | 0.46 | Anisotropic layered finish for mapped wood. Without maps it uses figured wood with spacing 0.065. |
| Wax | 0.32 | Closed subsurface interface with index 1.43, scattering 15 and RGB absorption 0.36, 1.0 and 3.4 |
| Metal | 0.265 | Metallic weight 1 and anisotropy 0.58 |
| Egg | 0.47 | Layered dielectric with index 1.53 and a weak coat |

The separate `candle_wax()` helper selects diffusion with RGB transport rates of 3.6, 8.2 and 17 per scene unit and transmission 0.34. Shorter blue transport produces warmer transmitted light. [Morning’s material bindings](../apps/cinema/projects/morning/materials) choose which model applies to each object.

### Texture loading and projection

An [`Atlas`](../frameworks/athena/materials/assets.rs) uses a client-supplied directory and loads each finish’s map set once. Nodes that share the finish reuse its texture data. Every finish requests `<stem>-roughness.png` and `<stem>-height.png` as linear inputs. Wood, ceramic and egg also request `<stem>-color.png` with sRGB decoding. The stems are `wood`, `ceramic`, `egg`, `metal` and `wax`.

`project` derives vertical bounds from the mesh. `project_range` accepts explicit bounds so related pieces can use a common scale. Near-horizontal caps use planar XY coordinates. Side faces use cylindrical longitude and normalized height. Longitude is unwrapped relative to a triangle-local anchor, with pole values inferred from valid neighbors. This keeps a seam-crossing triangle from sampling an entire tile. Rigid movement preserves the object coordinates. A deforming liquid instead needs the transported material coordinates described in Section 6.

## 9. Exposure development and production

### Frame selection and development order

[`frame_range`](../frameworks/athena/pipeline/mod.rs) accepts `all`, one zero-based index or a half-open range. For seven frames, `1..4` selects frames 1, 2 and 3. An empty shot, an empty range or an out-of-bounds index fails before work begins.

[`develop`](../frameworks/athena/pipeline/develop.rs) reads consecutive scene-linear EXR files and produces one display PNG for each complete group. The caller provides input and output directories, a shot stem, stride, exposure values and an optional look. A stride of two groups `beam-000.exr` and `beam-001.exr` into `beam-000.png`. The next group starts at input index 2.

For stride $N$, linear beauty values $L_i$ and exposure scales $e_i$, the group uses the first exposure as its common reference.

$$
L_{\mathrm{group}}=\frac{1}{N}\sum_{i=0}^{N-1}\frac{e_i}{e_0}L_i.
$$

For two inputs with scales 2 and 1, the result before grading is $0.5L_0 + 0.25L_1$. The display writer receives the reference exposure 2. Combining already tone-mapped PNGs would lose the linear relationships required by this calculation.

The function rejects invalid stems, zero stride, incomplete groups, nonpositive or nonfinite reference exposure, invalid weights and changing image dimensions. The development path needs the `rt` build for Prism’s image APIs. It can run without opening a graphics device or advancing a simulation.

### Scene-linear look

[`Look::apply`](../frameworks/athena/compositing/mod.rs) runs a Prism grade, optional glow and an optional luminance curve in that order. Display conversion follows these operations.

| Stage | Implemented operation |
|---|---|
| Grade | Apply the configured Prism grade to the integrated linear image. |
| Bright extraction | For peak channel $p>0.42$, remove a fraction $0.105(1-0.42/p)$ from the source and accumulate it on a quarter-resolution grid. |
| Glow | Approximate two Gaussian spreads with three separable box passes per scale. Bilinearly reconstruct the two layers with weights 0.31 and 0.69. |
| Shadow response | Use luminance weights 0.2126, 0.7152 and 0.0722. Ease the shadow gain back to one by luminance 0.05. |
| Highlight response | Above the knee, compress excess $x$ to $x/(1+\mathrm{strength}\,x)$ and retain a configurable fraction of the remaining tail. Scale RGB together. |

The glow tests exercise a centered emitter and a light next to the image boundary. A centered light redistributes energy inside the test frame. At the edge, the blur must never wrap around to the opposite side. These spatial operations have no temporal history.

### Production ownership

[Morning](../apps/cinema/projects/morning/mod.rs) and [Aurum](../apps/cinema/projects/aurum/main.rs) are Cinema projects. Their settings determine which Athena services run. [Morning development](../apps/cinema/projects/morning/develop.rs) supplies shot-specific arguments. [Production jobs](../apps/cinema/production/jobs.py) and the [final cut](../apps/cinema/production/final_cut.py) orchestrate rendering and editing. [Cinema validation](../apps/cinema/validation) evaluates the resulting sequences and delivered packages.

| Change | Owning component |
|---|---|
| The physics of a beam, fluid transfer or gas evolution | [Impulse](Impulse-Architecture.md) |
| Conversion of a solver result, sampling of a contour or reuse of an instance | [Athena](../frameworks/athena/lib.rs) |
| Ray traversal, BSDF evaluation, light transport or film reconstruction | [Prism RT](Prism-RT-Architecture.md) |
| Contact time in a particular shot, prop placement, a look preset or edit timing | [Cinema](../apps/cinema/README.md) |

## 10. Operation and verification

### Build and reproduce

Use a Rust 2024 toolchain. Run these commands from [`frameworks/athena`](../frameworks/athena). The first command exercises the public motion API without a GPU. The second includes the hardware-dependent tests normally marked ignored. The third renders the cantilever sequence. The last two require a compatible native adapter with Vulkan ray queries.

~~~powershell
cargo test --release --locked --test standalone
cargo test --release --locked --features rt --all-targets -- --include-ignored --test-threads=1
cargo run --release --locked --features rt --example live_fem -- target/live-fem
~~~

For a Rust project next to the Athena checkout, use the dependency below. Add the `rt` feature for ray tracing.

~~~toml
[dependencies]
athena = { path = "../Athena/frameworks/athena" }
~~~

### Worked example · A deforming cantilever

The [live FEM client](../frameworks/athena/examples/live_fem.rs) creates a 12-element Hex8 beam, fixes four nodes at one end and applies equal downward loads to the four free-end nodes. It holds the load through output frame 9 and releases it for the remaining motion. The two images come from the same run of this example.

| Frame 0 · Initial shape | Frame 9 · Under load |
|---|---|
| ![Straight gold cantilever fixed to a support](images/beam-000.png) | ![The free end of the same cantilever bends downward](images/beam-009.png) |

The application registers one Prism node and constructs `LiveFem` with the global rest points and exterior triangles. The initial frame needs no step. Each subsequent frame advances 16 ticks at 384 Hz, so the presentation rate is 24 fps. The client encodes the deformation, submits it, renders the resident sample at 960 × 540 and writes the spatially filtered film. The output directory contains `beam-000.png` through `beam-047.png`.

The verification run produced 48 frames and completed $47\times16=752$ solver steps with zero rejected steps. The final preconditioned conjugate gradient solve converged in eight iterations. The run exercises solver-to-renderer integration. For numerical accuracy, compare the solver separately with an analytical solution or a converged reference mesh.

### Verification matrix

| Coverage | Evidence | What is checked |
|---|---|---|
| Public API without Cinema | [Standalone tests](../frameworks/athena/tests/standalone.rs) | Event insertion, random access, incompatible schedules, invalid times and frame bounds |
| Scene persistence | [Snapshot tests](../frameworks/athena/scene/snapshot/tests.rs) | Visibility, failed updates, changed connectivity at equal face counts, reordering and re-entry |
| Procedural geometry | [Strand](../frameworks/athena/geometry/procedural/strand.rs) and [height mesh](../frameworks/athena/geometry/meshing/mod.rs) | Fixed corner order, radius and winding, closed edges, signed volume and rendering of a reconstructed liquid |
| Time-varying surfaces | [Sweep cases](../frameworks/athena/animation/sweep.rs), [tracking tests](../apps/cinema/projects/morning/tracking_tests.rs) and [project controller](../apps/cinema/projects/morning/reconstruct.rs) | Cube masks, consistent interior edges, tracked motion, shutter sampling and replay of contour history |
| Resident conversion | [RT integration tests](../frameworks/athena/rendering/rt/tests.rs) | CPU/GPU mesh agreement, live Hex8 and Tet4 motion, recycled spray slots, gas bounds, thermal optics and smoke advection |
| Linear image processing | [Development](../frameworks/athena/pipeline/develop.rs) and [compositing](../frameworks/athena/compositing/mod.rs) | HDR accumulation before display, invalid weights, glow energy and border behavior |

The standalone motion tests need no GPU. The complete RT suite also exercises native device paths. Run Cinema’s project tests separately for shot-specific behavior.

### Other engineering entry points

- [`mesh_fem`](../frameworks/athena/examples/mesh_fem.rs) reads a binary MSH 2.2 mesh and checks an affine patch without a graphics device.
- [`loaded_hex`](../frameworks/athena/examples/loaded_hex/main.rs) separates mesh loading, solving, result output and rendering. Its inputs include meters per unit, Young’s modulus, Poisson ratio and total force.
- [`impact_sheet`](../frameworks/athena/examples/impact_sheet.rs) stages an Impulse benchmark through the snapshot bridge.
- [`resident`](../frameworks/athena/examples/resident.rs) exercises the native particle path on a shared device.

See the [manifest](../frameworks/athena/Cargo.toml) for feature definitions and the [workspace guide](../README.md) for build commands.
