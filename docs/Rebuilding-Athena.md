# Rebuild Athena one working slice at a time

[Home](../README.md) · [Run the examples](Getting-Started.md) · [Prism](Prism-Architecture.md) · [Impulse](Impulse-Architecture.md) · [Athena](Athena-Architecture.md) · [Prism RT](Prism-RT-Architecture.md)

This is a learning sequence for implementing a small version of the system. The derivations start with deliberately limited cases so that each can be checked by hand. Follow the linked code for the production variants and the tests for their contracts.

The target is a moving, inspectable object. A solver should advance it without a graphics device. A viewport should show its position and identity. A path tracer should be able to sample it between frames. Keep those three tests independent.

## 1. Build the data model before the renderer

Give each mesh an array of local triangle corners. A corner needs a position and normal. For engineering views add a scalar, point label, element label and three edge coordinates. Give each instance a mesh handle, local transform, parent handle, material and visibility. Keep per-camera state in a separate view.

Compute `world(child) = world(parent) × local(child)` for column vectors. Use the inverse transpose of the linear part for normals, then normalize. Reject singular transforms when inversion is required. If a vertex is very far from the origin, subtract the part origin in double precision before converting to floats. Restore the origin in the instance transform.

**Build a test part.** Start with one positively oriented Hex8 in Gmsh order. Use the six oriented [face templates](../engines/prism/src/geometry/hex.rs). For each face, sort a copy of its four node IDs to form a lookup key. Retain the original cyclic order and owning cell. Keep faces that occur once, remove interior pairs, and flag counts above two for investigation. Split each exterior quad into two triangles. Hide the diagonal using the edge attribute.

**Check.** One cube gives six quads and twelve triangles. Two cubes sharing four node IDs give ten exterior quads and twenty triangles. If the count is twelve quads, check connectivity before debugging lighting. Equal positions with different IDs do not automatically merge.

[Scene storage](../engines/prism/src/scene.rs) · [Hex8 import](../engines/prism/src/geometry/hex.rs) · [In-memory cell](Bindings.md#send-a-hex8-cell)

## 2. Get a correct pixel and a correct pick

Start with a single unlit triangle and a depth buffer. Transform each position through the model, view and projection matrices. Interpolate vertex data with perspective correction. Draw a known normal as `0.5 × (n + 1)`. A face with world normal `(0, 0, 1)` should have a stronger blue channel. Test an occluded triangle before adding any lighting.

For a pixel center `(x + 0.5, y + 0.5)` in a top-left image, compute normalized coordinates `u = 2(x + 0.5)/width − 1` and `v = 1 − 2(y + 0.5)/height`. Unproject two depth values with the inverse view-projection matrix and perform the homogeneous divide. Their difference defines a ray direction. Transform the ray into part space, using homogeneous weights 1 for the origin and 0 for the direction.

Intersect triangles with the ray. Retain a hit with nonnegative barycentric coordinates summing to one. Compare distances in a common coordinate system across instances, especially under scale. Use barycentric weights for continuous fields. Keep discrete cell labels intact.

**Check.** Translate one of two instances sharing a mesh. The pick must move with that instance. Probe the center of a bore and make sure a generated cap did not close it. Inspect a scalar cell at a corner and in the interior.

[Camera](../engines/prism/src/view.rs) · [Picking](../engines/prism/src/interaction.rs) · [Section contours](../engines/prism/src/geometry/section.rs)

## 3. Compile a frame graph without a GPU

A frame is a dependency problem. Start with passes that read and write names. Each target descriptor contains size, format and sample count. Separate this planner from command encoding.

~~~text
Index producers and reject duplicate writes.
Starting at the requested exports, mark all required producers.
Repeat until no live passes remain
    Choose a pass whose inputs are available.
    Fail if no such pass exists.
    Append the pass and publish its outputs.
Mark the last reader of each resource.
Keep exports alive through the end of the frame.
For each output in schedule order
    Reuse a matching slot only if its last use precedes this write.
    Otherwise allocate a slot.
~~~

**Worked example.** Pass 0 writes A. Pass 1 reads A and writes B. Pass 2 reads B and writes C. If descriptors agree, C can reuse A's slot. B cannot reuse A's slot because pass 1 needs both. Export A for inspection and C now needs a third slot. This single example catches several common lifetime bugs.

Bind real textures only after the plan passes tests. Use a persistent mesh cache keyed by geometry changes, and a separate stream for instance transforms. A stationary scene should not incur a full geometry upload on every orbit.

[Compiler](../engines/prism/src/graph.rs) · [Schedule](../engines/prism/src/gpu/schedule.rs) · [Planner tests](../engines/prism/tests/graph.rs) · [GPU synchronization](../engines/prism/src/gpu/sync.rs)

## 4. Separate shading, coverage and data visualization

For a studio material start with diffuse reflectance `albedo / π`. Add a microfacet reflection term for incident direction `l`, view direction `v` and normal `n`. Let `h = normalize(l + v)` and use positive cosines.

~~~text
alpha = roughness²
D = alpha² / (π × ((n·h)² × (alpha² − 1) + 1)²)
F = F0 + (1 − F0) × (1 − v·h)⁵
specular = D × G × F / (4 × (n·v) × (n·l))
~~~

`D` is the GGX normal distribution. `G` accounts for masking and shadowing. `F` is Schlick's approximation to Fresnel reflectance. Bound the roughness away from zero, handle grazing angles and include the incident cosine when integrating. Reduce the diffuse share as energy shifts to specular reflection. Compare the sphere row with identical illumination.

For scalar displays normalize `(value − low) / (high − low)`, handle invalid ranges explicitly and map into a ramp. Keep physical shading out of diagnostic colors. For translucent inspection geometry, accumulate weighted premultiplied color and weight, track the product of transmitted alpha fractions, then composite against opaque color. This estimates order-independent coverage. Glass additionally needs refraction and optical path length.

**Check.** At a black/white boundary, half coverage in linear display light encodes to roughly 188 in 8-bit sRGB. Averaging encoded values gives 128 and produces dark edges. Inspect [the forward resolve test](../engines/prism/python/tests/test_prism.py) to see where tone mapping, sample averaging and display encoding enter the comparison.

[Studio lighting](../engines/prism/src/shaders/lighting.wgsl) · [Ghost accumulation](../engines/prism/src/shaders/geometry.wgsl) · [Multisample resolve](../engines/prism/src/shaders/msaa.wgsl)

## 5. Advance rigid bodies on a fixed clock

Use integer ticks and a fixed step `dt`. Accumulate elapsed time and advance while at least one step remains. A simple semi-implicit update first changes velocity by `a × dt` and then changes position by the new velocity times `dt`. Render interpolation should leave committed solver state unchanged.

Start with spheres. Test all pairs to obtain a reference. Add a bounding-box tree and verify it never drops a true overlap. The production [World](../engines/impulse/core/world.rs) defaults to an AABB tree. Candidate pairs still need narrow-phase contact tests.

For two frictionless spheres, let `n` point from A to B. Let `vn = (vB − vA)·n`. Skip the restitution impulse if the contact is separating. Write `wA` and `wB` for inverse masses, zero for a fixed body. Skip pairs with zero total inverse mass.

~~~text
j = −(1 + restitution) × vn / (wA + wB)
vA' = vA − wA × j × n
vB' = vB + wB × j × n
~~~

**Check.** Equal masses with unit restitution and normal velocities 1 and 0 should exchange velocities. With zero restitution both move at 0.5. Add angular velocity at the contact point and rotational inertia to the effective mass before trying boxes. Then solve multiple constraints iteratively, clamp accumulated normal impulses to be nonnegative and limit tangential impulse by the friction coefficient times the normal impulse.

[Spatial search](../engines/impulse/spatial) · [Contacts](../engines/impulse/rigid/contact.rs) · [Rigid tests](../engines/impulse/tests/rigid.rs) · [Hinged mechanism](../engines/impulse/examples/mechanism.rs)

## 6. Add elasticity and liquids as separate solvers

### A compliant distance constraint

For a two-particle link use `C = length(x1 − x0) − rest_length`. With compliance `c`, inverse masses `wi`, gradients `gi` and multiplier `λ`, one XPBD correction is

~~~text
a = c / dt²
delta_lambda = (−C − a × λ) / (sum(wi × dot(gi, gi)) + a)
xi += wi × gi × delta_lambda
λ += delta_lambda
~~~

Accumulate the multiplier through the iterations of one step. Guard against a zero-length direction. Start with one fixed endpoint and reconstruct velocity from the corrected positions. Double the iteration count and observe the extension under the same load. For volumetric elasticity continue with [FEM](../engines/impulse/fem) or [MPM](../engines/impulse/mpm). The [XPBD implementation](../engines/impulse/xpbd) is a smaller first target.

### A pressure-projected liquid

A staggered MAC grid stores pressure at cell centers and each velocity component on the corresponding faces. Particles retain motion and material state between grid solves.

1. Scatter particle mass and momentum to neighboring faces. Divide by the accumulated mass where nonzero. Save the pre-force grid velocity.
2. Add external forces and apply solid boundary conditions. Form divergence from opposite face differences divided by cell width.
3. For constant density solve `∇²p = (ρ / dt) ∇·u*`. Multiply both sides by −1 when assembling a positive system. A free surface uses a pressure reference. A fully closed component needs its null space handled.
4. Subtract `(dt / ρ) ∇p` from the face velocities. Check divergence again before transferring to particles.
5. PIC interpolates the new velocity. FLIP adds the interpolated change to each particle's old velocity. APIC carries a local affine velocity variation into the transfer. Evaluate the schemes on a rotating patch as well as a falling drop.
6. Advect particles with a time step small enough for the grid and boundary treatment. Measure liquid mass, momentum, divergence and solver residual independently.

The [pressure solver](../engines/impulse/flip/pressure.rs) uses preconditioned conjugate gradients with Jacobi or a multigrid V-cycle. Build the Jacobi case first. A V-cycle smooths local errors, restricts the residual, solves a coarse correction, prolongs it and smooths again. Compare **time to the same residual** before claiming a speedup.

[Transfer](../engines/impulse/flip/mod.rs) · [Sparse algebra](../engines/impulse/math) · [Pressure tests](../engines/impulse/tests/pressure.rs) · [Solver catalog](Impulse-Architecture.md)

## 7. Publish time and reconstruct a surface

Bake accepted states with exact event times. Suppose a second object appears at 0.375 seconds and output samples fall at 0.25 and 0.5. Interpolating by array index across the entire interval invents an object before birth. Insert the event, track identity and interpolate compatible data only within its lifetime. The [standalone test](../frameworks/athena/tests/standalone.rs) makes this failure reproducible.

For a liquid, start by summing compact particle kernels into a density field. Extract an isosurface and estimate outward normals from the negative density gradient when high density is inside. Store a material coordinate on each particle. Interpolate that coordinate with the same neighborhood weights so the grain travels with the liquid. Guard against mixing separate nearby sheets.

![Field projection, committed correspondence and shutter-time meshing](images/reconstruction.svg)

Reconstructing each frame independently makes topology and normals jump. Compare adjacent accepted states, reconcile correspondence, and evaluate a pair of field keys at shutter time before generating the render mesh. A render-only sample must not become the next committed simulation checkpoint.

**Check.** Render a rigid translation with a fixed texture, a thinning strand and a separating drop. Compare silhouette, normals and material coordinates separately. A still image cannot reveal a one-frame identity swap.

[Motion cache](../frameworks/athena/cache) · [Reconstruction](../frameworks/athena/geometry/reconstruction) · [Topology](../frameworks/athena/geometry/topology) · [Detailed liquid pipeline](Athena-Architecture.md#6-liquid-reconstruction-and-shutter-sampling)

## 8. Replace the viewport with a path integrator

Start with a pinhole camera and a diffuse box. Build one bottom-level acceleration structure per reusable geometry and a top-level structure for instances. Change one transform and inspect build counters. Rigid movement should permit geometry reuse. Deformation can invalidate the geometry structure.

At each surface, start from the rendering equation. The outgoing radiance is emitted radiance plus the integral of incident radiance times the BSDF and projected cosine. For a sampled direction with density `p` per unit solid angle, update the path throughput.

~~~text
throughput *= BSDF × abs(n·wi) / p(wi)
~~~

On a Lambertian surface sampled with a cosine distribution, `p = cos θ / π` and `BSDF = albedo / π`. The quotient reduces to albedo. Use that as a unit test. Add an explicit light sample and shadow ray, then combine light and BSDF sampling with multiple importance sampling. With one sample per strategy, the power weight is `pA² / (pA² + pB²)`. Convert area density to solid angle with `pω = pA × distance² / abs(nLight·(−wi))` and include the probability of selecting the light. Treat delta events separately.

**Check.** Two equal densities give weights of one half. A strategy with zero support should receive zero weight. Compare sample means across independent seeds before evaluating variance. Once diffuse lighting works, add specular reflection, dielectric boundaries, nested media and volume extinction. A homogeneous absorbing segment of length `d` transmits `exp(−σa × d)`. Doubling the distance should square that transmittance.

[Acceleration](../engines/prism/src/raytracing/acceleration.rs) · [BSDFs](../engines/prism/src/raytracing/path/bsdf.wgsl) · [Integrator](../engines/prism/src/raytracing/path/integrator.wgsl) · [Transport tests](../engines/prism/tests/transport.rs)

## 9. Finish a frame and measure it

Keep a linear floating-point accumulation buffer and sample counts. A stable online mean update is `mean += (sample − mean) / count` after incrementing the count. Reset on incompatible camera, scene or lighting changes. Save a linear EXR before display conversion. Apply exposure and a view transform for PNG delivery.

Validate an animation at three points. Compare raw linear frames against a higher-sample reference, inspect reconstructed frames for lost detail, then decode the delivery file and measure display-code changes. Track a moving feature before comparing its brightness. Use a separate disocclusion mask and compare edge width so that blur cannot masquerade as stability.

| Milestone | Reproducible check from the workspace root |
|---|---|
| Frame graph | `cargo test --release --locked -p athena-prism --test graph` |
| Broad phase and contact | `cargo test --release --locked -p athena-impulse --test spatial --test rigid` |
| Pressure projection | `cargo test --release --locked -p athena-impulse --test pressure` |
| Exact event replay | `cargo test --release --locked -p athena --test standalone` |
| End-to-end images | [Render a gallery pair](../showcase/README.md#glass-and-caustics) and compare the same crop |

For broader coverage see [contributor checks](../CONTRIBUTING.md), [production validation](../apps/cinema/validation) and [the RT reference](Prism-RT-Architecture.md).
