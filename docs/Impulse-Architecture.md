# Impulse Architecture

**Athena workspace · Implementation reference**

Impulse is a headless multiphysics engine. It advances rigid bodies, particles, deformable solids, liquids and gases, and exchanges forces and heat between selected systems. The Rust library owns the CPU models and numerical reference implementations. A separate wgpu package runs selected solvers and data processing on the GPU. Applications can use the results for engineering studies, interactive visualization or offline animation.

[Architecture](#1-system-architecture) · [Feature list](#2-feature-list) · [Time and state](#3-time-and-state) · [Contact](#4-spatial-search-and-rigid-contact) · [Linear solvers](#5-linear-systems-and-pressure-projection) · [Liquids](#6-liquids-and-free-surfaces) · [Solids](#7-deformable-solids-and-fracture) · [Multiphysics](#8-heat-gas-and-material-coupling) · [GPU and production](#9-gpu-execution-and-production-integration) · [Verification](#10-operation-and-verification)

[CPU library](../engines/impulse/lib.rs) · [GPU library](../engines/impulse/compute/gpu/src/lib.rs) · [Examples](../engines/impulse/examples) · [Athena architecture](Athena-Architecture.md) · [Prism RT architecture](Prism-RT-Architecture.md)

## 1. System architecture

### Ownership and dependencies

The central design decision is **who owns the state and advances its clock**. A rigid-body scene can call `World::step` directly. A coupled water and cloth experiment gives the scheduler access to both solvers so that it can reject a whole tick. A film shot can drive a GPU solver at hundreds of steps per second and publish samples at camera times. These applications share physical models and data structures while retaining control of their own error and sampling policies.

```mermaid
flowchart TB
    App["Experiment, CAE client or Cinema"] -->|parameters and time| Host["CPU solvers and coupled schedules"]
    App -->|device, buffers and dispatches| Device["GPU solvers and compute primitives"]
    Host --> Core["Geometry, spatial search and sparse algebra"]
    Host -->|accepted state| Export["Snapshots, fields, meshes and diagnostics"]
    Device -->|selected readback| Export
    Device -->|shared device| Resident["Resident fields and instance buffers"]
    Export --> Analysis["Regression tests, CSV, OBJ and replays"]
    Export --> Adapter["Athena scene and rendering adapters"]
    Resident --> Adapter
    Adapter --> Prism["Prism visualization and offline rendering"]
```

The arrows show runtime data flow. The [`athena-impulse` package](../engines/impulse/Cargo.toml) builds without a GPU or a renderer. The optional [`impulse-fields` package](../engines/impulse/compute/gpu/Cargo.toml) depends on the CPU package and wgpu. The application supplies the graphics device when compute and rendering share resources. Athena and Cinema depend on Prism for visualization. Impulse can run independently of both.

| Source | Responsibility | State owned here |
|---|---|---|
| [core](../engines/impulse/core) | Scene geometry, physical properties, clocks, scheduling and publication | `World`, settings, statistics, coupled step reports and snapshots |
| [spatial](../engines/impulse/spatial), [collision](../engines/impulse/collision), [rigid](../engines/impulse/rigid) | Candidate search, contact generation, continuous collision detection and constrained dynamics | Bounds, persistent manifolds, body mass and motion, joints and islands |
| [math](../engines/impulse/math), [compute](../engines/impulse/compute) | Operators, sparse matrices, preconditioners, CPU work and optional GPU kernels | Solver workspaces, grid hierarchies and device buffers |
| [particles](../engines/impulse/particles), [sph](../engines/impulse/sph), [flip](../engines/impulse/flip) | Ballistic particles, soap films, particle liquids and particle–grid liquids | Live particles, surface fields, markers and staggered grids |
| [xpbd](../engines/impulse/xpbd), [fem](../engines/impulse/fem), [mpm](../engines/impulse/mpm), [fracture](../engines/impulse/fracture) | Constraints, continuum mechanics, constitutive response, damage and separation | Nodes, elements, material points, bonds and fracture surfaces |
| [thermal](../engines/impulse/thermal), [gas](../engines/impulse/gas), [coupling](../engines/impulse/coupling) | Heat transfer, reactive transport, phase transitions and interface exchange | Thermal history, species, interface contacts and energy accounts |
| [Athena](../frameworks/athena/README.md) | Scene construction, surface reconstruction, motion caching and publication to Prism | Geometry samples, material coordinates and resident render resources |
| [Cinema](../apps/cinema/README.md) | Shot timing, project-specific scene setup and film production | Production parameters, camera choices and editorial settings |

The crate root re-exports common types. Existing clients may use `Sphere` for `RigidBody`, `elastic` for `xpbd`, `linear` for `math` and the `fluid` facade for shared marker, SPH and FLIP types. The source directories above are the implementation locations.

## 2. Feature list

Select a solver by the physical quantity that has to survive a step. Surface detail, mechanical stress and liquid volume require different state representations.

| Workload | Implemented model | Execution and scope |
|---|---|---|
| Rigid mechanisms and impacts | Six-degree-of-freedom bodies, friction, restitution, joints, sleep, swept collision and impact events | CPU `World`. Selected GPU fluids and materials have their own collider interfaces |
| Debris and tracer particles | Seeded impact bursts, finite lifetimes, gravity, floor response and bounded storage | CPU particles and an independent GPU pool with drag, compaction and indirect drawing |
| Pressure-driven particle liquids | Weakly compressible SPH and divergence-free SPH, wall boundaries, viscosity and sphere interaction | CPU and GPU. Moving sphere coupling is available in the DFSPH path |
| Grid liquids and splashes | PIC, FLIP, APIC, staggered pressure projection, density contours and transported material coordinates | CPU reference and GPU grid solvers. Specialized refinement and spray transfer on the GPU |
| Cloth, flexible rods and soft solids | Extended position-based dynamics (XPBD), compliant stretch, bending and volume constraints | CPU. Cloth participates in selected coupled schedules |
| Engineering solids | Tet4 and Hex8 elasticity, static and implicit linear solves, nonlinear equilibrium and damage | CPU assembly and nonlinear mechanics. GPU backward Euler for fixed linear models |
| Large deformation | Moving least squares material point method (MLS-MPM), rubber, snow, sand, clay and damage | CPU sparse nodes and GPU grid kernels |
| Fracture | Cohesive bonds, local stiffness degradation, crack skins and volumetric fragment generation | CPU fracture geometry, GPU material damage and phase-system bonds |
| Heat and phase change | Conduction, specific enthalpy, latent heat, bond evolution, liquid pressure and vapor transitions | CPU and GPU particle systems with explicit energy diagnostics |
| Fire and smoke | Staggered gas transport, buoyancy, combustion, cooling and projection | CPU gas solver and specialized GPU combustion and candle grids |
| Soap bubbles and foam | Thin-film transport, deformation, rupture, rim dynamics, contact, coalescence and ligament breakup | CPU film dynamics and independent local 3D liquid domains for emitted ligaments |
| Analysis and presentation | Solver reports, indexed meshes, scalar fields, instancing, replays and device-resident transfer | Headless clients, Prism adapters and Cinema |

GPU support is selected per solver. A GPU pressure solve does not move the entire surrounding scene to the device. In particular, the general rigid constraint solver, the XPBD system and nonlinear finite-element equilibrium run on the CPU.

## 3. Time and state

### Coordinates and defaults

The CPU library uses SI units, right-handed coordinates and positive Z upward. Positions and rotations use double-precision `DVec3` and `DQuat`. Device kernels generally use 32-bit floats. Convert model scale, time and material units consistently at the application boundary. A film’s model-space length alone does not establish a measured physical dimension.

| [World setting](../engines/impulse/core/simulation.rs) | Default | Consequence |
|---|---:|---|
| `dt` | 1/240 s | A committed tick advances the world clock by this interval |
| Gravity | (0, 0, −9.81) m/s² | Can be changed on the world |
| `iterations` | 12 | Constraint sweeps per solve |
| `bounce_threshold` | 0.2 m/s | Suppresses low-speed restitution and impact chatter |
| `sleep_ticks` | 120 | Quiet islands can sleep after half a second at the default rate. Zero disables sleep |
| `max_ccd_steps` | 8 | Bounds splits at times of impact for bodies with `ccd` enabled |
| `floor` | Restitution 1.0, friction 0.8 | Optional horizontal support. `None` removes it |

### Choosing the stepping API

| Entry point | Participants | Failure and retry policy |
|---|---|---|
| [`World::step`](../engines/impulse/core/world.rs) | Rigid bodies, joints and the optional floor | A further required collision split beyond the budget rolls the tick back. Inspect `statistics()` |
| [`World::step_coupled`](../engines/impulse/core/scheduler.rs) | Rigid world, SPH, selected spheres and an optional XPBD sheet | Saves the starting state and retries eligible failures with twice as many equal subdivisions, up to the caller’s limit |
| [`coupling::materials::Solver::step`](../engines/impulse/coupling/materials.rs) | Rigid world, optional MPM points and optional cloth | Caller supplies subdivisions. Failure restores the participating systems so the caller can retry |
| Individual solver APIs | FLIP, gas, FEM, phase change, film and other isolated systems | The client supplies inputs, checks each solver’s status and coordinates publication |

For a coupled SPH tick the scheduler checks the liquid timestep bound, validates the sheet, advances its constraints, exchanges sphere impulses through the fluid, checks both pressure projections, applies liquid–sheet reactions and advances rigid motion. It checks the resulting particle and cloth state before accepting the interval. For `n` subdivisions, the sheet uses the `n`th root of its full-tick velocity retention to keep damping consistent.

A rejection restores body state and the contact cache, liquid particles and any participating cloth positions and velocities. Invalid sheet configuration requires correction. A smaller interval can help with a fluid timestep violation, failed projection or exhausted continuous collision budget. `StepReport` records projection results, exchange totals, retry count and the last rejection.

**Publish only accepted time.** An empty impact list can describe either quiet motion or a rejected rigid tick. Compare `requested_dt` and `accepted_dt` before advancing an external clock, writing a sample or emitting debris. For coupled calls, check the returned result first. A render frame can span many simulation ticks.

## 4. Spatial search and rigid contact

### Spatial acceleration

Impulse selects the index to match the query. A rotating box needs an overlap query over its full bounds. An SPH particle needs all neighbors within a kernel radius. An MPM particle needs node indices for a prescribed stencil. These operations have different costs and update patterns.

| Structure | Query and update |
|---|---|
| [Refittable AABB tree](../engines/impulse/spatial/bvh.rs) | Default rigid [broad phase](../engines/impulse/collision/broad_phase.rs). Updates collider bounds, refits the hierarchy and sorts overlapping pairs before narrow-phase processing. `World::with_broad_phase` accepts an alternative |
| [Spatial hash](../engines/impulse/spatial/spatial_hash.rs) | Maps occupied Cartesian cells to point indices. SPH neighborhoods and cohesive lattice construction filter nearby candidates by distance |
| [Uniform grid](../engines/impulse/spatial/uniform_grid.rs) | Direct cell addressing and an extra upper plane for face-centered velocity components |
| [Sparse node grid](../engines/impulse/spatial/sparse_grid.rs) | Assigns compact indices to active MPM nodes and shares them across overlapping particle stencils |
| [GPU bins](../engines/impulse/compute/gpu/src/bins.rs) and [radix sort](../engines/impulse/compute/gpu/src/sort.rs) | Histogram, exclusive scan and scatter create contiguous ranges for neighborhood queries. A separate stable key/index sort supports Morton ordering |

### From motion to contact

1. **Construct the body.** [Shapes](../engines/impulse/core/geometry.rs) include balls, boxes specified by half extents, local-Z capsules, convex hulls, compounds and triangle meshes. Use convex geometry or compounds for dynamic bodies. [Body](../engines/impulse/rigid/body.rs) positions refer to the center of mass. Use `origin()` to place an offset mesh and measure joint anchors from the center of mass.
2. **Integrate motion.** Gravity changes dynamic velocities. The [drift](../engines/impulse/core/time_integration.rs) advances centers and normalizes quaternion rotations. For a freely spinning asymmetric body, the integrator holds world angular momentum fixed, estimates spin at the midpoint, rotates the inertia tensor and recovers the final spin.
3. **Split at impact when required.** [Continuous collision detection](../engines/impulse/collision/continuous.rs) uses linear shape casts for flagged bodies. A split advances to the first impact and leaves the remainder to another sweep. A collision-free final sweep can finish even after the last allowed split. Angular motion during a cast remains a limitation for long, fast-spinning parts.
4. **Generate contacts.** The [narrow phase](../engines/impulse/collision/narrow_phase.rs) delegates shape-specific manifold queries to Parry’s persistent dispatcher. Each pair retains its manifold workspace and impulses. A 1 mm margin maintains resting support through small corrections. A new impact requires actual contact and sufficient approach speed.
5. **Solve constraints.** The [contact solver](../engines/impulse/rigid/contact.rs) warm-starts from cached impulses and performs projected Gauss–Seidel sweeps. It clamps accumulated normal impulse to nonnegative values and tangential impulse to the Coulomb disk of radius `μ λₙ`. The pair uses the geometric mean of friction coefficients and the smaller restitution. Position correction translates the centers.
6. **Resolve connected motion.** [Distance, ball and hinge joints](../engines/impulse/rigid/joint.rs) supply bilateral constraints. [Islands](../engines/impulse/rigid/island.rs) group connected dynamic bodies for wake and sleep decisions. Two stacks touching a common static floor can sleep independently. Contact and joint sweeps run serially.

Use `candidates` to inspect how much work survives spatial culling, `contacts` for actual constraint points and `warm_starts` for cache reuse. A candidate pair may produce several contact points. The [mechanism example](../engines/impulse/examples/mechanism.rs) records these quantities while a hinged hammer hits a stack.

### Event-driven particles

[`Particles::burst`](../engines/impulse/particles/mod.rs) converts an accepted `Impact` into a bounded set of seeded ballistic particles. Each carries a monotonic birth ID, position, velocity, radius and remaining lifetime. The CPU pool uses the library’s fixed `DT` and one-way floor response. A client running a different world frequency must schedule that pool separately. The [GPU pool](../engines/impulse/compute/gpu/src/particles.rs) advances particles, marks survivors and uses scan and scatter to compact live entries in insertion order. Neither pool supplies the pressure, stress or phase history required by the continuum solvers.

## 5. Linear systems and pressure projection

### Shared numerical contract

The [linear solver](../engines/impulse/math/linear_solver.rs) separates matrix application from preconditioning. A caller can use a matrix-free operator or [compressed sparse row storage](../engines/impulse/math/sparse_matrix.rs). Conjugate gradient (CG) and preconditioned CG (PCG) require a symmetric positive definite constrained system. PCG also requires a fixed symmetric positive definite preconditioner.

For a system `A x = b`, the CPU convergence test is

```text
r = b − A x
‖r‖₂ ≤ max(absolute tolerance, relative tolerance × ‖b‖₂)
```

When the recursive residual reaches the tolerance, the solver evaluates the true residual. If they disagree and iterations remain, it restarts from the measured residual. A returned report can still indicate nonconvergence. Check `converged`, the final residual and the iteration count together. Missing supports, a null pressure mode or an indefinite tangent require attention to the model before raising the iteration limit.

### Staggered pressure projection

The [MAC grid](../engines/impulse/flip/pressure.rs) stores pressure in cells and normal velocities on faces. Given provisional velocity `u*`, constant density `ρ` and interval `Δt`, the projection solves the discrete pressure problem and corrects face velocities.

```text
−div(grad p) = −(ρ / Δt) div(u*)
u_new = u* − (Δt / ρ) grad p
```

Air has zero pressure. Closed walls have zero normal flow. A fully occupied box needs a fixed pressure reference to remove the constant null mode. The pressure residual measures how closely the linear system was solved. Post-projection divergence measures the remaining local volume error per unit time. Inspect both when diagnosing a liquid or gas step.

| Preconditioner | Implementation and intended use |
|---|---|
| Jacobi | Diagonal inverse. Low setup cost suits small systems and rapidly changing occupancy |
| [Geometric multigrid](../engines/impulse/math/multigrid.rs) | Unit cube with zero Dirichlet boundary values. Trilinear prolongation, full weighting and a rediscretized coarse operator provide a symmetric V-cycle |
| [CPU masked multigrid](../engines/impulse/flip/hierarchy.rs) | Groups occupied cells in 2 × 2 × 2 blocks. Constant prolongation `P`, transpose restriction and `PᵀAP` retain wall, air and reference contributions. Forward and backward Gauss–Seidel sweeps surround coarse correction |
| [GPU masked multigrid](../engines/impulse/compute/gpu/src/grid/hierarchy.rs) | Rebuilds Galerkin coefficients for the current mask, retains buffers and bindings, and uses matched weighted Jacobi smoothing with a scalar coarsest solve |

The CPU automatic policy uses multigrid-preconditioned CG (MGPCG) for closed grids with at least 4,096 cells. It can reuse the matrix and hierarchy while occupancy remains unchanged. Select the policy through `MacGrid::solver` or the gas solver’s `set_pressure_solver`. The GPU grid defaults to Jacobi and exposes `grid.pressure.multigrid` for explicit selection.

The pressure comparison illustrates the tradeoff. A closed 18 × 12 × 30 column required 195 Jacobi-PCG iterations and 25 MGPCG iterations. Over 240 steps of a small APIC wave, MGPCG reduced the total from 12,271 to 2,828 iterations, yet elapsed time increased from 391 to 431 ms in that run. Compare complete step cost, including hierarchy setup, on the intended workload.

## 6. Liquids and free surfaces

### Smoothed particle hydrodynamics

The [SPH solver](../engines/impulse/sph/mod.rs) represents a liquid by equal-mass particles. A compact cubic spline and spatial hash provide density sums and kernel gradients. A reference lattice normalizes density. Boundary samples account for missing support near walls. Viscosity is explicit.

- **WCSPH** evaluates a Tait pressure law from density. The stiffness and speed of sound constrain the usable timestep.
- **DFSPH** first projects predicted compression, advects the particles, updates neighborhoods and projects the compression rate. The CPU implementation suppresses tensile pressure and skips the rate constraint below 98% of rest density. Density and divergence have separate convergence flags.
- **Moving spheres** exchange momentum with the liquid. The [GPU DFSPH implementation](../engines/impulse/compute/gpu/src/sph/dfsph.rs) evaluates displaced fluid with a radial ghost lattice, includes boundary velocity and reduces opposing pressure and contact impulses per sphere. Zero inverse mass prescribes motion. Finite inverse mass allows a reaction.

For free-surface pressure failures, first inspect the timestep, support near boundaries and which projection missed its tolerance. A small density error can coexist with an unconverged rate projection.

### Particle–grid transfer

In [`Flip::step`](../engines/impulse/flip/mod.rs), markers scatter to staggered grid faces using quadratic B-splines. The grid applies external acceleration and projects velocity. Each marker gathers from the corrected field, then moves using a midpoint sample of grid velocity. The returned Courant number measures the largest advective travel in cell widths.

| Transfer | Velocity carried to the next step | Practical effect |
|---|---|---|
| PIC | Interpolated projected velocity `v_pic` | Repeated averaging damps small-scale motion |
| FLIP | `(1 − β) v_pic + β (v_old + Δv_grid)` | A larger blend `β` preserves more particle motion and can retain more noise |
| APIC | Interpolated velocity and a local affine velocity matrix | Transfers local rotation and shear through the particle stencil |

### Geometry, volume and material identity

The [CPU surface extractor](../engines/impulse/flip/surface.rs) splats particle density onto a sampling grid and generates indexed triangles with marching tetrahedra. A fixed isovalue is available for repeatable comparisons. `reconstruct_volume` instead bisects the isovalue for up to 16 contours and returns the closest sampled volume. Check `volume()` against the requested target. A matched total volume can still hide a missing ligament or an overly thick sheet.

[Mapped reconstruction](../engines/impulse/flip/mapped.rs) evaluates geometry and transported material coordinates from the same marker support. The CPU extractor expects markers in the same order as the initial reference map. If a client reorders markers, it must apply the same permutation to that map. A wood pattern sampled at these coordinates moves with a detached drop. Vertex indices alone cannot identify material across a change in topology.

The production liquid path adds [sheet refinement](../engines/impulse/compute/gpu/src/grid), [ligament evolution](../engines/impulse/compute/gpu/src/grid/ligament.rs) and [spray ownership](../engines/impulse/compute/gpu/src/grid/spray.rs). A parcel takes ownership of specific equal-volume marker slots. Those slots retain their labels and cease participating in the bulk solve until deposit. An audit should recover `withdrawn = returned + airborne` in marker units, then check linear and angular momentum independently. A visually continuous surface is a separate reconstruction test.

## 7. Deformable solids and fracture

### XPBD constraints

[XPBD](../engines/impulse/xpbd/constraints.rs) advances predicted positions and iteratively corrects constraint error. For scalar constraint `C(x)`, inverse masses `wᵢ`, compliance `α` and accumulated multiplier `λ`, each projection computes

```text
α̃ = α / Δt²
Δλ = (−C − α̃ λ) / (Σᵢ wᵢ ‖∇ᵢC‖² + α̃)
Δxᵢ = wᵢ ∇ᵢC Δλ
```

The [cloth builder](../engines/impulse/xpbd/cloth.rs) generates stretch, shear and signed dihedral bending constraints. The [rod builder](../engines/impulse/xpbd/rod.rs) derives axial stiffness `EA/L` and bending stiffness `EI/L` from a circular section and a lumped centerline mass. It has no independent twist degree of freedom. The [tetrahedral builder](../engines/impulse/xpbd/solid.rs) shares edges, distributes mass and constrains signed cell volumes. Pinned points have zero inverse mass. Include their support reactions when checking momentum balance.

### Finite elements and Hex8 meshes

The [element implementation](../engines/impulse/fem/element.rs) uses constant reference gradients for Tet4 and a trilinear map with 2 × 2 × 2 Gauss integration for Hex8 in Gmsh vertex order. The material and reference mesh determine the elastic response. Prescribed Cartesian degrees of freedom constrain the displacement field.

| Path | Implemented algorithm | Checks |
|---|---|---|
| [Linear static](../engines/impulse/fem/solver.rs) | Solve the supported system `K u = f` with PCG | Element orientation, supports, free residual, work and internal forces |
| [Linear dynamics](../engines/impulse/fem/solver.rs) | Backward Euler with lumped mass. Solve `(K + M/Δt²) u_new = f + M(u + Δt v)/Δt²` and update velocity from displacement change | Commit after a successful solve. Check timestep sensitivity and damping |
| [GPU linear dynamics](../engines/impulse/compute/gpu/src/fem.rs) | Assemble a [fixed operator](../engines/impulse/fem/assembly.rs) on the host. Queue loads, prediction, PCG, state commit and surface publication on the device | Rebuild the operator when the defining mesh, constraints or timestep change |
| [Finite-strain equilibrium](../engines/impulse/fem/nonlinear.rs) | Total Lagrangian compressible neo-Hookean elasticity, consistent tangent, Newton iterations and block-Jacobi PCG | Backtracking requires a decreasing residual and positive sampled Jacobians. The constrained tangent must support PCG |
| [Quasi-static damage](../engines/impulse/fem/damage.rs) | Alternate equilibrium and irreversible damage updates at quadrature points | Track released work and convergence of the coupled update |

For the nonlinear model, `F` is the deformation gradient, `J = det(F)` and `λ, μ` are Lamé parameters. First Piola stress is `P = μF + (λ ln J − μ) F⁻ᵀ`. The exported von Mises field uses the Cauchy stress averaged over each cell’s current volume. Preserve the distinction between reference-volume integration and current-volume stress when comparing results.

The [Hex8 patch example](../frameworks/athena/examples/mesh_fem.rs) checks mesh connectivity and integration under prescribed strain. The [loaded example](../frameworks/athena/examples/loaded_hex) instead fixes the bottom, integrates a top-face load and solves equilibrium. Its millimeter conversion, elastic constants, 20 N load and selected faces are assumptions of that experiment. A new engineering model needs verified units, supports, material parameters and load direction.

### MLS-MPM

[Material points](../engines/impulse/mpm/mod.rs) retain position, velocity, reference volume, an affine velocity gradient `C`, elastic deformation `Fₑ` and permanent volume ratio. Each step scatters to a transient grid, applies forces and contact, then gathers motion and updates the constitutive state. Quadratic B-splines give each point a 27-node stencil.

For particle mass `m`, reference volume `V₀`, node offset `d`, weight `w`, grid spacing `h` and Kirchhoff stress `τ`, the contributions and update are

```text
node mass      += w m
node momentum  += w [m v + (m C − 4 Δt V₀ τ / h²) d]
C_new           = (4 / h²) Σᵢ wᵢ vᵢ dᵢᵀ
F_trial         = (I + Δt C_new) Fₑ
```

The [constitutive update](../engines/impulse/mpm/constitutive.rs) selects compressible neo-Hookean rubber, logarithmic-strain snow with principal stretch limits and hardening, cohesionless Drucker–Prager sand, or clay with a von Mises return that preserves volumetric strain. The material experiments give parameter sets and impact fixtures. Treat these as reproducible examples when developing a calibrated material.

### What constitutes a fracture

| Mechanism | What changes | What it can establish |
|---|---|---|
| [Scalar damage](../engines/impulse/fracture/damage.rs) | Maximum principal tensile stretch drives irreversible stiffness loss and released work in FEM or MPM | Local softening. Mesh connectivity stays intact |
| [Cohesive lattice](../engines/impulse/fracture/cohesive.rs) | A bilinear opening law weakens reference bonds irreversibly. Broken bonds cease transmitting force. Current-space penalty contacts handle collision | Dynamic separation and connected components of surviving bonds |
| [Crack reconstruction](../engines/impulse/fracture/surface.rs) | Broken axial bonds create opposing skins on a cell-centered Cartesian lattice. Local surviving links decide corner sharing | Explicit crack faces on the supported lattice, including partial cracks within one component |
| [Voronoi fragmentation](../engines/impulse/fracture/voronoi.rs) | A 3D diagram clips a solid of revolution across profile bands. Adjacent shards share each cut triangulation with reversed winding | Matching fragment geometry for the hammer and egg. Seed placement and release conditions determine the cut pattern |

For a cohesive bond with stiffness `k`, peak opening `a` and failure opening `b`, the maximum attained opening `q` is clamped to `[a,b]`. The damage fraction `D = b(q − a) / [q(b − a)]` reduces tensile stiffness and reaches one at failure. Complete separation consumes `k a b / 2` of work. This gives a direct energy check independent of the number of rendered fragments.

## 8. Heat, gas and material coupling

### Mechanical interfaces

The coupled schedules are explicit. Each interface computes a reaction at a particular point in the participating solvers’ updates. The ordering matters, especially when a thin surface lies inside a grid stencil.

| Interface | Exchange and restrictions |
|---|---|
| SPH ↔ rigid spheres | Pressure and normal interaction exchange linear impulses. Track the sphere reaction in the projection report |
| [SPH ↔ XPBD sheet](../engines/impulse/coupling/surface.rs) | Finite-radius markers contact triangles. Barycentric weights distribute normal and friction impulses across mobile vertices and pinned supports |
| [MPM ↔ rigid bodies](../engines/impulse/coupling/materials.rs) | Contacts modify grid velocities between scatter and gather. The standalone material contact path supports spheres and oriented boxes |
| [Cloth ↔ grains and rigid bodies](../engines/impulse/coupling/materials.rs) | After gather, the solver uses marker radius, pre-advection position and triangle motion to catch sheet crossings. The combined fabric path requires sphere colliders |

Check the vector sum of impulses on both sides and at supports. Check penetration separately. A balanced reaction can coexist with leakage through a thin triangle. The material contact study uses an independent geometric crossing test to detect this failure.

### Gas transport and heat

[Gas](../engines/impulse/gas/mod.rs) uses a closed rectangular MAC grid with cell-centered temperature and four mass concentrations in kg/m³. The [transport step](../engines/impulse/gas/transport.rs) backtraces face velocity, adds thermal buoyancy and smoke weight, and uses the pressure solver to enforce incompressibility. Scalar fluxes across interior faces remove exactly what the neighbor receives. Outflow and diffusivity bound the scalar substeps.

The [reaction model](../engines/impulse/gas/combustion.rs) activates above ignition temperature. A finite-rate exponential consumes fuel up to the available oxidizer, produces smoke and other products, and adds heat in proportion to reacted mass. The [thermal interface](../engines/impulse/coupling/heat.rs) connects cells to bodies of finite heat capacity. For capacities `C₁, C₂` and conductance `G`, a pair exchanges

```text
s = 1/C₁ + 1/C₂
Q = (T₁ − T₂) (1 − exp(−s G Δt)) / s
```

Forward and reverse half steps distribute this exchange across the contact list. Compare the change in sensible energy against supplied heat, reaction heat and heat lost by the other bodies. The closed-box gas experiments and the production candle use different domains and boundary conditions.

### Phase change and energy accounting

The [enthalpy curve](../engines/impulse/thermal/phase.rs) maps specific enthalpy to temperature and solid, liquid and vapor fractions. During fusion and vaporization, energy changes the phase mixture at the transition temperature. The [particle system](../engines/impulse/coupling/phase/mod.rs) retains mass, identity and thermal history through melting, boiling, condensation and freezing. It combines phase-specific volumes by mass fraction and evolves cohesive bonds as solid fraction changes. Compression-only SPH uses liquid and gas exponents of 7 and 1.4.

[Energy accounting](../engines/impulse/coupling/phase/energy.rs) includes kinetic, cohesive, contact, compression and thermal storage. At fixed geometry a local iteration balances enthalpy against changes in mechanical storage. Viscosity generates heat and a configurable share of fracture work returns to thermal storage.

```text
residual = final storage − initial storage
           − external mechanical work − supplied heat
           + fracture work retained outside thermal storage
```

Internal exchange cancels from this balance. Time integration error remains visible. FEM and MPM track their own damage work separately. Equal point masses, fixed support and moderate expansion bound the density contrasts appropriate for this phase model.

The [GPU phase path](../engines/impulse/compute/gpu/src/phase/mod.rs) uses spatial bins, directed bonds and staged updates. It takes gravity and per-point heat in joules. Domain and bond capacity are fixed at initialization. Overflow or an invalid trial preserves the previous state. Use the CPU path for arbitrary per-point mechanical loads.

## 9. GPU execution and production integration

### Dispatch and synchronization

The [compute layer](../engines/impulse/compute/gpu/src/compute.rs) accepts an application device and command encoder. Headless clients can request an adapter. Reusable operations include hierarchical exclusive scan over 256-element blocks, dot-product reduction to a device scalar, stable radix sorting of key/index pairs, spatial bins, [sparse operations](../engines/impulse/compute/gpu/src/sparse.rs) and [PCG](../engines/impulse/compute/gpu/src/pcg.rs). A client can encode successive dispatches before queue submission. Full particle downloads are optional.

The [adaptive controller](../engines/impulse/compute/gpu/src/adaptive.rs) uses reductions to bound speed, including affine motion and material wave speed where applicable. It accounts for gravity, moving boundaries and viscosity as appropriate to the solver. The standard controller limits travel to 0.32 grid cells for MPM, 0.45 cells for grid liquids and 0.25 smoothing lengths for DFSPH. Specialized film schedules can set their own bounds.

**GPU progress has a different commit boundary from `World::step_coupled`.** In `advance_grid` and `advance_liquid` an unsuccessful request can contain successful earlier substeps. Resume from `progress.elapsed` and request only the remaining duration. Replaying the whole interval against partially advanced state would advance time twice. Record accepted time, the limiting condition and any failed solve before exporting a sample.

### Publishing simulation state

| Path | Producer and consumer | Data contract |
|---|---|---|
| [Owned snapshot](../engines/impulse/core/snapshot.rs) | CPU solver → [Prism scene adapter](../frameworks/athena/scene/snapshot/mod.rs) | Time in seconds, indexed triangle skins, optional per-point scalar arrays and ordered groups of poses. The adapter binds materials and prototypes and computes normals |
| [Resident instances](../frameworks/athena/rendering/resident.rs) | GPU pool → [packing shader](../frameworks/athena/rendering/resident.wgsl) → Prism raster passes | Live count and device particle buffers generate transforms, material data and an indirect draw command. A prototype mesh can be reused |
| [Resident volumes](../engines/prism/src/raytracing/path/resident.rs) | GPU fields → [field conversion](../frameworks/athena/rendering/rt/convert.wgsl) → Prism RT | Shared-device resources carry a sampled volume into the renderer. Conversion maps physical fields to optical coefficients |
| [Cinema sampling](../apps/cinema/projects/morning) | Solver and scene controller → surface, instance and volume samples | Shot timing, remeshing, shutter interpolation, optical materials and lighting belong to the application and renderer |

A `Skin` contains positions, triangle indices and either an empty scalar array or one scalar per point. A `Pose` stores a center, orientation and scale. Consumers should verify finite values, valid indices and slot counts before replacing an existing scene. Mesh indices are local to a sample. For topology-changing animation, carry marker identity, reference coordinates or explicit surface correspondences across samples.

### Production extensions

The film added specialized physics after the original engine roadmap. The following cases illustrate which parts can be reused and which choices belong to a shot.

**Wooden splash.** The [liquid scene](../apps/cinema/projects/morning/liquid.rs) seeds 768,000 markers in the bottom 15 layers of an 80 × 80 × 60 grid. The calibrated preset runs at 600 Hz with additional Courant-limited subdivisions, a FLIP fraction of 0.94 and masked MGPCG. Three levels of [local refinement](../engines/impulse/compute/gpu/src/grid/refine.wgsl) resolve exposed sheet regions. Child boundary velocities preserve parent face flux, so the coarse projection still controls long-range pressure.

A moving sphere exchanges impulse with the liquid. The [closure model](../apps/cinema/projects/morning/closure.rs) estimates the cavity rebound and redistributes fast crest motion. The [ligament kernel](../engines/impulse/compute/gpu/src/grid/ligament.wgsl) uses the unstable wavelength factor `2kr√(1 − (kr)²)` for wavenumber `k` and radius `r`, with local thinning taking over below half the original radius. The [surface fit](../frameworks/athena/geometry/reconstruction/reconstruct.wgsl) and [topology tracker](../frameworks/athena/geometry/topology/topology.wgsl) recover thin geometry and grain motion for exposure. The calibrated impact response and fitted visual thickness are specific approximations to check separately from marker conservation.

**Soap film and foam.** [Surface transport](../engines/impulse/particles/film_flow.rs) stores liquid and surfactant per reference area and divides by the current area ratio to recover local thickness and coverage. [Shell dynamics](../engines/impulse/particles/film_dynamics.rs) couple isothermal gas to a reduced deformation model. [Drying](../engines/impulse/particles/film_drying.rs) can trigger a local instability. [Taylor–Culick retraction](../engines/impulse/particles/film_rupture.rs) accumulates swept liquid into a [moving rim](../engines/impulse/particles/film_rim.rs).

Each emitted [ligament](../engines/impulse/particles/film_ligament.rs) has a translating free-surface domain. The [spray solver](../engines/impulse/particles/film_spray.rs) labels components on the full liquid grid before reducing detail for display. The [foam model](../engines/impulse/particles/film_foam.rs) retains draining separator films across contacts and supports coalescence. The breakup study used 64 × 32 × 32 cells per ordinary parcel and 128 × 64 × 64 for the largest. The wet-foam approximation limits neighbors to twelve and mergers to one per step. A connected dry-foam network would require additional physics.

**Candle and smoke.** A [3D wax enthalpy grid](../engines/impulse/compute/gpu/src/combustion/candle.rs) supplies a finite wick. Melting, liquid transport, runoff, wick erosion and surface recession change the available fuel. The [coupled burner](../apps/cinema/projects/morning/burner.rs) advances a 128³ gas grid at 192 Hz for the high-resolution study. The earlier burner uses 64³ at 96 Hz. Use the wax energy and runoff measurements and gas resolution comparison to assess the physical fields before evaluating smoke reconstruction or playback.

[Prism RT, section 7](Prism-RT-Architecture.md#7-simulation-and-cinema) describes how Cinema converts these states into camera samples. The final film shows the combined result.

## 10. Operation and verification

### Reproduce a headless run

From the workspace root, use a Rust toolchain supporting Edition 2024. The first two commands after changing directories exercise the CPU library without Prism. The final command requires a native wgpu adapter and includes the opt-in device tests. On Windows, if the linker cannot replace an executable in the default build directory, set `$env:CARGO_TARGET_DIR` to a separate writable build directory for the shell session.

```powershell
Set-Location engines/impulse
cargo test --release --locked
cargo run --release --locked --example mechanism
cargo test --release --locked --manifest-path compute/gpu/Cargo.toml -- --include-ignored --test-threads=1
```

The mechanism prints CSV rows for five seconds at 240 Hz. Look for the header `tick,x,z,candidates,contacts,impacts,sleeping`, impact events during the swing and a final tick of 1,200. To explore a single subsystem, run `cargo run --release --locked --example NAME` from `engines/impulse` with one of the following targets.

| Example | What to inspect |
|---|---|
| [broad_phase](../engines/impulse/benchmarks/broad_phase.rs) | Candidate generation and scaling under the benchmark layout |
| [poisson](../engines/impulse/benchmarks/poisson.rs) | CG, preconditioning cost and residuals for the cube problem |
| [liquids](../engines/impulse/examples/liquids.rs) | Dam and wave evolution, OBJ surfaces and replay |
| [solids](../engines/impulse/examples/solids) | Cloth, rods, soft bodies and finite-element deformation |
| [materials_lab](../engines/impulse/examples/materials_lab) | Constitutive laws and cohesive impact response |
| [multiphysics](../engines/impulse/examples/multiphysics) | Burner, cooling and a liquid-loaded sheet |
| [material_contact](../engines/impulse/examples/material_contact.rs) | Rigid, cloth and granular contact reactions |
| [phase_change](../engines/impulse/examples/phase_change) | Thermal history, particle state and crack export |

### Verification evidence

The CPU and GPU suites cover different invariants. The GPU tests explicitly compare selected device paths with the corresponding CPU implementations.

| Question | Evidence and acceptance signal |
|---|---|
| Does a rejected step leave consistent state? | [Scheduler tests](../engines/impulse/tests/scheduler.rs) and [rigid tests](../engines/impulse/tests/rigid.rs) cover rollback, collision budgets and accepted time |
| Does pressure projection preserve the intended boundary problem? | [Pressure tests](../engines/impulse/tests/pressure.rs) compare solver choices and mask changes. The integration study also measured a maximum relative volume error of 0.0476% across 12 extracted meshes |
| Do solids respond consistently to loads? | [FEM tests](../engines/impulse/tests/fem.rs) cover constant strain, rigid modes, cantilever refinement, energy derivatives and inversion rejection. The loaded Hex8 study records the fixture and assumptions |
| Do the coupled models conserve their tracked quantities? | [Surface tests](../engines/impulse/tests/surface.rs), [gas tests](../engines/impulse/tests/gas.rs) and [phase tests](../engines/impulse/tests/phase.rs) check reactions, thermal transport and phase histories. The phase study records a 432-point block retaining 6.75 kg |
| How closely does GPU execution match CPU references? | [Device tests](../engines/impulse/compute/gpu/tests), solver comparisons and coupling measurements compare bounded numerical errors. Parallel scatter order can change floating-point sums |
| Does spray return to the liquid pool? | The final 820-tick trials returned 1,243 of 1,243 withdrawn markers with FLIP and 941 of 941 with APIC. These counts measure ownership, independently of the photographed silhouette |

### Scope of the reference

The regression suites establish behavior on defined inputs. Engineering use also requires convergence under timestep and spatial refinement, calibrated material properties, verified boundary conditions and comparisons against measured quantities. Film approval includes reconstruction, lighting and playback, which can change the apparent motion of an otherwise identical simulation.

See the [workspace guide](../README.md) for the complete build and test commands.
