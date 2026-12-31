# Airflow in Impulse — Theory, Algorithms and Implementation

[Impulse architecture](../../Impulse-Architecture.md) · [CPU implementation](../../../engines/impulse/airflow/mod.rs) · [GPU solver](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) · [Candle example](../../../apps/cinema/projects/morning/tealight.rs)

Airflow describes how a source moves the surrounding gas. A client can sample the analytical velocity at a point or apply it to the refined GPU wake. The wake combines that input with momentum transported from previous steps, projects velocity against stationary obstacles and carries smoke through the resulting field.

**Reading paths**

- Start with [the physics of the puff](#1-why-does-the-smoke-curl-after-the-flame-goes-out) and [the jet model](#2-how-can-we-model-a-puff-of-air).
- Build the solver with [the GPU example](#3-attach-a-wall-and-advance-the-wake), [velocity transport](#4-how-does-the-simulation-move-a-velocity-field) and [pressure projection](#5-why-solve-for-pressure-after-moving-the-gas).
- Explore [LES](#6-what-does-large-eddy-simulation-actually-model), [adaptive grids](#how-can-a-moving-plume-get-finer-cells), [jet shedding](#how-does-a-jet-shed-a-vortex-ring), [transport diagnostics](#where-does-a-smoke-curl-disappear), [puff calibration](#how-can-we-move-the-upper-curl-without-changing-opacity), [sheet roll-up](#how-does-a-smoke-sheet-roll-up), [multiscale interaction](#how-can-a-smooth-roll-break-into-smaller-eddies), [plume entrainment](#how-does-a-vortex-acquire-visible-smoke), [intermittent smoke](#why-does-a-thin-smoke-sheet-appear-in-bursts), [two-way coupling](#how-does-fine-motion-change-the-whole-wake), [volume rendering](#7-how-does-a-moving-gas-become-a-pixel), [vortex particles](#how-can-a-particle-remember-rotation) and [the candle experiment](#8-candle-configuration), then run [the verification labs](#9-verification-and-exercises).

| Phase | Implemented capability | Main files |
|---|---|---|
| 40A | Superposition, ambient wind, finite gusts, point queries and GPU source upload | [source.rs](../../../engines/impulse/airflow/source.rs), [wake.rs](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) |
| 40B | Pulsed round jets, travel time, spreading, radial entrainment and swirling fans | [source.rs](../../../engines/impulse/airflow/source.rs), [airflow.wgsl](../../../engines/impulse/airflow/airflow.wgsl) |
| 40C | Static planes, spheres and vertical cylinders, fractional face openings, wall drag, pressure projection and tracer contact | [boundary.rs](../../../engines/impulse/airflow/boundary.rs), [wake.wgsl](../../../engines/impulse/gas/wake.wgsl), [mist.wgsl](../../../frameworks/athena/volume/mist.wgsl) |
| 40D | Staggered RK3 velocity transport, aperture-weighted multigrid and residual-controlled pressure projection | [V-cycle](../../../engines/impulse/compute/gpu/src/combustion/wake_pressure.rs), [stencil](../../../engines/impulse/gas/wake_pressure.wgsl) |
| 40E | Smagorinsky and WALE subgrid stresses, shared MAC fluxes and explicit viscosity limiting | [LES kernels](../../../engines/impulse/gas/wake_les.wgsl), [experiments](../../../engines/impulse/compute/gpu/src/combustion/wake/les_tests.rs) |
| 40F | Vortex transport, screened velocity recovery and massless tracers | [Particle kernels](../../../engines/impulse/gas/wake_vortex.wgsl), [GPU driver and tests](../../../engines/impulse/compute/gpu/src/combustion/wake/vortex.rs) |
| 40G | Moving refinement, flux matching and local divergence correction | [GPU kernels](../../../engines/impulse/gas/wake_refine.wgsl), [allocator and tests](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement.rs) |
| 40H | Composite wake pressure, subcycling, vortex rings and aerosol dispersion | [Coupling](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement/coupling.rs), [pressure kernels](../../../engines/impulse/gas/wake_coupled.wgsl) |
| 40I | Finite round inlets, shear-layer roll-up, vortex transport and radial exchange | [Inlet](../../../engines/impulse/airflow/inlet.rs), [GPU experiment](../../../engines/impulse/compute/gpu/src/combustion/wake/inlet_tests.rs) |
| 40J | Vortex tracking, marker cohorts, optical-depth maps and synchronized visibility | [Capture](../../../apps/cinema/projects/morning/tealight/transport.rs), [analysis](../../../apps/cinema/validation/tealight_transport.py) |
| 40K | Coupled return jet, pressure-driven release and frozen-velocity replay | [Calibration](../../../apps/cinema/projects/morning/tealight/calibration.rs), [replay](../../../frameworks/athena/volume/mist.rs), [scoring](../../../apps/cinema/validation/calibrate_tealight.py) |
| 40L | Moving shear layers, strain-dependent dispersion and paired replay | [Rolls](../../../apps/cinema/projects/morning/tealight/calibration.rs), [drift](../../../frameworks/athena/volume/mist.wgsl), [Lab K](#lab-k--separate-the-roll-from-particle-dispersion) |
| 40M | Multiscale vortex turning, spanwise bending and 3D diagnostics | [Wake kernel](../../../engines/impulse/gas/wake.wgsl), [field measurements](../../../apps/cinema/validation/tealight_breakdown.py), [Lab L](#lab-l--test-three-dimensional-breakdown) |
| 40N | Projected updraft, counter-rotating streamwise pair, aerosol transfer and visible layer counts | [wake.wgsl](../../../engines/impulse/gas/wake.wgsl), [transfer](../../../apps/cinema/validation/tealight_entrainment.py), [bands](../../../apps/cinema/validation/tealight_bands.py) |
| 40O | Intermittent release, curved sheet transport, concentration-limited condensation and band widths | [calibration](../../../apps/cinema/projects/morning/tealight/calibration.rs), [mist](../../../frameworks/athena/volume/mist.wgsl), [Lab N](#lab-n--separate-smoke-timing-from-sheet-thickness) |

## 1. Why does the smoke curl after the flame goes out?

Imagine blowing across a candle. The first visible thread of smoke bends toward the table, curls back on itself and then rises. Three things are changing at once. The puff carries momentum past the wick. The hot gas is buoyant. Cooling wax vapor condenses into droplets that scatter light. **The velocity field, droplet concentration and image brightness are three different quantities.** This distinction matters when judging a simulation by eye.

![A jet spreads and draws air into its shear layer above a candle.](blowing-jet.svg)

*Side view, schematic. Flow travels from right to left. The simulation uses a localized effective inlet near the candle. The illustration shows the spreading region, with no measurements of the person's mouth.*

This chapter follows the puff from a physical model through a numerical solver to a rendered pixel. You can run the CPU examples first. The pressure and transport experiments use a compute adapter.

### Which quantities do we solve for?

Computational fluid dynamics (CFD) replaces a continuum of moving gas with values on a finite grid and advances them in discrete time. In the Eulerian view, watch a fixed point above the wick and record the gas passing through it. In the Lagrangian view, follow a parcel along its trajectory. Impulse uses both views. The grid carries gas velocity and heat. Markers follow the flow and carry aerosol state.

| Symbol | Meaning | SI units |
|---|---|---|
| $\mathbf x,t$ | Position and time | m, s |
| $\mathbf u(\mathbf x,t)$ | Velocity at a position | m/s |
| $\rho,p$ | Mass density and pressure | kg/m³, Pa |
| $\nu$ | Kinematic viscosity | m²/s |
| $\mathbf f$ | Force per unit mass | m/s² |
| $c,T$ | Tracer concentration and temperature | kg/m³, K for a dimensional model |

Use consistent units. The candle stores normalized thermal variables and velocities in solver units per second. Substituting them directly into an SI formula can give a very convincing wrong answer.

### What are the underlying equations?

Start with conservation of mass. A positive outward mass flux decreases the mass inside a small box.

$$
\frac{\partial\rho}{\partial t}+\nabla\cdot(\rho\mathbf u)=0.
$$

With constant density, this becomes $\nabla\cdot\mathbf u=0$. In one cell, the sum of incoming volume fluxes must equal the sum of outgoing ones. Air can still accelerate, change direction and rotate.

For an incompressible Newtonian fluid of constant kinematic viscosity, momentum conservation gives the **Navier–Stokes equations**.

$$
\frac{\partial\mathbf u}{\partial t}
+(\mathbf u\cdot\nabla)\mathbf u
=-\frac{1}{\rho}\nabla p
+\nu\nabla^2\mathbf u
+\mathbf f,
\qquad \nabla\cdot\mathbf u=0.
$$

| Term | Physical question | Numerical interpretation |
|---|---|---|
| $\partial_t\mathbf u$ | How does the wind change at the wick? | Compare successive timesteps |
| $(\mathbf u\cdot\nabla)\mathbf u$ | What velocity does the moving fluid carry here? | Trace back to a departure point and sample the old velocity |
| $-\nabla p/\rho$ | How does the fluid turn around the cup? | Solve for a pressure correction consistent with available face area |
| $\nu\nabla^2\mathbf u$ | How does viscosity smooth shear? | A diffusion operator would exchange momentum between neighbors |
| $\mathbf f$ | What adds or removes momentum? | Couple the parent, imposed wind, buoyancy and walls |

The [SIGGRAPH fluid simulation notes by Bridson and Müller-Fischer](https://www.cs.ubc.ca/~rbridson/fluidsimulation/fluids_notes.pdf) develop the numerical connection between advection, staggered grids and pressure projection. Here the incompressible approximation describes the cooler wake. A reacting flame can change density and expand. The parent combustion model supplies thermal motion to the nested wake. This implementation does not solve compressible reacting flow or explicitly integrate a calibrated molecular viscosity in the wake.

### How does an external force become velocity?

For the candle, a useful accounting is

$$
\mathbf f = \mathbf f_{\rm wind}+\mathbf f_{\rm buoyancy}
+\mathbf f_{\rm wall}+\mathbf f_{\rm circulation}.
$$

For example, treating small temperature differences as a buoyancy force gives the Boussinesq approximation $\mathbf f_{\rm buoyancy}\approx g\beta(T-T_0)\,\hat{\mathbf z}$ with positive upward Z. This is a way to understand why warm air rises. The actual parent solver uses configured thermal and smoke lift. Applying it a second time on the wake grid would count the same input twice.

The wind model returns a target velocity $\mathbf u_d$. To introduce it over time, solve $d\mathbf u/dt=\lambda(\mathbf u_d-\mathbf u)$ with a constant target over one step.

$$
\mathbf u^{*}=e^{-\lambda\Delta t}\mathbf u_{\rm adv}
+(1-e^{-\lambda\Delta t})\mathbf u_d.
$$

This explains why increasing inlet speed and increasing the relaxation rate have different effects. The former changes the target. The latter changes how fast the gas forgets its previous motion.

### Why does the jet draw in surrounding air?

Fast core flow meets almost stationary ambient air. The velocity gradient creates a shear layer. Its rotation is measured by vorticity $\boldsymbol\omega=\nabla\times\mathbf u$. In an incompressible fluid with constant viscosity,

$$
\frac{D\boldsymbol\omega}{Dt}
=(\boldsymbol\omega\cdot\nabla)\mathbf u
+\nu\nabla^2\boldsymbol\omega+\nabla\times\mathbf f.
$$

The first term stretches and tilts vortex lines in three dimensions. Smoke carried around a rotating region traces a curved sheet. Where two sheets overlap along a camera ray, they can appear brighter even when neither contains more droplets per unit volume.

Two dimensionless quantities help interpret a shot. The Reynolds number $Re=UD/\nu$ compares inertial and viscous effects at an inlet speed $U$ and diameter $D$. The grid Courant number $\max_j |u_j|\Delta t/\Delta x_j$ estimates travel in cells per step. A large Reynolds number calls for attention to small-scale motions. A large Courant number can make trajectory integration inaccurate even with a stable semi-Lagrangian scheme.

**Try a calculation.** A velocity of 3.6 solver units/s at 192 ticks/s covers 0.01875 units per tick. With a horizontal cell width of $3.5/256$, that is about 1.37 cells. Doubling render samples reduces light transport noise. It does nothing to shorten this trajectory.

## 2. How can we model a puff of air?

### Sample a gust and jet

Use a right-handed frame with Z up. Supply time in seconds and use the same length unit for positions, radii, grid spacing and velocities. The example uses metres. The candle uses gas-domain units.

~~~rust
use athena_impulse::airflow::{Airflow, Emitter, Envelope, FlowField, Point, Source};

let mut air = Airflow::default();
air.add(Source::Gust {
    velocity: Point::new(0.0, 0.03, 0.0),
    envelope: Envelope::Steady,
});
air.add(Source::Jet(Emitter {
    center: Point::new(0.0, 0.0, 0.12),
    direction: Point::X,
    radius: 0.01,
    speed: 2.0,
    spread: 0.1,
    envelope: Envelope::Pulse {
        start: 0.0,
        duration: 0.5,
    },
}));

let velocity = air.velocity(Point::new(0.1, 0.0, 0.12), 0.325);
assert!((velocity.x - 1.0).abs() < 1e-5);
~~~

At 10 cm downstream the radius has doubled, so the centerline speed has halved. The signal takes 0.075 s to reach the sample. At 0.325 s the local pulse is at its peak. The ambient wind contributes independently along Y.

The CPU field accepts any number of built-in sources. A custom field can implement `FlowField` for CPU queries. The GPU implementation currently packs up to four built-in sources. Validate inputs before adding sources. The implementation asserts a unit direction, finite positions, positive radius and speed, nonnegative spread, and a positive pulse duration. A fan also needs a hub fraction in [0, 1).

### What controls jet speed and arrival time?

For a steady source the temporal gain is one. A pulse of duration $T$ starting at $t_0$ uses a raised cosine. Both ends have zero slope.

$$
a(t)=\tfrac12(1-\cos(2\pi\,\mathrm{clamp}((t-t_0)/T,0,1))).
$$

A gust multiplies its velocity by this gain everywhere. For a jet or fan with center $\mathbf c$ and unit axis $\mathbf e$, decompose $\mathbf x-\mathbf c$ into axial distance $s$ and radial offset $\mathbf r$.

$$
s=(\mathbf x-\mathbf c)\cdot\mathbf e,\qquad
\mathbf r=\mathbf x-\mathbf c-s\mathbf e.
$$

The outlet contributes zero upstream. Downstream, choose an initial radius $b_0$, speed $U_0$ and radial spreading slope $k$.

$$
b=b_0+ks,\qquad U_c=U_0 b_0/b,\qquad
\tau(s)=\int_0^s\frac{d\xi}{U_c(\xi)}
=\frac{s}{U_0}\left(1+\frac{ks}{2b_0}\right).
$$

The local reference speed is $U=U_c\,a(t-\tau)$. This delay is a centerline transport approximation. It prevents a short puff from appearing everywhere along the axis at once.

**Example.** Suppose $b_0=0.01$ m, $U_0=2$ m/s, $k=0.1$ and $s=0.10$ m. The radius doubles and the centerline speed falls to 1 m/s. The first signal takes 0.075 s to arrive. Estimating the delay from the outlet speed alone would give 0.05 s. The extra 25 ms comes from slowing along the path.

### Jet momentum and entrainment

Write $\boldsymbol\eta=\mathbf r/b$, $q=\boldsymbol\eta\cdot\boldsymbol\eta$ and $g=\exp(-q/2)$. The axial velocity is $U g$. For a steady jet the axial momentum flux through an infinite cross section is

$$
2\pi\rho\int_0^\infty (U_c g)^2 r\,dr
= \pi\rho U_c^2 b^2 = \pi\rho U_0^2 b_0^2.
$$

This identity motivates the centerline decay. The corresponding volume flux is $2\pi U_c b^2$, which grows with width. Continuity requires ambient air to enter the mixing region. Integrating $\partial_s u_s + r^{-1}\partial_r(r u_r)=0$ from the axis gives the radial term used below, before its far-field taper.

$$
\mathbf u= U\left[g\mathbf e
+ k\boldsymbol\eta\left(g-\frac{1-g}{q}\right)e^{-q/64}\right].
$$

Near the axis use $(1-g)/q\approx 1/2-q/8$ to avoid cancellation. The radial term points outward near the core and inward in the surrounding air. The taper limits the reach of the inward flow. Pulsing, clipping, tapering and finite grid resolution change the continuous steady-flow identity. The solver projects the combined velocity after these changes.

### Fan

The fan uses the same width, speed and travel time. With normalized radius $r'=|\boldsymbol\eta|$, hub fraction $h$ and signed swirl coefficient $\omega$, its velocity is

$$
U\,\mathrm{sat}((r'-h)/0.12)\,\mathrm{sat}((1-r')/0.12)
\left(\mathbf e+\omega\,\mathbf e\times\boldsymbol\eta\right).
$$

Here $\mathrm{sat}$ clamps to [0, 1]. The annulus models the hub and tip falloff. Reversing the sign of swirl reverses rotation. Blade geometry, pressure curves and motor dynamics are outside this model.

## 3. Attach a wall and advance the wake

The stationary geometry is a union of signed distance functions with positive distance in air. A plane's normal points into the fluid. Cylinders start at their base and extend along positive Z.

~~~rust
use athena_impulse::airflow::{Boundary, Obstacle, Point};
use impulse_fields::combustion::wake::Wake;

let wall = Boundary {
    solids: vec![Obstacle::Plane {
        point: Point::new(0.0, 0.0, 0.02),
        normal: Point::Z,
    }],
    thickness: 0.01,
    drag: 80.0,
};
let dt = 1.0 / 192.0;
let mut wake = Wake::new(device, [0.4, 0.2, 0.3], dt);
wake.configure(device, &air, &wall, 0.0);
wake.set_time(tick as f32 * dt);
let velocity = wake.advance(device, encoder, parent, tick == 0);
~~~

Here `device` and `encoder` belong to the application. The parent is the existing 128³ combustion buffer with two float4 rows per cell. The output is a GPU buffer with positive-face velocities and cell heat. Keep the wake across ticks. Configure it once before starting or resetting a simulation. Rebuilding geometry can reallocate all state buffers. In the [Athena volume bridge](../../../frameworks/athena/volume/mist.rs), `Mist::configure_airflow` performs setup and `Mist::advance` supplies time relative to the first marker tick.

### Grid and timestep

The default wake covers all X, the middle half of Y and the interval from 1/8 to 5/8 of the parent height. It has 256 × 80 × 112 cells. With parent extent $(L_x,L_y,L_z)$, spacing is $(L_x/256,L_y/160,L_z/224)$. A custom lower bound changes the layer count to $\lceil(5L_z/8-z_{\min})/\Delta z\rceil$. The upper face and spacing stay fixed. The supported range is 8 to 256 layers. Sampling outside the parent clamps to its edge.

1. Estimate curl and trace each velocity component from its own face with RK3. Apply the bounded forward and reverse update to heat.
2. Interpolate the parent on staggered faces. Evaluate each configured source at the appropriate X, Y or Z face center. Add its matching component to the parent driving velocity.
3. Relax the transported wake toward that target. Interior retention is $\exp(-\lambda\Delta t)$, with $\lambda$ varying from 24 to 11 per second in strong rotation. A boundary taper reduces retention near the patch edges. The first tick initializes directly from the target.
4. Apply local circulation controls and wall drag. When LES is enabled, evaluate subgrid stress and take one explicit step.
5. If vortex particles are enabled, transport their spin and add the curl correction.
6. For the coupled wake, take two fine transport substeps, smooth the fine pressure and return area-averaged fluxes.
7. Build the weighted flux imbalance, solve for pressure impulse and update faces. In coupled mode, return the pressure correction to the fine field. Advance passive dye on the projected parent and aerosol on the finest available field. The older one-way mode refines only after projection. Preserve the gas timestep when increasing render samples.

The analytical field is a distributed velocity target. The refined patch receives momentum from both this target and the parent simulation. A source should only be configured at the scale where its additional contribution is intended.

## 4. How does the simulation move a velocity field?

Suppose a thin filament rolls across the frame. A grid may preserve the average smoke position while erasing the filament itself. Two sources of error are worth separating. A poor departure point transports the filament to the wrong place. A poor interpolant spreads it over too many cells.

![Pressure at centers, velocity on faces and partial openings on a cut cell.](staggered-grid.svg)

On a marker-and-cell (MAC) grid the X velocity lives half a cell to the right of the center. The Y and Z components have their own offsets. A velocity vector at an arbitrary point requires three interpolations at three shifted coordinates. See `velocity_at` and `transport_face` in the [wake shader](../../../engines/impulse/gas/wake.wgsl).

### Follow the fluid backward

To update a face at $\mathbf x$, ask where the fluid now on that face was one tick ago. Freeze the old velocity field for the trace and use a third-order Runge–Kutta approximation. Here $h$ is the timestep, with coordinates in physical length units.

$$
\begin{aligned}
\mathbf k_1&=\mathbf u^n(\mathbf x),\\
\mathbf k_2&=\mathbf u^n(\mathbf x-h\mathbf k_1/2),\\
\mathbf k_3&=\mathbf u^n(\mathbf x+h(\mathbf k_1-2\mathbf k_2)),\\
\mathbf x_d&=\mathbf x-h(\mathbf k_1+4\mathbf k_2+\mathbf k_3)/6.
\end{aligned}
$$

The shader divides each displacement by its grid spacing and subtracts the component's face offset before sampling. It evaluates a tensor product of cubic Catmull–Rom weights. In one dimension, for a fractional coordinate $t$ between samples $i$ and $i+1$,

$$
\begin{aligned}
w_{-1}&=(-t+2t^2-t^3)/2, & w_0&=(2-5t^2+3t^3)/2,\\
w_1&=(t+4t^2-3t^3)/2, & w_2&=(-t^2+t^3)/2.
\end{aligned}
$$

Multiplying the weights along three axes gives a 4 × 4 × 4 stencil. At $t=1/2$, the weights are $(-1,9,9,-1)/16$. The negative lobes preserve detail but can introduce overshoot. For that reason, clamp each component to the range of the central eight donors. Use linear interpolation if the full stencil leaves the grid or a central donor face is partially blocked. Closed destination faces get zero normal velocity. Heat retains the bounded forward and reverse MacCormack update.

**What accuracy should you expect?** RK3 describes the characteristic trace in a frozen field. It does not imply third-order accuracy of the full nonlinear simulation. Limiting, linear fallback, splitting errors, pressure tolerance and input resolution all matter. This is a semi-Lagrangian update on face values. It has no exact global momentum conservation guarantee.

## 5. Why solve for pressure after moving the gas?

Extrapolating wind and buoyancy separately can make two neighboring cells send more air into a third than it can release. Let $\mathbf u^*$ be the provisional velocity, $D$ the discrete divergence and $G$ the discrete gradient. Choose a pressure impulse $\phi$ so that

$$
\mathbf u^{n+1}=\mathbf u^*-G\phi,\qquad
D\mathbf u^{n+1}=0,\qquad
\underbrace{-DG}_{A}\phi=\underbrace{-D\mathbf u^*}_{b}.
$$

Use the same face areas on both sides. If the matrix uses a fully open face where transport used a half-open one, even an exact linear solve will correct the wrong flux. This is why the geometric model and the solver share their face data.

### How do partial openings change the equations?

The boundary rasterizer samples each positive face on a 4 × 4 lattice. A sample counts as open when its signed distance to every solid is positive. The aperture $a_f$ is the fraction of open samples. A signed distance farther than the cell half-diagonal from zero permits a fast interior or exterior classification. Adjacent cells share each aperture.

Within a wall layer of thickness $\ell$, attenuate the provisional velocity by

$$
D=\exp[-\Delta t\,\gamma\,(1-\mathrm{clamp}(d/\ell,0,1))^2].
$$

Here $d$ is the signed distance at the owning cell center and $\gamma$ is drag in inverse seconds. Zero thickness disables drag. Blocked faces always have zero normal velocity. This is an empirical near-wall damping model. It damps all components and does not resolve a viscous no-slip boundary layer.

For stationary walls the pressure equation can be integrated over the open part of the cell. The common fluid volume factor cancels when equating net flux to zero. Use aperture exactly once in each face flux. Let $u^*$ denote the provisional velocity and $\phi=\Delta t\,p/\rho$ the pressure impulse. For each coordinate direction $j$ compute

$$
d_i=\sum_j \frac{a_{j+}u^*_{j+}-a_{j-}u^*_{j-}}{\Delta x_j}.
$$

Set $w_{j\pm}=a_{j\pm}/\Delta x_j^2$. One Jacobi candidate and the relaxed update are

$$
\hat\phi_i=\frac{\sum_{n}w_{in}\phi_n-d_i}{\sum_n w_{in}},
\qquad
\phi_i^{k+1}=0.28\phi_i^k+0.72\hat\phi_i.
$$

The wake imposes zero pressure impulse on the outside layer and zero normal flow on blocked faces. For the sign convention above, $d_i$ is the provisional divergence. The right-hand side for preconditioned conjugate gradients (PCG) is $b_i=-d_i$. The weighted Jacobi expression now serves as a smoother inside the multigrid cycle. The implementation handles fully disconnected rows with a zero correction. It uses approximate cut-face areas with no small-cell merging or separate volume-fraction scalar update.

### Worked example with two cells

Give each cell an opening of conductance 1 to the exterior. A half-open shared face has conductance 0.5 in unit spacing. Suppose the provisional flux imbalances are $+1$ and $-1$. The common face contributes equal diagonal terms and equal negative off-diagonal terms.

$$
\begin{bmatrix}1.5&-0.5\\-0.5&1.5\end{bmatrix}
\begin{bmatrix}\phi_1\\\phi_2\end{bmatrix}
=\begin{bmatrix}-1\\1\end{bmatrix},\qquad
\phi=\begin{bmatrix}-0.5\\0.5\end{bmatrix}.
$$

Check the first row by hand. The exterior contributes $-0.5$ and the shared face contributes $0.5(-0.5-0.5)=-0.5$. Closing the shared face removes both off-diagonal terms and its contribution to each diagonal. No correction should push air across that wall.

### Why combine multigrid and conjugate gradients?

A local relaxation step compares a cell with its immediate neighbors. It quickly reduces alternating high-frequency errors. A slowly varying pressure error can look nearly identical in neighboring cells and survive many sweeps. On a coarser grid the same physical error spans fewer cells, making it easier to correct.

The [geometric hierarchy](../../../engines/impulse/compute/gpu/src/combustion/wake_pressure.rs) stores each positive-face conductance once, plus the sum of connections to fixed exterior pressure. A fine-grid edge has weight $a_f/\Delta x_j^2$. The energy identity

$$
\mathbf v^T A\mathbf v=\sum_{(i,j)} w_{ij}(v_i-v_j)^2+\sum_i w_{i,\rm ext} v_i^2
$$

explains why all weights must be nonnegative. The matrix is positive definite on fluid components connected to a pressure boundary. A sealed component has a constant-pressure nullspace. A compatible flux balance is required there. The current solver does not explicitly pin every disconnected pocket.

The prolongation $P$ copies one correction into each 2 × 2 × 2 aggregate. The transpose $P^T$ sums the fine residuals. Internal edges cancel in $A_c=P^T A P$. Only conductances leaving each aggregate and those to the exterior survive. An odd last layer forms a smaller aggregate. This construction keeps the actual aperture weights in the hierarchy. Coarse aggregation can approximate thin features poorly, while the fine operator continues to enforce each blocked face.

A [GPU V-cycle](../../../engines/impulse/gas/wake_pressure.wgsl) performs the following steps.

1. Start the correction at zero and apply two weighted Jacobi sweeps with weight 0.72.
2. Compute $r=b-Ax$ and sum it into the next level.
3. Recursively solve the coarse correction. At 128 cells or fewer use twelve smoothing sweeps.
4. Prolong and add the correction, then apply two more smoothing sweeps.

The candle hierarchy runs from 256 × 80 × 183 through 128 × 40 × 92, 64 × 20 × 46, 32 × 10 × 23, 16 × 5 × 12 and 8 × 3 × 6 to 4 × 2 × 3.

### A complete pressure iteration

The [GPU PCG solver](../../../engines/impulse/compute/gpu/src/pcg.rs) starts from the previous pressure impulse, or zero on reset. For the first direction compute $r=b-Ax$, $z=M^{-1}r$ with one V-cycle and $p=z$. Each iteration computes

$$
\alpha=\frac{r^Tz}{p^TAp},\quad x'=x+\alpha p,\quad r'=r-\alpha Ap,
\quad z'=M^{-1}r',\quad
p'=z'+\frac{r'^Tz'}{r^Tz}p.
$$

For a consistent flux operator the residual measures the remaining flux imbalance, up to sign and rounding. The default criterion is

$$
\|r\|_2\leq\max(0.025\|b\|_2,10^{-5}).
$$

The wake budgets twelve PCG iterations per tick. The GPU masks solution updates after convergence or numerical breakdown, but the command buffer retains the fixed dispatch budget. It recomputes the true residual at the end. Inspect `Wake::pressure_report` after queue submission to distinguish convergence, breakdown and an exhausted budget. The report reads GPU data back, so keep it out of a timed render loop. Set `PressureSettings` through `Wake::set_pressure_settings` for a controlled experiment. The GPU hierarchy belongs to the refined wake. Other Impulse pressure solvers have their own settings.

### Tracer contact

The [mist integrator](../../../frameworks/athena/volume/mist.wgsl) checks the segment from each marker center to its midpoint-velocity prediction. It advances by at most the nearest signed distance, capped at eight iterations. A near-contact marker stops for that step. This protects against tunneling through a thin wick. The rule does not model deposition, sliding friction, or clipping every optical kernel against the solid.

## 6. What does large eddy simulation actually model?

**Where do the small swirls go?** The refined wake resolves large, unsteady structures. Phase 40E adds a choice of two algebraic closures for the scales lost at grid resolution. This section derives them, traces their GPU implementation and shows how to measure their effects independently of the renderer.

### Start with a paradox

Look at two equal streams in one grid cell. One moves at $+2$ m/s and one at $-2$ m/s. Their average velocity is zero, but their average squared velocity is $4$ m²/s². If the solver retains only the mean, how can it know the original momentum flux?

This is the closure problem. Let an overbar denote a spatial filter of characteristic width $\Delta$. For incompressible flow, write advection in conservative form $\partial_j(u_i u_j)$. Filtering gives an average of a product. Replacing it with the product of averages leaves an unknown stress.

$$
\tau_{ij}=\overline{u_i u_j}-\bar u_i\bar u_j.
$$

For a filter commuting with derivatives and constant viscosity, the filtered equations are

$$
\frac{\partial\bar u_i}{\partial t}
+\partial_j(\bar u_i\bar u_j)
=-\frac{1}{\rho}\partial_i\bar p
+\nu\partial_{jj}\bar u_i
-\partial_j\tau_{ij}+\bar f_i,\qquad
\partial_i\bar u_i=0.
$$

Repeated indices are summed. Here $\tau$ is a kinematic stress with units of velocity squared. Its isotropic part can be included in the pressure. Its remaining part changes momentum transfer between resolved and unresolved scales. See [Large Eddy Simulation Using an Unstructured Mesh Based Finite-Volume Solver, section II](https://courses.washington.edu/mengr544/handouts-08/AIAA-2004-kim.pdf#page=2) for the filtered equations and stress models.

| Approach | What is computed | What gets modeled |
|---|---|---|
| Direct numerical simulation (DNS) | Unsteady motion down to the dissipative scales | No turbulence closure if the physical scales are resolved |
| Reynolds-averaged equations (RANS) | Mean flow | Correlations of the fluctuations around that mean |
| Large eddy simulation (LES) | Time-dependent structures above the filter scale | Stress from scales removed by the spatial filter |

For a candle, the shape and timing of the larger rolls matter on screen. LES offers a route to resolving those structures while accounting for energy transferred to smaller scales. The filter does not prescribe a particular curl or guarantee a match to a recording.

### From strain to a subgrid viscosity

The simplest option in the wake solver is the Smagorinsky closure. Define resolved strain and its magnitude by

$$
S_{ij}=\frac12(\partial_j\bar u_i+\partial_i\bar u_j),\qquad
|S|=\sqrt{2S_{ij}S_{ij}}.
$$

For a rectangular grid a common choice of filter length is $\Delta=(\Delta x\Delta y\Delta z)^{1/3}$. Model the deviatoric stress by

$$
\nu_t=(C_s\Delta)^2|S|,\qquad
\tau_{ij}-\tfrac13\tau_{kk}\delta_{ij}=-2\nu_t S_{ij}.
$$

For example, take $C_s=0.16$, $\Delta=0.002$ m and $|S|=100\,\mathrm{s}^{-1}$. The resulting $\nu_t$ is $1.024\times10^{-5}$ m²/s. These values illustrate the units. They are not fitted candle coefficients. Halve the grid spacing while holding strain fixed and the modeled viscosity falls to one quarter.

The corresponding energy transfer $\Pi=-\tau_{ij}S_{ij}=2\nu_t S_{ij}S_{ij}$ is nonnegative for incompressible flow with nonnegative $\nu_t$. This model removes kinetic energy from resolved scales. When viscosity varies in space, discretize the divergence of the stress, $\partial_j(2\nu_t S_{ij})$. Multiplying a Laplacian by the local viscosity omits the viscosity gradients.

### Why use WALE near the cup?

Imagine sliding one layer of air past another. A velocity gradient exists even if the flow is perfectly laminar. Smagorinsky assigns positive eddy viscosity to that shear. This can erase thin structures before they reach the camera. The wall-adapting local eddy-viscosity (WALE) model responds to a different combination of gradients. It needs no input distance to the wick or the cup.

Let $G_{ij}=\partial_j\bar u_i$. Form the **matrix product** $G^2=GG$. Remove the trace from its symmetric part to obtain $D$. In this section $D$ is a tensor, distinct from the divergence operator in the pressure chapter. Write $A:B=\sum_{ij}A_{ij}B_{ij}$.

$$
D=\frac{G^2+(G^2)^T}{2}-\frac{\operatorname{tr}(G^2)}{3}I,
\qquad a=S:S,\qquad b=D:D.
$$

The [WALE model described by Nicoud](https://imag.umontpellier.fr/~nicoud/PDF/notes_Nicoud_1and2.pdf#page=12) gives

$$
\nu_t=(C_w\Delta)^2
\frac{b^{3/2}}{a^{5/2}+b^{5/4}}.
$$

If both invariants vanish, use zero. Check the units. $a$ has units of inverse seconds squared and $b$ of inverse seconds to the fourth power. The fraction has units of inverse seconds. Multiplication by a squared length gives kinematic viscosity.

**Work through three flows.**

| Velocity field | Consequence | What the test should find |
|---|---|---|
| Uniform translation | $G=0$ | Both viscosities vanish |
| Simple shear $\mathbf u=(2y,0,0)$ | $G$ has just one nonzero entry, so $G^2=0$ | WALE vanishes. Smagorinsky gives $2(C_s\Delta)^2$ |
| Rigid rotation $\mathbf u=(-y,x,0)$ | $S=0$ but $D$ can be nonzero | WALE viscosity can be positive. The stress $2\nu_t S$ still vanishes |

For a fourth example, consider planar extension $\mathbf u=(x,-y,0)$. Then $G^2=\operatorname{diag}(1,1,0)$, $D=\operatorname{diag}(1/3,1/3,-2/3)$, $a=2$ and $b=2/3$. Try substituting these in the formula. The [GPU test](../../../engines/impulse/compute/gpu/src/combustion/wake/les_tests.rs) checks the result on a grid with unequal spacings.

### How does a tensor become a GPU update?

The [two LES kernels](../../../engines/impulse/gas/wake_les.wgsl) operate on the provisional velocity after transport, coupling, circulation and wall drag. When enabled, the particle correction follows the stress step. The first computes one cell viscosity and three normal stresses. The second computes shared shear stresses and applies the divergence. The [Rust driver](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) reuses the old curl and predictor buffers, then passes the updated velocities to both the pressure right-hand side and the projection.

1. At each center, difference opposing MAC faces for $G_{ii}$. For cross derivatives, first average opposite faces to the center and then use centered differences. The grid clamps exterior samples.
2. Compute $\Delta=(h_xh_yh_z)^{1/3}$ and the selected viscosity. Use the full cell widths even near cuts. Store normal stress $2\nu_t G_{ii}$ times the smaller of the two opposing apertures.
3. At each edge average the four neighboring viscosities. Evaluate the two cross derivatives **at that edge** and use the smallest of the four face apertures as a shared weight $q$.
4. Difference the resulting fluxes across each face control volume. Add the velocity correction once, keep heat unchanged, zero closed faces and project.

![A top view showing the four cells that share a single xy shear stress.](subgrid-stress.svg)

For the pictured edge, the discrete shear stress is

$$
F_{xy}=q\,\frac{\nu_1+\nu_2+\nu_3+\nu_4}{4}
\left(\frac{u_+-u_-}{h_y}+\frac{v_+-v_-}{h_x}\right).
$$

The lower and upper $u$ faces receive opposite increments of magnitude $\Delta t\,|F_{xy}|/h_y$. The left and right $v$ faces receive opposite increments with $h_x$ in the denominator. Summing over all faces cancels each internal exchange. Taking the inner product with velocity yields a negative multiple of the squared sum of slopes. This is why a nonnegative coefficient dissipates resolved energy while preserving the summed face velocities. At a closed face the shared weight becomes zero. No subgrid flux leaves the outer grid.

The paired update conserves momentum for equal face masses. The minimum aperture is a conservative coupling heuristic for stationary cuts. Exact cut-volume masses, resolved viscous wall layers, dynamic coefficients, subgrid heat diffusion and feedback into the parent flame remain outside this model. A positive viscosity cannot return energy from unresolved scales. Vorticity confinement remains a separate, adjustable source of energy.

### Why cap the viscosity?

Forward Euler can overshoot even when the continuous stress dissipates energy. Freeze the coefficients for one explicit step. The dissipative operator has a quadratic form bounded by twice the maximum viscosity times the sum of squared directional differences. Each first difference has norm at most $2/h_j$. A sufficient bound for this equal-mass discretization is therefore $\Delta t\,\nu_{\max}\sum_j h_j^{-2}\le 1/4$. The implementation uses a margin.

$$
\nu_{\rm used}=\min\left(\nu_t,\frac{0.20}{\Delta t\,(h_x^{-2}+h_y^{-2}+h_z^{-2})}\right).
$$

Frequent clipping changes the effective closure. Reduce the gas timestep and repeat the experiment if this happens. The bound only controls this explicit stress update. It says nothing about forcing, confinement or pressure error.

### How can I select the model?

A new `Wake` starts with `Turbulence::Off`. Choose a model before stepping. A reset initializes from the parent with zero elapsed time. The first positive timestep then applies the selected closure.

```rust
use impulse_fields::combustion::wake::Turbulence;

wake.set_turbulence(Turbulence::Wale { cw: 0.5 });
wake.set_confinement(0.0);
```

For a controlled comparison, change only the model to `Turbulence::Smagorinsky { cs: 0.16 }` or `Turbulence::Off`. Restore `set_confinement(1.0)` for the ordinary wake. These coefficients are experimental settings. They have not been inferred from camera footage.

The [tea-light example](../../../apps/cinema/projects/morning/tealight.rs) defaults to WALE. The 40I inlet disables wake confinement. The historical analytic jet retains it. Use these PowerShell commands from the repository root to render the same time with all three choices. To reproduce the original 40E setup, select grid-only operation and unit aerosol yield as described in section 8 before running the loop. Each run starts its own simulation. The renderer needs a supported RT device.

```powershell
cargo build --locked --release -p athena-cinema --features rt --bin cinema
$previous = $env:ATHENA_TEA_LES
foreach ($model in "off", "smagorinsky", "wale") {
    $env:ATHENA_TEA_LES = $model
    target/release/cinema.exe study tealight 85..86 768 1536 "target/tea/$model" halton 120 3.2 auto
}
$env:ATHENA_TEA_LES = $previous
```


### How can a particle remember rotation?

A thin curl of smoke may span just a few cells. As the flow crosses the grid, repeated interpolation can weaken the curl. An eddy viscosity can remove excess kinetic energy. A separate question is how to transport rotation that is already present.

**Phase 40F uses a hybrid vortex-in-cell method.** The grid handles forces, walls, turbulent stress and pressure. Moving samples carry a second estimate of the local vorticity. Their disagreement with the grid drives a velocity correction. For background, [Selle, Rasmussen and Fedkiw](https://graphics.stanford.edu/papers/vortex_particle-sig05/vortex_particle.pdf) describe hybrid vortex particles in graphics. The screened residual solve below is specific to Impulse.

![Transport of spin, weighted deposition of the residual and velocity recovery.](vortex-transfer.svg)

There are three separate kinds of particles in this lesson.

| Sample | Carries | Can change gas velocity? | Can scatter light? |
|---|---|---|---|
| Vortex particle | Position and a vorticity vector | Yes, through a velocity correction | No |
| Passive tracer | Position and release time | No | No |
| Mist marker | Aerosol mass, heat, condensed fraction and shape | No | Yes, after optical reconstruction |

### Step 1 · Relate circulation to a moving sample

Draw an oriented loop $C$ around a small vortex tube. Stokes' theorem relates the velocity along the loop to the spin through a spanning surface $A$.

$$
\Gamma=\oint_C \mathbf u\cdot d\mathbf l
=\int_A \boldsymbol\omega\cdot\mathbf n\,dA,\qquad
\boldsymbol\omega=\nabla\times\mathbf u.
$$

For a material loop in smooth, inviscid, constant-density flow with conservative body forces, Kelvin's theorem conserves $\Gamma$. Consider a straight tube with approximately uniform spin parallel to its axis. Double its length at fixed volume. Its cross section halves, so the axial vorticity must double to maintain circulation. This explains why simply keeping a particle's vector length fixed can be wrong.

For a material parcel with fixed volume $V_p$, the integrated vorticity is $V_p\boldsymbol\omega_p$. This vector has units of length cubed per second. Circulation has units of area per second. To get circulation through a cross section you also need the area and orientation. Impulse stores $\boldsymbol\omega_p$ directly and uses equal sample volumes.

### Step 2 · Transport, tilt and stretch

The [particle kernels](../../../engines/impulse/gas/wake_vortex.wgsl) track position and spin under the inviscid transport and deformation terms of the vorticity equation in section 1.

$$
\dot{\mathbf x}_p=\mathbf u(\mathbf x_p),\qquad
\dot{\boldsymbol\omega}_p=G(\mathbf x_p)\boldsymbol\omega_p,\qquad
G_{ij}=\frac{\partial u_i}{\partial x_j}.
$$

A midpoint trace uses the previous projected MAC velocity at the starting point and at the predicted midpoint. The shader stores positions in fine-cell coordinates, so each displacement component is divided by its own cell width. It estimates $G$ at the nearest midpoint cell by differencing centered velocities.

Freeze that gradient over one step and approximate the matrix exponential through second order.

$$
\boldsymbol\omega^\star=\boldsymbol\omega^n+
sG\left(\boldsymbol\omega^n+\frac{s}{2}G\boldsymbol\omega^n\right),
\qquad s=\min(\Delta t,0.25/\|G\|_F).
$$

For a zero gradient use the full timestep. The cap applies to stretching only. It sacrifices accuracy during rapid deformation. Translation still advances the full time. Both segments of the midpoint trajectory are sampled at intervals of at most half a cell along the largest component. A sample outside the supported region, adjacent to a completely blocked face or requiring more than 32 checks per segment retires the particle. It can reseed on the next tick. These aperture checks approximate wall contact.

**Example.** Let $\mathbf u=(x,2x-y,0)$, $\boldsymbol\omega=(2,0,-1)$ and $\Delta t=1/16$. Then $G\boldsymbol\omega=(2,4,0)$ and $G^2\boldsymbol\omega=(2,0,0)$. The new vector is $(2.12890625,0.25,-1)$. Its X component grew and its axis tilted toward Y. The automated affine test checks all three components.

### Step 3 · Transfer the difference without counting rotation twice

After advection, forcing and optional LES, call the provisional velocity $\mathbf u^*$. Compute its curl at cell centers. Interpolate this curl to each new particle position and subtract it from the transported estimate.

$$
\mathbf r_p=\boldsymbol\omega^\star_p-
I_h(\nabla\times\mathbf u^*)(\mathbf x_p^{n+1}).
$$

Limit the length of the difference to 128 inverse seconds. Carry forward the grid value plus $e^{-\lambda\Delta t}\mathbf r_p$. With $\lambda=12$ per second, an isolated disagreement halves in about 58 ms. The relaxation lets forcing and turbulent stress enter the particle history. It also limits the time a spurious estimate can persist.

The [Rust driver](../../../engines/impulse/compute/gpu/src/combustion/wake/vortex.rs) allocates one slot per 2 × 2 × 2 block. For the candle the transfer grid has 128 × 40 × 92 cells and 471,040 slots. Each available particle starts at its block center with a nearby grid curl. Slots move freely until retired. The number of active samples varies.

Each sample deposits its residual onto the eight neighboring transfer nodes with trilinear weights. For fractional position $(f_x,f_y,f_z)$, the lower corner gets $(1-f_x)(1-f_y)(1-f_z)$. All eight weights sum to one. At the block center of the interpolation stencil, the weights are all $1/8$.

**Why use cumulative rounding?** Independent rounding of eight small contributions can destroy their total. For a scaled component $R$ and cumulative weight $W_k$, deposit

$$
d_k=\operatorname{round}(R W_k)-\operatorname{round}(R W_{k-1}).
$$

Start at zero and end at one. The sum telescopes to $\operatorname{round}(R)$. Signed integer atomics accumulate spin at 16 counts per inverse second and weight at 2,048 counts per particle. Even the largest supported grid has at most 655,360 slots, so a full pileup at 2,048 counts per slot fits in a signed 32-bit integer.

Divide the deposited residual by the larger of one and the accumulated sample weight. This avoids amplifying sparse noise and limits dense clusters. Exact conservation of the **quantized sum during transfer** does not imply conservation of circulation after normalization, relaxation, clipping, wall loss or pressure correction.

### Step 4 · Turn a spin difference into velocity

For incompressible velocity, taking a second curl gives $\nabla\times\boldsymbol\omega=-\nabla^2\mathbf u$. Recovering velocity from vorticity usually involves an inverse Laplacian. Here the parent and wake already carry the large-scale motion. A screened vector potential limits the influence of a local residual $\mathbf r_h$.

$$
(\ell^{-2}I-\nabla^2)\mathbf A=\mathbf r_h,\qquad
\delta\mathbf u=(1-e^{-\beta\Delta t})\,\nabla\times\mathbf A.
$$

For a divergence-free Fourier mode with wave number $k$, the recovered curl before the time blend has gain $k^2/(k^2+\ell^{-2})$. Long wavelengths receive less correction. This is a local, approximate recovery. The coarse grid and interpolation limit the shortest wavelengths as well.

The default $\ell$ is 2.5 times the geometric mean fine-cell width. The rate $\beta=22$ per second returns about 10.8% of the computed correction each tick at 192 Hz. Eight Jacobi sweeps start from zero on the coarse grid with zero outer potential. The solver interpolates the potential to fine corners, masks solid corners, averages along edges and takes the oriented circulation around each MAC face. Opposite edge contributions cancel in the interior divergence. The final cut-face pressure projection also accounts for apertures and closed faces.

The screened solve has a fixed iteration budget. It does not enforce a residual tolerance or solve a separate boundary-value problem on each disconnected fluid region. Check thin obstacles and resolution sensitivity before using the scheme for quantitative wall-flow predictions.

### How do I run the particle experiment?

The generic wake defaults to grid-only operation. Set up particles and optional tracers before the first reset. Each tracer row holds three domain coordinates and a release time in seconds relative to the wake clock.

```rust
use impulse_fields::combustion::wake::VortexSettings;

wake.set_vortex_particles(device, Some(VortexSettings::default()));
wake.set_tracers(device, &[[3.03, 0.8, 0.588, 1.0 / 3.0]]);
```

Read `wake.tracers(device, queue)` after submission only for diagnostics. Each returned row has a position and a status of zero before release, one during transport and minus one after retirement. A tracer follows the final projected velocity. It has no vent slip, condensation, mass or light response. Pass an empty slice to disable the diagnostic. Use `wake.set_vortex_particles(device, None)` to disable feedback and transport together.

### How can a moving plume get finer cells?

Imagine keeping the same view while doubling the number of samples along each axis of the wake. A uniform 256 × 80 × 183 grid would grow from 3,747,840 cells to 29,982,720. Most of the room would receive the same attention as the thin sheet above the wick.

**Adaptive mesh refinement (AMR)** puts small Eulerian cells only where the flow needs them. The grid addresses stay fixed in space. The set of active addresses changes as the smoke moves. This differs from the particles in section 6, which move with their material.

![A curling smoke sheet crosses adaptive cells. A close-up shows one coarse face split into four smaller faces with the same total flux.](adaptive-grid.svg)

The [Phase 40G solver](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement.rs) adds one sparse 2:1 level on top of the fixed MAC wake. Each selected block covers 4 × 4 × 4 parent cells. The GPU assigns a slot with 8 × 8 × 8 fine cells. It stores a fine velocity and heat field across timesteps. These samples drive the mist trajectories and cooling. The parent wake still performs its own pressure projection, LES and vortex update. The optical grid remains 320 × 64 × 192.

#### 1. Where should we refine?

The [marker measurement](../../../frameworks/athena/volume/mist.wgsl) bins the previous tick's live aerosol into parent cells. A marker with relative optical mass $m$, liquid fraction $l$ and age $a$ in seconds contributes

$$
n_p=\min(2048,\operatorname{round}(2^{36}m\,l\,e^{-0.51a})).
$$

The counts $C_i=\sum n_p$ are a quantized indicator of local concentration on this equal-volume grid. A single marker can contribute to only one cell. The cap keeps the unsigned sum in range even with all $2^{20}$ slots occupied. The actual marker mass and the optical splat remain independent of these counts.

For each parent index $i$ and each axis $j$, consider three values $C_{i-e_j},C_i,C_{i+e_j}$. Take the largest minus the smallest. The block score $J$ is the maximum of these differences over all its cells and axes. This detects a thin sheet even when both neighbors have identical low values. It measures a **jump in count units**. Rescale the threshold if the base cell volume or marker normalization changes.

The other score is a peak rotation indicator $\Omega$. For example, take the forward difference of the Y velocity along X and subtract the forward difference of the X velocity along Y. This estimates the Z curl component on a MAC edge. The three edge components occupy different locations. Their combined norm is a tagging estimate. The solver uses its regular staggered operators for the physical update.

| Priority | Selection rule for a newly active block | Reason |
|---:|---|---|
| 1 | Block intersects the focus sphere of radius 0.105 gas units centered 0.075 above the wick tip | Capture the source before the first mist appears |
| 2 | $J\ge192$ | Follow steep concentration changes |
| 3 | $J\ge48$ | Keep fainter folds |
| 4 | $\Omega\ge120$ inverse seconds | Resolve fast rotation away from visible aerosol |

Each block gets only its highest priority. A previously active block uses 65% of the entry thresholds. For example, a block at $J=50$ enters, stays active at $J=36$ and drops the concentration tag at $J=30$. This is hysteresis. It reduces repeated allocation near a threshold. A rank can still lose its slot under budget pressure.

The [GPU allocator](../../../engines/impulse/gas/wake_refine.wgsl) scans four counters per workgroup, then adds the preceding groups and all higher priority totals. Equal priorities follow block index order. This makes the result reproducible without a CPU sort. A map stores one-based slots with zero for an unrefined block. The old map remains available for backtracing even if a surviving block receives a different slot.

#### 2. How can one face become four without leaking gas?

A coarse face of area $A$ with normal velocity $U$ carries volume flux $AU$. Its four children each cover $A/4$. To conserve flux, require

$$
\frac{A}{4}\sum_{m=1}^{4}u_m=AU.
$$

For a shared, fully open refined face, estimate limited slopes in both transverse directions. The minmod operation selects the smaller magnitude of two one-sided differences if their signs agree, and zero otherwise. Each subface lies a quarter of a parent width from center along each transverse axis. Use

$$
u_{s,t}=U+\tfrac14(s\,d_1+t\,d_2),\qquad s,t\in\{-1,+1\}.
$$

The offsets cancel. With $U=1$, $d_1=0.4$ and $d_2=0.8$, the four velocities are 0.7, 0.9, 1.1 and 1.3. Their average is exactly one. At a coarse neighbor use four copies of $U$. At a cut or exterior cell the fine row is marked invalid and consumers fall back to the parent. Parent cut-face apertures remain authoritative.

The average of the eight fine heat samples must also recover the parent heat $T$. Let $q_k$ be nonnegative tentative samples. When the sum is positive use $T_k=8Tq_k/\sum_j q_j$. When it is negligible use $T_k=T$. This conserves the arithmetic mean of the thermal proxy. Physical enthalpy would require density, heat capacity and cell volume weights.

#### 3. How do we move the internal velocities?

Each child row contains three positive face velocities and heat. For a new block the predictor starts with limited interpolation of the current wake. For a surviving trajectory the shader traces backward from the fine lattice by the parent-centered velocity times $\Delta t$. It interpolates the previous fine field through the **previous** block map. All four channels share the same displacement, with the original staggered offsets implicit in the row index.

The velocity on an internal subface is the interpolated parent prediction plus a fraction $e^{-56\Delta t}$ of the difference from transported history. Cap each velocity difference at $0.35h_j/\Delta t$, where $h_j$ is parent width. If a donor is missing or cut, use the parent prediction. The outer four velocities always follow the face rule above. This gives the fine level memory while keeping its external flux consistent with the independently advanced parent.

#### 4. Can the children satisfy continuity individually?

A correct boundary sum can hide a source in one child and a sink in another. We have 12 free internal face velocities in a 2 × 2 × 2 cube and eight divergence equations. One equation is redundant because the sum is already fixed by the parent flux. This leaves seven independent constraints.

The [balance kernel](../../../engines/impulse/gas/wake_refine.wgsl) solves this small Neumann problem analytically. Label a child with three bits $k=(k_x,k_y,k_z)$ indicating its lower or upper half. Write $d_k$ for its tentative divergence and $b_j=2/h_j$ for inverse fine width. For each nonempty subset $S$ of the three axes form the sign pattern

$$
P_S(k)=(-1)^{\sum_{j\in S}k_j},\qquad
\hat d_S=\frac18\sum_k d_k P_S(k).
$$

These are the seven nonconstant Walsh modes of the cube. Each mode separates lower and upper halves along its selected axes. On an internal positive face of a lower child, $k_j=0$, apply

$$
\delta u_{j,k}=-b_j\sum_{S\ni j}
\frac{\hat d_S P_S(k)}{\sum_{r\in S} b_r^2}.
$$

The adjacent child sees the same face with the opposite sign. For one mode the resulting divergence change sums to $-\hat d_S P_S(k)$. Applying all seven leaves just the mean divergence. The remaining constant equals the parent divergence, including any residual from the parent pressure solve.

**Check one mode by hand.** Suppose every left child has divergence $+4$ per second and every right child has $-4$ per second. If $b_x=20$ per unit length, the X correction is $-4/20=-0.2$ units per second. The two sides gain opposite divergence corrections, and no external face changes.

#### 5. What is conserved when a block disappears?

The parent already contains the area average of every external normal velocity and the volume average of child heat. The fine correction leaves those coarse quantities unchanged. Dropping the fine block therefore discards its internal variation while preserving those averages. Mist mass stays on markers throughout. An eight-donor sampler falls back to parent interpolation when the required fine support is incomplete.

This is a constrained two-level transport scheme. It does not solve a composite pressure system across both levels, propagate a fine momentum correction back into the parent, integrate fine viscous wall layers or implement general finite-volume refluxing. All levels advance once per gas tick. The conservation checks in Lab F cover face flux, mean heat and the child continuity constraint. They cannot establish conservation of kinetic energy.

### How does fine motion change the whole wake?

Consider a thin sheet rolling over the lip of the cup. As it curls, it can push gas into a neighboring region that still has large cells. In 40G the mean normal velocity across every parent face was already fixed before the fine grid ran. In **40H** the fine velocities enter the global pressure right-hand side. A disturbance can affect the coarse air outside the patch during the same tick.

The [wake driver](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) couples the 256 × 80 × 183 candle wake to its sparse 2:1 children. The enclosing 128³ combustion solver still supplies the wake boundary and driving field in one direction. Coupling here refers specifically to the two wake resolutions.

![Two fine substeps supply the global pressure solve. The pressure response returns to both flow levels before tracer and mist advection.](coupled-wake.svg)

#### 1. Which velocity is shared?

In a MAC grid the unknown at a face is a normal speed. Integrating incompressibility over a cell gives

$$
\int_V \nabla\cdot\mathbf u\,dV
=\sum_{f\in\partial V} s_f\,a_f A_f u_f = 0 .
$$

Here $s_f$ is the outward sign, $A_f$ the geometric area and $a_f$ the open fraction. Two neighbors must use the same face flux with opposite signs. If a parent retained a speed of 1.0 when the four subfaces carried 0.6, 0.8, 1.0 and 1.2, the interface would lose $0.1A$ units of volume per second. The shared velocity should be 0.9. This correction is called **refluxing** here. It matches instantaneous volume fluxes at synchronization. There is no time-integrated finite-volume register for every advected quantity.

The [transport stage](../../../engines/impulse/gas/wake_refine.wgsl) takes two half-steps per parent tick. On a 192 Hz wake this is 384 Hz transport. The first departure lookup uses the previous atlas. The second reads the first substep in the new atlas. Both use the same provisional parent velocity for tracing. Space and time are halved together so the cell crossing number $|u_j|\Delta t/h_j$ stays comparable on both levels. Pressure synchronization runs once per parent tick.

The fine normal velocities between two fully refined cells can now retain transported history. For transverse speed variation $\delta\mathbf u$ from the limited reconstruction, define

$$
\chi=\left\|\Delta t_f\,\delta\mathbf u/\mathbf h\right\|_2,\qquad
b=e^{-56\Delta t_f}\left[0.12+0.43\,\operatorname{smoothstep}(0.01,0.10,\chi)\right].
$$

The division by widths is componentwise. Blend a fraction $b$ of the bounded difference between history and the reconstructed speed. This lets areas with shear carry more variation through a tick. Missing donors fall back to reconstruction. These blend coefficients are numerical settings. WALE still computes stress on the parent grid.

#### 2. How is pressure coupled?

Use the pressure impulse $q=\Delta t\,p/\rho$ and the face gradient $G$. With the discrete divergence $D$, a projection has the form

$$
-DGq=-D\mathbf u^*,\qquad
\mathbf u^{n+1}=\mathbf u^*-Gq.
$$

The [composite kernels](../../../engines/impulse/gas/wake_coupled.wgsl) and [dispatch order](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement/coupling.rs) use a **split pressure projection**. Follow one interface through these four operations.

1. **Fine pressure smoothing.** Evaluate $-D_f\mathbf u_f^*$ on active children. Start from zero impulse, then take six weighted Jacobi sweeps with weight 0.75. Adjacent fine centers are $h/2$ apart, so their pressure difference contributes a coefficient $4/h^2$. At a coarse neighbor the center distance becomes $3h/4$. Dividing the gradient by the fine width gives $8/(3h^2)$, two thirds of the interior coefficient. Hold the coarse increment at zero during this stage.
2. **Return the flux.** With two fine neighbors, average the four corrected fine speeds. If only the lower side is refined, use the parent speed plus the mean fine impulse times $4/(3h)$. If only the upper side is refined, subtract this term. With neither side refined the speed passes through. The parent owner gathers the face once. Children at a cut cell are inactive and the parent aperture still determines the open flux.
3. **Global pressure response.** Call the existing cut-face multigrid-preconditioned pressure solver on the resulting velocity register $U^R$. The solution changes both the refined area and the surrounding gas. Let $\Delta U=U^{n+1}-U^R$. Each fully refined subface gets the same $\Delta U$, preserving differences between the four subfaces. A face next to an unrefined cell uses the single projected coarse velocity. An internal child face receives the average of the corrections on its two parallel parent faces.
4. **Eliminate local sources.** Apply the seven-mode Neumann correction derived above. Internal velocities change, external fluxes stay fixed and each child's divergence becomes the residual of its parent. Normalize the heat proxy to its parent mean. Passive tracers now see the feedback in the projected wake. Aerosol follows the synchronized finer field where available.

The global solve sees fine momentum through the updated normal velocities. Both levels affect the result in the same tick. This is an approximate factorization, with one synchronization per tick. Six smoothing sweeps do not imply convergence of a monolithic adaptive Poisson system. The final local correction enforces continuity relative to the parent, even when the fine smoother has a nonzero residual. The scheme does not claim global conservation of kinetic energy, thermodynamic enthalpy or all Cartesian momentum components under semi-Lagrangian transport.

#### 3. Why does a puff produce a loop?

A puff can carry gas forward in its center and draw air back around its rim. That return flow stretches and turns an aerosol sheet. The optional [vortex ring source](../../../engines/impulse/airflow/source.rs) uses an analytic axisymmetric stream function. Let $x$ denote axial distance from a translating center, $r$ the transverse radius, $a$ the width and $U(t)$ the pulse speed. The center translates at an independently specified speed. Define

$$
F=\exp[-(x^2+r^2)/(2a^2)],\qquad
\psi=\tfrac12 U(t)r^2 F.
$$

Differentiation gives

$$
u_x=\frac1r\partial_r\psi=U(t)F\left(1-\frac{r^2}{2a^2}\right),
\qquad
u_r=-\frac1r\partial_x\psi=U(t)F\frac{xr}{2a^2}.
$$

At the center the axial speed equals $U(t)$. At $r=\sqrt2a$ it reverses. Integrating $2\pi r u_x$ from zero to infinity gives $2\pi[\psi]_{0}^{\infty}=0$. This recirculation has zero net axial volume flux in an unbounded cross section. The transient jet supplies directed flow. The rectangular domain and walls truncate the analytic field, so the [GPU implementation](../../../engines/impulse/airflow/airflow.wgsl) samples it at staggered faces before the pressure solve. A prescribed ring is a controllable source of circulation. It is distinct from spontaneous vortex shedding.

#### 4. Why can a wider plume look thinner?

The smoke markers are a dispersed phase. A resolved eddy moves a whole group. Unresolved variations give individual markers slightly different velocities. The [marker integrator](../../../frameworks/athena/volume/mist.wgsl) models the latter as a correlated random velocity. It estimates the trace-free strain $S'$ from the local wake gradient. For parent filter width $\Delta=(h_x h_y h_z)^{1/3}$ define

$$
\sigma=C_d\min\left(0.85,\Delta\sqrt{2S':S'}\right),\qquad
b=\exp(-\Delta t/0.040).
$$

The speed cap is in gas units per second and the memory time is in seconds. Use the update

$$
\mathbf v'_{n+1}=b\mathbf v'_n+\sigma\sqrt{1-b^2}\,\boldsymbol\xi_n .
$$

Use the average of the old and new fluctuation in the displacement and apply the existing obstacle test. With frozen strain, independent unit-variance draws and initial variance $\sigma^2$, the next variance is $b^2\sigma^2+(1-b^2)\sigma^2=\sigma^2$. The implementation uses bounded uniform draws with opposite signs for neighboring marker slots. They cancel exactly for identical timesteps and strains. Unequal release times and distinct paths break exact cancellation. Fixed slot and gas tick determine each draw, so extra shutter samples do not inject additional motion.

This is a shear-dependent dispersion model with the correlation of an Ornstein–Uhlenbeck process. It approximates unresolved motion and does not solve molecular diffusion. A quiescent region adds no new variation. Concentration can drop when the same mass occupies a larger volume. Count pixels at several visibility thresholds and inspect the upper curl separately. A larger distance between two isolated wisps can increase the measured horizontal spread while leaving a nearly empty gap between them.

### How does a jet shed a vortex ring?

**Try a short puff into still air.** The center moves forward while the air outside the lip initially rests. Take a thin paddle wheel and place it across that transition. One side moves faster than the other. Turn the wheel around the circumference of the nozzle and its axis traces a circle. This is the initial **azimuthal vorticity**. A steady shear layer also has curl. To demonstrate shedding, we have to follow that rotation away from the source after the pulse ends.

![Signed midplane curl at three times after a single inlet pulse](jet-shedding.svg)

The two colors show opposite signs of one Cartesian component of curl. A plane through a single torus cuts it twice. The two lobes can therefore belong to the same structure. The section comes from the GPU experiment in Lab H. It contains no aerosol particles or lighting.

#### From a velocity profile to a sheet of rotation

Measure distance $s$ along the axis and radius $r$ from it. In local cylindrical coordinates with negligible radial speed, $\omega_\theta=\partial_s u_r-\partial_r u_s\approx-\partial_r u_s$. The [round inlet](../../../engines/impulse/airflow/inlet.rs) uses a smooth transition of width parameter $b$ at radius $R$. At the untapered face, without disturbances,

$$
F(r)=\frac{1-\tanh((r-R)/b)}{2},\qquad
u_s=U\,g(t) F(r),\qquad
\omega_\theta\approx\frac{U\,g(t)}{2b}\operatorname{sech}^2\!\left(\frac{r-R}{b}\right).
$$

For a pulse of duration $T$, $g=\sin^2(\pi(t-t_0)/T)$ inside the pulse and zero elsewhere. Integrating the nominal center speed gives a stroke length $UT/2$. The stroke divided by the diameter is $UT/(4R)$. For Lab H that ratio is 2.05. The peak lip shear before taper and projection is about $93\,\mathrm{s}^{-1}$. Halving $b$ doubles the predicted peak, but the grid must still resolve the transition.

The source tapers smoothly to zero over the second half of a slab of length $L$. It stops at $s=L$ and at $r>R+6b$. The [shader](../../../engines/impulse/airflow/airflow.wgsl) samples each staggered face separately. Incompressibility couples the driven slab to its surroundings through pressure. Vorticity is carried and deformed by the velocity solve outside the slab. The analytic ring option instead prescribes the motion of a whole torus.

#### Why does the sheet fold?

A displacement of the shear layer can induce velocities that amplify the displacement. This is the [Kelvin–Helmholtz mechanism](https://www.iist.ac.in/sites/default/files/people/KelvinHelmholtz.pdf). In the idealized flat, inviscid vortex sheet with equal densities, no gravity and no surface tension, a disturbance with wavenumber $k$ grows at $|k|\lvert U_1-U_2\rvert/2$. That limit favors ever shorter waves. A finite lip thickness, viscosity, grid resolution and subgrid stress all matter for the round, transient jet. The flat-sheet formula provides intuition only.

We seed three angular modes on the lip. If $St=f(2R)/U$ and $\phi=2\pi f(t-t_0)$, the modulation is

$$
M=0.50\cos(\theta-\phi)+0.32\sin(2\theta+1.73\phi)+0.18\cos(4\theta-2.41\phi).
$$

Multiply the axial profile by $1+d\,4F(1-F)\min(1,r/R)M$. The first mode makes the jet asymmetric. The next two perturb it on smaller angular scales. Each integrates to zero over a full circle, preserving the continuous axial volume flux at each radius. Discrete face sampling and wall clipping can change that integral. The choice $d=0.21$, $St=0.36$ is a reproducible input for this experiment. The original breath spectrum is unknown.

#### From ring to three-dimensional motion

For constant-density incompressible flow with constant kinematic viscosity, taking the curl of the momentum equation removes the pressure gradient. Writing all other accelerations, including modeled stresses, as $\mathbf a$ gives

$$
\frac{D\boldsymbol\omega}{Dt}=
(\boldsymbol\omega\cdot\nabla)\mathbf u
+\nu\nabla^2\boldsymbol\omega+\nabla\times\mathbf a.
$$

The first term tilts and stretches vortex lines. Dot it with $\boldsymbol\omega$ to obtain the stretching contribution to the rate of change of enstrophy density $|\boldsymbol\omega|^2/2$. Positive values indicate local amplification. A growing fraction of rotation along the jet axis is a useful separate measure of three-dimensional deformation. [Experiments on streamwise vorticity and entrainment in round jets](https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/abs/role-of-streamwise-vorticity-in-the-nearfield-entrainment-of-round-jets/6020F78296D49B0997D6CB79F56C9536) motivate measuring radial exchange alongside those quantities.

There is a numerical trap here. Replacing the velocity everywhere with fresh background gas every tick can erase a moving vortex even if the inlet has the right curl. In [wake advection](../../../engines/impulse/gas/wake.wgsl), the inlet path sets the velocity relaxation rate from the local parent speed and the largest nozzle radius that has started so far,

$$
\lambda=\operatorname{clamp}(|\mathbf u_{\rm parent}|/R_{\max},3,24)
\left[1-\tfrac12\operatorname{smoothstep}(4,42,|\boldsymbol\omega|)\right].
$$

The advected velocity retains a fraction $\exp(-\lambda\Delta t)$ times a six-cell boundary fade. The remainder comes from the parent plus the instantaneous source. This wake-wide relaxation persists after shutoff so the shed structure can travel. The inlet adds zero velocity after shutoff. The heat coupling is unchanged. This is an empirical coupling rule. It is separate from WALE's stress model. Neither a single curl slice nor a rising axial fraction establishes a fully resolved turbulent cascade or a measured Kelvin–Helmholtz growth rate.

## 7. How does a moving gas become a pixel?

Gas velocity transports the droplets. A simple continuum model for a tracer concentration $c$ with diffusivity $\kappa$ and source $s_c$ is

$$
\partial_t c+\nabla\cdot(c\mathbf u)=\nabla\cdot(\kappa\nabla c)+s_c.
$$

The [Athena mist pass](../../../frameworks/athena/volume/mist.wgsl) uses a particle representation for the optically important cooled aerosol. Markers follow the projected wake, heat and liquid fractions evolve, and normalized kernels deposit optical quantities onto the reconstruction grid. The smoke can brighten as vapor cools even when the velocity is constant.

For a camera ray, extinction $\sigma_t$ determines transmittance. An emission and in-scattering source $j$ contributes along that ray.

$$
T(s)=\exp\left(-\int_0^s\sigma_t(r)\,dr\right),\qquad
L=T(d)L_{\rm background}+\int_0^d T(s)j(s)\,ds.
$$

This is the bridge to [Prism RT volume transport](../../../engines/prism/src/raytracing/path/volume.wgsl). The integral explains why two thin sheets can resemble a single dense one. It also explains why the motion of a bright region need not equal a material particle's velocity.

| Symptom | First experiment | What it isolates |
|---|---|---|
| The plume arrives late | Track the same faint contour across two fixed columns at matched times | Apparent smoke transport, with visibility as a confounder |
| Rolls disappear | Advect a known wave with all external forces disabled | Interpolation error |
| Smoke crosses the cup | Inspect face apertures, marker contacts and optical support separately | Fluid leakage versus kernel overlap |
| Bright points fluctuate | Hold the gas field fixed and vary only rendering samples | Monte Carlo variation |
| The smoke is too thick | Keep velocities fixed and inspect liquid fraction and optical depth | Condensation and scattering |

## 8. Candle configuration

[Cinema](../../../apps/cinema/projects/morning/tealight.rs) converts its scene dimensions into gas units. A filled cylinder approximates the sleeve and wax, a smaller cylinder represents the wick, and a plane represents the tabletop. The chosen lower bound gives 183 layers. The optical reconstruction grid keeps its previous dimensions.

The historical analytic inlet (through 40H) is at $(3.49,0.8,0.673)$ with direction proportional to $(-1,0.025,-0.15)$. Its radius is 0.095, peak speed is 3.6 gas units per second and spread is 0.13. The 0.31 s pulse begins at shot time 2.55 s, 0.05 s after the mist clock starts. Wall thickness is 0.045 gas units and drag is 84 per second. These values were chosen for the scene. The footage supplies no direct measurements of the inlet.

In that configuration the parent combustion model retains its earlier wick drive and six fitted circulation controls remain active in the wake. The 40I inlet experiment below disables these six controls. The new boundary and jet treatment operates on the nested gas field. It does not feed pressure back to the flame or move rigid objects. A single camera cannot uniquely determine the physical inlet velocity.

### Phase 40D experiment · How can we tell if the puff is too slow?

The mist pre-roll starts at 2.50 s. The [parent solver](../../../apps/cinema/projects/morning/burner.rs) switches to the post-flame wind controls at 2.76 s. The following comparison predates LES. The shot has two wind inputs. The round jet adds local motion to the wake. A broader wind in the parent drives the middle sweep. For the latter, define $G(t;c)=\exp(-((t-c)/0.095)^2)$ with time in seconds. The [scene](../../../apps/cinema/projects/morning/tealight.rs) adds

$$
\delta u_x=0.92\,[G(t;3.31)-G(t;3.10)].
$$

Negative X points left. The earlier lobe pushes the plume left and the later one eases off. Their integrals over the full real line cancel. This balances the **prescribed velocity change**. Pressure, coupling and wall forces still affect the actual momentum. The simulation and playback clocks stay fixed.

**Try measuring the delay.** Use a 768 × 432 frame at 24 fps. Match the camera by time from frame 360 at 30000/1001 fps. In the rectangle $100\le x<380$, $110\le y<244$, smooth the blue channel twice, subtract six code values and clamp to zero. Sum the remaining signal vertically. Starting at the left edge, find the column containing the first 10% of cumulative signal. Record the first frame from 76 through 90 on which that column and the next frame's column are both at or left of a given gate.

| Gate | Camera frame | Previous solver and wind | Revised solver and wind | Remaining delay |
|---|---:|---:|---:|---:|
| x = 280 | 80 | 82 | 81 | 42 ms |
| x = 250 | 81 | 85 | 84 | 125 ms |

The revision brings the visible plume forward by one frame at each gate. It still takes three frames between gates versus one in the footage. Varying the percentile from 5% to 15% leaves the simulation later at both gates. Brightness, condensation, background and projection affect this measurement. Dividing the 30-pixel distance by the time difference estimates apparent motion in the image. It cannot establish the wind speed in metres per second.

**Why keep a separate solver test?** The rendered horizontal center error dropped from 25.07 to 23.95 pixels, while the vertical error rose from 4.64 to 5.06 pixels. Pressure accuracy and a good photographic match answer different questions. To isolate effects, repeat with the previous wind on the new solver, then change only the wind. Keep the sample sequence and shutter fixed.

### Phase 40E experiment · Does LES make the smoke arrive sooner?

Change only the wake closure from off to WALE with $C_w=0.5$. Keep the same inlet, parent wind, confinement, simulation rate, shutter and sampling schedule. Render the 96-frame shot at 768 × 432, then repeat the crossing test on the encoded movies.

| Measurement | Off | WALE | Camera |
|---|---:|---:|---:|
| Arrival frame at x = 280 | 81 | 81 | 80 |
| Arrival frame at x = 250 | 84 | 84 | 81 |
| Horizontal spread at frame 95, px | 46.48 | 46.20 | 45.63 |
| Vertical spread at frame 95, px | 25.50 | 25.15 | 22.69 |
| Eight-pixel contrast RMS | 3.193 | 3.188 | 4.000 |

The crossings stayed the same at all three tested percentiles. The final spread moved slightly closer to the footage, while contrast remained too low. At 24 fps, one frame is about 42 ms. Changes smaller than that can go undetected by this test.

The stress redistributes momentum between neighboring samples and dissipates energy. It supplies no additional leftward impulse. A closer match in arrival time would call for a separate test of the inlet history, parent-to-wake coupling and the time at which cooling vapor becomes visible. To separate those effects, release a passive tracer at a known time and compare its arrival with the optically reconstructed plume.

### Phase 40F experiment · When does the air arrive, and when does the smoke become visible?

A shuttered image integrates light from particles born at many different times. To follow the air independently, release 256 massless tracers in a disk near the wick at frame 68. Follow the projected velocity at 192 Hz. At each 24 fps frame project the tracer positions through the moving shot camera at 768 × 432 and take the tenth percentile of X. The image measurement instead uses the tenth percentile of the blue-channel signal in a fixed window. Require two successive samples at or beyond each gate for both measurements.

| Quantity | x = 280 | x = 250 |
|---|---:|---:|
| Passive tracers, single release | 79 | 83 |
| Camera, visible smoke | 80 | 81 |
| Phase 40E, visible smoke | 81 | 84 |
| Phase 40F, original aerosol amount | 81 | 84 |
| Phase 40F, visible smoke with more aerosol | 81 | 84 |

![Projected X position of gas tracers and visible smoke in the simulated and photographed sequences.](tracer-arrival.svg)

The [original footage by Giles Laurent](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This chart plots the measured front in matched frames. A lower point on the chart means farther left in the image. The sharp jumps at the end show why a brightness percentile can be a poor proxy for velocity.

The simulated tracer front arrives two frames ahead of the simulated smoke at the first gate and one frame ahead at the second. In the camera the signal jumps from x = 253 to x = 183 between frames 80 and 81. The faint front changes visibility sharply. Treat this as an optical timing comparison. It does not establish a threefold difference in physical air speed. A tracer release samples a particular cohort, while the camera sees all contributing material along each ray.

**Which change explains the brighter folds?** The eight-pixel contrast RMS was 3.188 with the previous grid solver, 3.240 after adding vortex particles alone, and 4.152 with the additional aerosol. The camera measured 4.000. Both 40F runs gave identical tracer readings to three decimal places at all 28 sampled times. The last frame was better centered with more aerosol, but the horizontal spread reached 50.81 pixels against 45.63 in the footage. An improvement in one image statistic can accompany worse agreement in others.

The [mist source](../../../frameworks/athena/volume/mist.wgsl) uses the same 4,096 births per active tick and multiplies the relative aerosol mass assigned at birth by 1.4. This is an optical yield calibration. Neither the wick fuel budget nor the gas momentum changes. The [volume test](../../../frameworks/athena/volume/mist.rs) verifies the factor and checks that the other marker data stay unchanged.

Use the following PowerShell example for the new shot. The optional tracer flag enables a small blocking readback at display times. Each `DYE` line records frame, active count, tenth percentile and median projected X. Omit the flag for ordinary rendering.

```powershell
$env:ATHENA_TEA_REFINEMENT = "off"
$env:ATHENA_TEA_CONDENSATION = "legacy"
$env:ATHENA_TEA_LES = "wale"
$env:ATHENA_TEA_VORTICES = "on"
$env:ATHENA_TEA_SMOKE = "1.4"
$env:ATHENA_TEA_TRACERS = "1"
target/release/cinema.exe study tealight 67..96 768 1536 target/tea/particles halton 120 3.2 auto
```

For the control, set `ATHENA_TEA_SMOKE` to `1` and write to another folder. For the previous solver also set `ATHENA_TEA_VORTICES` to `off`. Run with the same lighting, shutter and fixed seed sequence. Keep the pressure and LES settings fixed. The smoke multiplier accepts values between zero and two, including both endpoints.

### Phase 40G experiment \u00b7 Does a sharper velocity field make the smoke more visible?

Two processes can change the image for different reasons. A finer grid changes a marker's path and temperature. Condensation changes how much light that marker scatters. To distinguish them, keep the aerosol yield at 1.4 and compare three sequences.

| Sequence | `ATHENA_TEA_REFINEMENT` | `ATHENA_TEA_CONDENSATION` |
|---|---|---|
| 40F baseline | `off` | `legacy` |
| 40G transport alone | `on` | `legacy` |
| 40G original settings | `on` | `delayed` |

**How quickly does vapor appear?** The [mist kernel](../../../frameworks/athena/volume/mist.wgsl) carries a liquid fraction $l$ and normalized excess heat $H$. At constant heat the target fraction is $l_* = 1-\operatorname{smoothstep}(0.14,0.88,H)$. For one step freeze the rate $r$ and solve $dl/dt=r(l_*-l)$.

$$
l_{n+1}=l_*+(l_n-l_*)e^{-r\Delta t}.
$$

A legacy marker starts at 0.19 and grows at 28 per second. A delayed marker starts at 0.075. Its growth rate is $12+16\operatorname{smoothstep}(0.05,0.50,l_n)$ per second. Evaporation uses 58 per second in both cases. For a fully cooled parcel with $l_*=1$ over one 1/192 s tick, the delayed fraction reaches about 0.131, compared with 0.300 for the legacy parcel. This changes the partition of the same released mass. These are fitted rates for this example. A predictive nucleation model would need measurements of vapor saturation and droplet number.

**Try the comparison.** After building Cinema, run this in PowerShell from the repository root. Repeat with the other two settings and different output directories.

~~~powershell
$env:ATHENA_TEA_LES = "wale"
$env:ATHENA_TEA_VORTICES = "on"
$env:ATHENA_TEA_SMOKE = "1.4"
$env:ATHENA_TEA_REFINEMENT = "on"
$env:ATHENA_TEA_CONDENSATION = "delayed"
$env:ATHENA_TEA_TRACERS = "1"
target/release/cinema.exe study tealight 67..96 768 1536 target/tea/adaptive halton 120 3.2 auto
~~~

Read the four `AMR` counts in order of priority before the budget is applied. The first 4,096 requests fit. The three fine-field buffers reserve 96 MiB in total, plus metadata and the parent indicator. At capacity, 2,097,152 fine slots represent about 7% of the storage of a fully doubled lattice for one field. The last partial block and cells at walls can contain unused slots. This ratio describes storage, not speedup.

| Sampled frame | Wick | Strong jumps | Weak jumps | Rotation only | Allocated blocks |
|---:|---:|---:|---:|---:|---:|
| 60 | 108 | 0 | 0 | 0 | 108 |
| 67 | 108 | 56 | 74 | 530 | 768 |
| 80 | 108 | 745 | 469 | 1,967 | 3,289 |
| 90 | 108 | 1,287 | 807 | 2,249 | 4,096 |
| 95 | 108 | 2,567 | 1,224 | 2,181 | 4,096 |

At frame 95 the first three groups require 3,899 blocks, leaving 197 for rotation alone. At each display sample from 60 through 95 all wick and aerosol requests fit. Only the last six samples exceed the budget. Substeps between samples may request different counts. Passive `DYE` probes follow the parent wake. Use marker trajectories or the image tests to observe differences due to fine transport.

**Did refinement fix the timing?** Compare the decoded 24 fps sequences against the same [Giles Laurent footage](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm). Use the visible-front definition from the 40F experiment. The [comparison code](../../../apps/cinema/validation/tealight.py) measures 8-bit RGB differences in fixed regions. The [fold objective](../../../apps/cinema/validation/fit_tealight_folds.py) combines terms for movement and shape. A smaller loss means closer agreement within that metric.

| Measurement | 40F | Adaptive grid alone | Adaptive grid and delayed condensation | Camera |
|---|---:|---:|---:|---:|
| Eight-pixel contrast RMS | 4.152 | 4.114 | 4.088 | 4.000 |
| Mean absolute smoke RGB error | 4.792 | 4.787 | 4.774 | 0 |
| Combined loss on nine reserved frames | 31.345 | 31.076 | 30.960 | 0 |
| Final horizontal spread in pixels | 50.81 | 50.78 | 50.72 | 45.63 |
| Arrival at x = 280 | 81 | 81 | 81 | 80 |
| Arrival at x = 250 | 84 | 84 | 84 | 81 |

Contrast improved in both steps. The recorded upper fold remains more continuous. There is also a scale tradeoff. Two-pixel ridge RMS fell from 0.454 to 0.445 against a camera value of 0.554, suggesting a loss of fine structure. All 28 logged parent-probe readings agreed to three decimal places across runs. The visible front remained 125 ms late at the second gate. Refinement alone cannot correct an error in the large-scale trajectory if the parent velocity and its face fluxes are unchanged.

### Phase 40H experiment \u00b7 More circulation or simply more visible smoke?

Use the same camera, sample count and shutter for every take. Select `ATHENA_TEA_JET=analytic` for this historical control. The 40H configuration couples the wake levels, keeps WALE and vortex particles enabled, and uses the 1.4 aerosol yield with delayed condensation. The upper grid budget increases to 5,120 blocks. The three fine velocity and heat atlases require 120 MiB and the pressure right-hand side and two impulse buffers require another 30 MiB at this capacity.

| Environment variable | Meaning |
|---|---|
| `ATHENA_TEA_REFINEMENT` | `coupled` with the analytic jet runs 40H, `on` reproduces one-way 40G, `off` omits the sparse level. With no other overrides the historical modes also select their original forcing and optics. |
| `ATHENA_TEA_BLOCKS` | Maximum fine blocks, from 1 through 8,192. Select 4,096 to match the first coupled control. |
| `ATHENA_TEA_RINGS` | Two comma-separated signed gains in [\u22121, 1]. The 40H pair is `0.38,0.60`. Use `0,0` to remove the additional circulation. |
| `ATHENA_TEA_DISPERSION` | Dimensionless marker dispersion coefficient, 0 through 1. 40H uses 0.35. The inlet uses 0.76. |
| `ATHENA_TEA_OPACITY` | Relative multiplier of the mass extinction coefficient, 0 through 3. Default 1.18. A value of 1 restores the previous optical calibration. This multiplier enters optical reconstruction only. |
| `ATHENA_TEA_REBOUND` | Multiplier of the horizontal return pulse. 40H uses 0.48. Reducing this preserves the modeled vertical lift. |
| `ATHENA_TEA_AIRFLOW` and `ATHENA_TEA_ROLLS` | Five wind and six circulation coefficients in [\u22121, 1]. See [the shot controls](../../../apps/cinema/projects/morning/tealight.rs) for the basis functions. |

Start from a clean shell in the repository root. For quick inspection render the final frame. Rendering a later frame still advances the gas through the preceding ticks.

~~~powershell
cargo build --locked --release -p athena-cinema --features rt --bin cinema
$env:ATHENA_TEA_REFINEMENT = "coupled"
$env:ATHENA_TEA_JET = "analytic"
$env:ATHENA_TEA_TRACERS = "1"
target/release/cinema.exe study tealight 95..96 768 1536 target/tea/coupled halton 120 3.2 auto
$env:ATHENA_TEA_OPACITY = "1"
target/release/cinema.exe study tealight 95..96 768 1536 target/tea/optical-control halton 120 3.2 auto
~~~

The [visibility diagnostic](../../../apps/cinema/validation/tealight.py) counts pixels above blue-channel levels 10, 16, 25 and 40 in an 8-bit frame. Use x = 100\u2013379, y = 110\u2013243 at 768 \u00d7 432. The upper mask stops at y = 189. Both avoid the luminous wick. The warm set makes the smoke distinguishable in blue, but the camera also records background and sensor noise. These counts describe visible area in this shot. They do not estimate gas volume or prove a particular three-dimensional vortex structure.

**Matched comparison.** The first coupled run retained the 40G settings, including the 4,096-block budget. To reproduce that control, use the following overrides in addition to coupled refinement and delayed condensation. Clear them for the calibrated run.

~~~powershell
$env:ATHENA_TEA_BLOCKS = "4096"
$env:ATHENA_TEA_RINGS = "0,0"
$env:ATHENA_TEA_REBOUND = "1"
$env:ATHENA_TEA_DISPERSION = "0"
$env:ATHENA_TEA_OPACITY = "1"
$env:ATHENA_TEA_AIRFLOW = "0.205336,0.429826,-0.139403,0.321151,-0.412153"
$env:ATHENA_TEA_ROLLS = "0.210226,-0.030073,-0.709881,0.940496,-1,1"
~~~

| Measurement | 40G | Coupling alone | 40H | Camera |
|---|---:|---:|---:|---:|
| Frame 95, blue > 10 | 7926 | 6719 | 8262 | 11171 |
| Frame 95, blue > 16 | 5831 | 4944 | 6359 | 8595 |
| Frame 95, blue > 25 | 3317 | 3277 | 4667 | 6743 |
| Frame 95, upper blue > 16 | 1494 | 1197 | 1723 | 2278 |
| Average area above 16, frames 68–95 | 1576.75 | 1425.43 | 1691.0 | 1902.21 |
| Average area above 16, frames 90–95 | 4133.83 | 3549.67 | 4445.0 | 3071.67 |
| Arrival frame at x = 250 | 84 | 84 | 82 | 81 |
| Smoke RGB mean absolute error | 4.774 | 4.741 | 5.024 | 0 |

The calibrated run increased the visible area at frame 95 by 9.1% over 40G at a threshold of 16. Its horizontal spread reached 44.64 pixels against 45.63 in the recording. The upper fold still rises too vertically and the left wisp remains detached. The timing matters. Over frames 90–95 the render covers too much area on average, yet at frame 95 it covers too little. The original expands much more abruptly. Rechecking the final 40H movie during 40I puts the visible front at x = 250 one frame late. The earlier timing script had sampled the coupling control twice. The final smoke center is 19.44 pixels too far right. RGB error and held-out loss both increased. These results favor the new settings for coverage, while the dispersion trial had the lowest smoke RGB error in this comparison.

**Isolate visibility.** In a separate trial, the same five simulation frames were rendered at optical scales 1 and 1.32. Every logged tracer position statistic and block count matched. Before video encoding, frame 95 had 5,848 visible pixels above 16 in the first take and 7,504 in the brighter take. An increase of 28% in visible area was possible with identical transport. Report the optical settings alongside any claim about the spread of the gas.

### Phase 40I experiment · Can the jet generate its own rotation?

To reproduce this historical configuration set `ATHENA_TEA_CALIBRATION=40j`. The coupled candle starts in `ATHENA_TEA_JET=inlet` mode. The [shot](../../../apps/cinema/projects/morning/tealight.rs) injects three finite pulses. It disables both analytic rings, all six stream-function rolls and the wake's vorticity confinement. The enclosing combustion field still drives the wick with a fitted time-dependent wind. Its coupling into the wake remains one-way. WALE, vortex particles, both wake levels, aerosol yield 1.4 and optical multiplier 1.18 carry over from 40H. The inlet uses a higher shear-dependent marker dispersion of 0.76. This changes how droplets move through the gas while keeping their total mass fixed.

| Pulse | Shot onset (s) | Duration (s) | Radius | Nominal speed | Axis before normalization |
|---|---:|---:|---:|---:|---|
| Leading edge | 2.550 | 0.31 | 0.114 | 4.92 | (−1, 0.025, −0.12) |
| Sweep | 2.917 | 0.32 | 0.145 | 6.00 | (−1, 0.025, −0.06) |
| Return | 3.518 | 0.31 | 0.166 | 6.00 | (−1, 0.025, 0.15) |

Lengths use gas coordinates and speeds use gas units per second. Each slab begins at (3.56, 0.8, 0.673), just outside the right boundary of the computational box. Its axial length is 0.19 and lip width parameter is 0.030. The scene subtracts the 2.50 s pre-roll from the shot time to get the wake clock. The boundary samples a section of this tilted profile. Its maximum face speed can differ from the nominal speed.

Start in a clean shell. These commands render matching late smoke frames. The application advances through all preceding simulation ticks for both takes.

~~~powershell
cargo build --locked --release -p athena-cinema --features rt --bin cinema
$env:ATHENA_TEA_REFINEMENT = "coupled"
$env:ATHENA_TEA_CALIBRATION = "40j"
$env:ATHENA_TEA_TRACERS = "1"
foreach ($mode in @("analytic", "inlet")) {
    $env:ATHENA_TEA_JET = $mode
    target/release/cinema.exe study tealight 68..96 768 1536 "target/tea/$mode" halton 120 3.2 auto
}
~~~

- `ATHENA_TEA_PUFFS=0.82,1.0,1.0` sets the three speed fractions in [0, 1]. A zero gain removes that source. Removing every source also removes the inlet relaxation rule.
- `ATHENA_TEA_JET_TIMING=-0.053,0.008` shifts the second and third pulse and their corresponding parent drive terms relative to 2.97 and 3.51 seconds. Each offset must be within ±0.12 s. The frame clock and initial flame remain fixed.
- `ATHENA_TEA_AIRFLOW=0.15,-0.04,-0.65,0.64,0.16` and `ATHENA_TEA_REBOUND=0.08` set the parent wind corrections and horizontal return strength. Clear both variables before reproducing the analytic control. Explicit roll and ring overrides can reintroduce circulation in either mode.

Changing the mode also changes the parent calibration, confinement, marker dispersion and relaxation. The comparison tests the complete shot. Use the isolated experiment below to study shedding without that background.

**Matched video result.** The comparison uses 96 frames at 24 fps. The 768 × 432 render uses 1,536 samples per pixel from frame 67. Measurements use decoded frames except for the connected-component row, which uses the matched PNGs. The visible front crosses a marker when the tenth percentile of horizontal blue excess stays at or left of that marker for two consecutive frames.

| Measurement | 40H | 40I | Camera |
|---|---:|---:|---:|
| Arrival frame at x = 280 | 80 | 79 | 80 |
| Arrival frame at x = 250 | 82 | 81 | 81 |
| Frame 95, blue > 16 | 6359 | 5917 | 8595 |
| Frame 95, upper blue > 16 | 1723 | 1577 | 2278 |
| Largest four-connected patch above 16 before encoding | 5724 | 5358 | 8504 |
| Area gain above 16 from frame 94 to 95 | 1022 | 954 | 4828 |
| Mean area above 16, frames 90–95 | 4445 | 3797.33 | 3071.67 |
| Smoke RGB mean absolute error | 5.024 | 4.913 | 0 |

The far crossing agrees with the camera, and the RGB error decreases. The final smoke is narrower and less connected than 40H. The six-frame mean is still too high even though the last frame is too small. A constant increase in brightness would increase the earlier excess. In the footage the upper sheet turns back across the wick. In the simulation it rises nearly vertically. Use the lab below to distinguish the ability to shed a vortex in isolation from the ability to reproduce that particular three-dimensional flow.

The camera comparison uses [Giles Laurent's original footage](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm), synchronized and resized under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

### Where does a smoke curl disappear?

**Phase 40J** follows the same puff through four stages. The gas carries the markers. A fraction of their wax condenses. The resulting droplets scatter and extinguish light. Finally the camera integrates that light over a lens and shutter. A faint pixel alone cannot distinguish a weak vortex, a dry parcel and an unlit cloud.

The [capture code](../../../apps/cinema/projects/morning/tealight/transport.rs) samples frames 68–95 at 24 fps. It reads the end of every eighth 192 Hz wake step. An extra invocation of the ordinary deposition kernel uses the end positions, with shutter fraction one. Each production shutter sample clears the scratch grid before use. The cinema command performs these readbacks only when requested. The [analysis](../../../apps/cinema/validation/tealight_transport.py) uses the shot camera at 768 × 432. All maps share the smoke window from x = 100 through 379 and y = 110 through 243. The upper window ends at y = 189. Positions refer to pixel centers.

#### Does the gas turn?

Imagine drawing a circle of washable dye in the air just before the gust. Follow the **same** parcels as the circle stretches. A uniform translation contributes zero to the closed integral. Rotation leaves a signed circulation,

$$
\Gamma(t)=\oint_{C(t)}\mathbf u\cdot d\boldsymbol\ell
\approx\sum_i \frac{\mathbf u_i+\mathbf u_{i+1}}{2}
\cdot(\mathbf x_{i+1}-\mathbf x_i).
$$

The last point connects to the first. Each velocity component is interpolated at its own staggered face offset. With gas lengths in solver units, circulation has units of squared gas length per second. For a solid rotation $u=-\Omega z$, $w=\Omega x$, the expected value is $2\pi R^2\Omega$. Test this before interpreting a deforming contour.

The shot releases 150 rings at each of frames 72, 84 and 90. A ring has 32 passive tracers and radius 0.095 in the XZ plane. These tracers contribute no momentum. A contour with any retired point is excluded. The summary additionally omits contours with an edge longer than 0.08 gas units when computing the peak absolute circulation. A long straight chord can cut across a folded material line. The CSV retains the individual edge-length diagnostics. The tracer integrator follows the projected wake. Markers may also sample the finer adaptive field and have their own drift.

**Separating rotation from simple shear.** Curl alone can be large between two sliding layers. Average the centered velocity over the eight middle Y cells of the wake. In the resulting XZ section, write $A=\nabla_{xz}(u,w)$. The eigenvalues solve $\lambda^2-\operatorname{tr}(A)\lambda+\det A=0$. When they form a complex pair, the magnitude of the imaginary part measures local swirling strength. Assign a sign using the planar curl,

$$
s=\operatorname{sign}(\partial_x w-\partial_z u)
\sqrt{\max\left(0,\det A-\tfrac14(\operatorname{tr}A)^2\right)}.
$$

A linear shear gives zero. The rotating disk above gives $s=\Omega$. The sign is positive for counterclockwise motion with X right and Z up. This convention corresponds to the **negative** Y component of three-dimensional curl.

The tracker takes up to 48 local peaks of $|s|$ above or equal to 4 per second, separated by 0.075 gas units. It predicts each center one frame forward using its local velocity, then greedily assigns the nearest same-sign candidates within 0.12 gas units, each at most once. For the nearest opposite-sign neighbor it records separation $r$ and closing speed $-(\mathbf u_2-\mathbf u_1)\cdot\hat{\mathbf r}$. Positive values indicate approach. A proximity event does not establish merger or reconnection. The peaks can leave the slice or change identity. Use contour IDs for material motion and peak IDs for short-lived structures.

#### Does the wax follow the gas?

The [marker snapshot](../../../frameworks/athena/volume/diagnostics.rs) preserves slot, position, age, mass, current liquid fraction, heat and three components of stochastic drift. For pixel $p$, bin projected marker centers to obtain

$$
M_p=\sum_{i\in p}m_i,\qquad L_p=\sum_{i\in p}m_i f_i,\qquad
v_{\rm drift,rms}=\sqrt{\frac{\sum_i m_i|\mathbf v_{d,i}|^2}{\sum_i m_i}}.
$$

Here $f_i$ is the condensed mass fraction. $M_p$ and $L_p$ are projected inventories. The concentration grid is a different measurement. The [deposition shader](../../../frameworks/athena/volume/mist.wgsl) distributes $m_i f_i$ over a deformed kernel, divides by cell volume, and applies age attenuation and a lifetime window. This can shift the optical center even if the liquid fraction is uniform. The analysis also follows the final upper-window cohort back to birth. A reused slot counts as the same parcel only when its age agrees with elapsed simulation time within 0.1 ms.

#### Does the camera see the droplets?

In each mist voxel the shader combines the three deposited spectral responses, takes the largest channel, applies the extinction multiplier and caps the result at 210 per scene unit. For a unit ray direction $\mathbf d$ and gas-grid slice width $\Delta y$, a midpoint approximation to mist optical depth and direct transmittance is

$$
\tau_p\simeq \sum_j\sigma_t(\mathbf x_j)
\frac{\Delta y\,S}{|d_y|},\qquad T_p=\exp(-\tau_p).
$$

The code samples all 64 Y layers by bilinear interpolation in XZ. The factor $S=0.554$ converts gas lengths to scene lengths. The calculation isolates the mist term before the renderer adds thermal soot. It uses a pinhole ray at the tick boundary and omits solid occlusion, in-scattering, aperture blur and shutter averaging. Use it to locate material. Predicting RGB brightness requires the full rendering equation.

To compare shapes independently of overall strength, normalize nonnegative maps to unit sum and add their pixelwise minima. The resulting overlap ranges from zero for disjoint maps to one for identical normalized maps. An empty map has undefined overlap. The [comparison tool](../../../apps/cinema/validation/tealight_transport_compare.py) also counts mask intersections directly, without dilation or fitting a translation.

#### What did the synchronized experiment reveal?

The production movie was byte-identical to the measured 40I baseline. At frame 95 the upper fold was already displaced before optical reconstruction.

| Upper-window measurement | Horizontal center in pixels |
|---|---:|
| Marker mass | 279.55 |
| Condensed mass | 279.53 |
| Deposited signal | 281.51 |
| Integrated mist optical depth | 281.51 |
| Decoded render mask | 281.98 |
| Synchronized camera mask | 239.45 |

The first four centers weight pixels by the named quantity. The last two give equal weight to each pixel with blue above 16. Only 45 pixels belong to both masks. Of the 2,233 camera-only pixels, 2,034 have zero sampled mist optical depth. The upper cohort is 99.83% condensed by mass. These results point to a transport or release-timing discrepancy in this frame. A camera mask is an appearance measurement. It supplies neither the real velocity field nor an exact ground-truth droplet location.

Two opposite-sign features in the upper section at frame 95 occur near projected (275, 179) and (303, 174). The latter moved from (347, 217) in three frame intervals. The final upper marker cohort moved from (336, 208) to (280, 165) over those same intervals. This gives a concrete region and time interval in which to inspect the rising draft and return flow.

| Frame 95 upper window | Dispersion off | Dispersion 0.76 |
|---|---:|---:|
| Optical-depth center x | 283.86 | 281.51 |
| Pixels with optical depth above 0.01 | 1683 | 2170 |
| Peak optical depth | 0.958 | 0.632 |

Dispersion broadens the sheet while shifting its optical center by just 2.35 pixels. Marker concentration participates in adaptive block selection. Switching dispersion off changes that selection as well. The relative Euclidean difference of the three stored wake velocity channels was 1.32% at the final tick. This is a coupled sensitivity test. A strict passive replay would hold the adaptive velocity history fixed.

### How can we move the upper curl without changing opacity?

In **Phase 40K**, the calibration target is the projected path of wax released during the last puff. A useful thought experiment is to release two dye packets into the same wind a fraction of a second apart. They travel for different lengths of time, and the second may enter an eddy that the first missed. Tilting the jet instead changes the trajectory of both. An image at one instant cannot separate those changes. Compare a **sequence** of positions, areas and silhouettes.

#### 1. Separate direction from momentum

For an axial profile $U(r,t)$ of density $\rho$, the momentum flux through a section perpendicular to the mean flow is approximately

$$
J(t)=\int_A \rho U^2\,dA.
$$

At fixed density, profile and area, a requested momentum ratio $m$ therefore calls for a speed multiplier $\sqrt m$. The [scene](../../../apps/cinema/projects/morning/tealight.rs) sets the final inlet speed and axis to

$$
U_3=6g_3\sqrt m,\qquad
\mathbf a(p)=\frac{(-1,0.025,p)}{\sqrt{1+0.025^2+p^2}} .
$$

Here $g_3$ is the existing third puff gain and $p$ is a slope. Normalization prevents a change in pitch from silently changing the nominal speed. The 40K settings give $U_3=6.32$ gas units per second at $g_3=1$. The nominal momentum increase is 11%. The actual flux through the computational boundary also depends on tilt, taper, discretization and pressure projection. The existing Strouhal rule changes the disturbance frequency with speed.

The final onset is $t_3=3.51-0.017=3.493$ s. The previous shot used 3.518 s. At 24 fps the advance is 0.60 frame. We shift the source and its corresponding parent drive in simulation time. The original camera frame indices stay fixed. The new controls leave the first two inlet pulses unchanged.

#### 2. Couple the returning puff to the rising draft

The [return model](../../../apps/cinema/projects/morning/tealight/calibration.rs) adjusts the enclosing combustion field as well as the narrow wake inlet. Write $s=t-t_3$. After onset, a smooth ramp avoids an instantaneous change in the imposed velocity.

$$
W(s)=\operatorname{smoothstep}(0,0.075,s)
      \exp[-((s-0.22)/0.165)^2],\qquad
\Delta\mathbf a=\sqrt m\,\mathbf a(p)-\mathbf a(0.15).
$$

Add $4.14W\Delta\mathbf a$ to the background drive and $3.87W\Delta\mathbf a$ to the parent jet. These terms adjust the existing return pulse. The shorter transverse and vertical pulses keep their own time dependence. The parent's independent wind and rebound controls still apply.

Let $\mathbf u_j$ be the resulting local jet drive and $\mathbf u_b$ the background drive. The reduced model estimates interaction strength from their relative motion in the rising part of the draft,

$$
\chi=W\min\left(1,\frac{\|\mathbf u_j-\max(0,u_{b,z})\mathbf e_z\|}{10}\right).
$$

The parent source spreads radially at $0.20+0.16\chi$ per unit axial distance and relaxes toward the imposed velocity with a near-source coefficient $45/(1+0.35\chi)$ per second. Strong interaction broadens the parent source and gives the advected gas more influence over its motion. The [combustion solver](../../../engines/impulse/gas/combustion.wgsl) continues to compute heat-dependent buoyancy, momentum diffusion, advection and projection. The interaction law uses the prescribed upward drive as a proxy for the rising plume. It does not measure a temperature or speed at the wick, and pressure feedback from the nested wake into the combustion domain remains absent.

#### 3. Let the wet wick respond over time

A clock-centered Gaussian used to multiply the vent coefficient during the return. We now use the squared drive speed $v^2=\|\mathbf u_j+\mathbf u_b\|^2$ as a proxy for dynamic pressure. A common density factor cancels when normalizing the pressure between two fitted speed scales. After onset, filter that excess pressure,

$$
q=\operatorname{clamp}\left(\frac{v^2-4.96^2}{10^2-4.96^2},0,1\right),
\qquad \frac{da}{dt}=\frac{q-a}{\tau_w}.
$$

Holding $q$ fixed for one step gives the exact scalar update

$$
a_{n+1}=a_n+(q-a_n)(1-e^{-\Delta t/\tau_w}).
$$

With $\tau_w=0.042$ s the response reaches 63.2% of a sustained step after about eight ticks. Multiply the existing speed-dependent permeability by $1+3.55a_{n+1}$. Before the return the unmodified permeability applies. Rewinding the simulation clears the response state.

The [wick shader](../../../engines/impulse/gas/wax.wgsl) still limits the release. If the available optical tracer inventory is $A$ and the vent and oxidation rates are $k_v,k_o$, the amount discharged is $A(1-e^{-(k_v+k_o)\Delta t})$. The vent receives the fraction $k_v/(k_v+k_o)$ when the sum is positive. No additional tracer is introduced by the multiplier. The diagnostic history now includes wick temperature, instantaneous source rate and retained, cumulative released and cumulative oxidized optical tracer. These are tracer units, separate from the physical wax mass ledger. The speed thresholds, response time and gains were fitted to imagery. A measured pressure trace or wick permeability experiment would be required for independent physical calibration.

#### 4. Freeze the velocity history while changing dispersion

A conventional rerun with dispersion disabled gave a 1.32% difference in final wake velocity in 40J. The reason is the feedback from concentration to adaptive block selection. A repeatable control must keep that selection fixed too.

The [mist integrator](../../../frameworks/athena/volume/mist.rs) now supports a **lockstep replay**. The reference marker bank alone determines the concentration used for grid refinement. The observer has separate position, drift, shape and branch buffers. Each fixed step has four operations.

1. Measure concentration from the reference bank at the preceding tick.
2. Advance the parent and refined velocity fields once, including projection.
3. Advect the reference and observer with the same gas, wick, cut cells, velocity faces and fine atlas. Give each bank its own dispersion coefficient.
4. Deposit and render only the observer. On rewind clear both banks.

The field changes every tick. It is frozen with respect to the observer's choices. This arrangement avoids writing a full velocity movie at 192 Hz. The extra bank costs about 144 MiB for 1,048,576 markers and their branches. Use the same source, clock and gas settings for both runs. Changing the jet or vent model between the two would invalidate the control.

#### 5. Fit the path and coverage together

The [scoring tool](../../../apps/cinema/validation/calibrate_tealight.py) evaluates registered frames 76–95. It thresholds the blue channel at 16 in the standard window and in its upper 80 rows. Define $C$ as the reference-area-weighted absolute horizontal center error in pixels, counting frames with at least 128 upper reference pixels. An upper candidate with fewer than 32 pixels receives a 140-pixel penalty. Let $E_u$ and $E_w$ be the summed absolute errors of per-frame pixel counts divided by the corresponding summed camera counts, for the upper and whole windows. Let $D$ be the whole-window symmetric difference summed over time and divided by the summed reference count. Finally $I$ is upper-mask intersection over union on the last frame.

$$
L=C/45+0.55E_u+0.45E_w+0.30D+(1-I).
$$

Lower is better. Matching horizontal centers alone can select a narrow spike. The shape and count terms penalize that failure. The [eight candidate settings](../../../apps/cinema/validation/tealight_puffs.json) were explored with 512 × 288 previews at 128 samples per pixel and two shutter times. Their images were scaled to 768 × 432 for scoring. Candidate G had the lowest score, 2.4035. These measurements use uncompressed frames. RGB mean absolute error is reported separately. These are in-sample fits to one camera take. The objective weights and candidate ranges are shot-specific.

#### What improved in the final render?

At 768 × 432 and 1,536 samples per pixel for the smoke, the return arrives at x = 250 on frame 81 in both the camera and the simulation. The horizontal center in this table is computed from the upper **binary mask** in the decoded movie. The tracker uses the same blue threshold above 16 as 40J.

| Measurement | 40J | 40K | Camera |
|---|---:|---:|---:|
| Frame 95 upper center x (pixels) | 281.98 | 236.23 | 239.45 |
| Upper pixels shared with camera | 45 | 541 | 2278 |
| Upper intersection over union | 1.18% | 17.37% | 100% |
| Upper pixels | 1577 | 1378 | 2278 |
| Whole-window visible pixels | 5917 | 6383 | 8595 |
| Largest four-connected patch before encoding | 5358 | 6329 | 8504 |
| Whole-window area increase from frame 94 to 95 | 954 | 928 | 4828 |
| Mean absolute smoke RGB error | 4.913 | 5.100 | 0 |

The upper horizontal center is within 3.22 pixels of the camera. The narrower, more vertical shape still misses most of the observed curl. At frame 94 the upper centers almost coincide, yet only 57 of the 486 camera pixels overlap. This is a useful counterexample to fitting position alone. Across the sequence, RGB error and the nine-frame motion loss both increased. The visible area grew too early.

The final upper cohort was 99.96% condensed by mass. Its projected raw mass center was x = 239.97 and its optical-depth center was x = 240.51. The wick temperature in the simulation was already close to 293 K during this late return. The release here therefore represents retained optical tracer. The fitted gain cannot be interpreted as a measured mass of evaporating wax.

**Replay check.** We ran the same scene with an independent observer at zero dispersion while reference markers kept the 0.76 setting. All 28 captured wake arrays and tracer-contour arrays matched the original byte for byte. Sampled wick data also agreed. All 28 marker arrays and all 28 reconstructed mist arrays changed.

| Upper-window diagnostic, frame 95 | Zero dispersion | Dispersion 0.76 |
|---|---:|---:|
| Optical-depth center x | 241.27 | 240.51 |
| Pixels with optical depth above 0.01 | 1517 | 1942 |
| Peak optical depth | 1.024 | 0.700 |

Dispersion widened the mist footprint by 28.0% and moved its center less than one pixel. The thin folds are easier to see with dispersion disabled. This motivates testing dispersion perpendicular and parallel to the local sheet separately, while also measuring how the crossflow turns at the top of the plume.

### How does a smoke sheet roll up?

**Phase 40L.** Follow the last six frames of the camera clip one at a time. A thin strand first stretches away from the wick, then the leading edge curls up. Another curl appears close to the wick while the first is still turning. How much of the motion comes from the gas, and how much comes from how the droplets scatter light?

A camera integrates extinction and in-scattered light along each ray. A sheet seen edge-on can look like a dense filament. Two disconnected structures at different depths can look like a closed loop. These frames show motion at several scales consistent with unsteady mixing. Counting visible loops cannot give a 3D vortex count or establish a turbulence spectrum.

#### From a shear layer to a roll

Consider the top edge of a leftward jet. Faster gas on one side slides past slower air on the other. A small displacement of this velocity transition can grow, tilt and roll into a spiral. This is the shear-layer instability often discussed as Kelvin–Helmholtz roll-up. In constant-density incompressible flow, taking the curl of the momentum equation gives

$$
\frac{D\boldsymbol{\omega}}{Dt}
=(\boldsymbol{\omega}\cdot\nabla)\mathbf u
+\nu\nabla^2\boldsymbol{\omega}+\nabla\times\mathbf f,
\qquad \boldsymbol{\omega}=\nabla\times\mathbf u.
$$

Advection carries the curl, the velocity gradient stretches and tilts it, and viscosity smooths it. A spatially uniform acceleration has zero curl. A localized tangential acceleration can supply circulation. A planar linear shear can also have nonzero vorticity without a rotating core. The [diagnostic](../../../apps/cinema/validation/tealight_transport.py) checks for a complex eigenvalue pair of the local planar velocity gradient to separate these cases. A peak in the center slice can disappear simply because the core moved out of that slice.

**What drives this shot?** The finite inlet, WALE stress, vortex particles and pressure solve remain active. [RollUp](../../../apps/cinema/projects/morning/tealight/calibration.rs) adds a fitted, moving acceleration to the gas. This is a reduced model of unresolved forcing. The camera supplies no data at render time. The presence of a curl in this experiment does not demonstrate spontaneous shedding at the measured scale.

Let $t$ denote time since the third puff begins, $U$ its nominal peak speed, $R=0.166$ its radius, $p$ the pitch and $c$ the transport fraction. In solver units the leading center and radius follow

$$
d=cUt,\qquad x_c=x_{\rm tip}-d,\qquad
z_c=z_{\rm tip}+H+p(d-1),\qquad a=R+0.044d.
$$

The speed scale includes the third puff gain and the square root of its momentum multiplier. A zero gain disables the rolls. A smooth window avoids starting the force abruptly. With $s=(t-t_d)/0.285$, the peak acceleration is $A=G(U^2/a)\sin^2(\pi s)$ for $0<s<1$ and zero otherwise. A second mode with strength $-rA$ acts $1.75a$ lower. The smaller trailing mode has radius $0.58a$ and center height $z_c-0.49a$. Its streamwise separation is $1.6cUT$, where $T=2R/(0.36U)$ comes from the inlet Strouhal number. Its amplitude ramps up over one period after both the delay and the transit threshold have passed. These ratios are calibration choices for this shot.

Each mode supplies a stream function with units of length squared per second squared,

$$
\psi=Aa\exp\left(-\frac{(x-x_c)^2+(z-z_c)^2+0.65(y-y_c)^2}{2a^2}\right),
\qquad \mathbf f=(-\partial_z\psi,0,\partial_x\psi).
$$

The [wake shader](../../../engines/impulse/gas/wake.wgsl) samples the potential at shared corners. The two mixed differences cancel in the interior because the face operators commute. Wall cuts and the boundary fade disturb that identity, so pressure projection still follows. The forcing adds kinetic energy. It injects no aerosol mass. Both plume shape and local speed can change even with an identical wick budget.

#### Why should a droplet spread farther along a fold?

Imagine releasing a small cloud into planar extension. Neighboring paths separate along the stretching direction and converge in the compressing direction. Isotropic random motion can obscure closely spaced folds. We reuse the bounded, rotating strain history $H_s$ from marker deformation to choose a local covariance. Let $\xi$ be a zero-mean draw with unit covariance and $\alpha$ be the anisotropy setting.

$$
B=I+2\alpha H_s,\qquad
\eta=\sqrt{\frac{3}{\operatorname{tr}(BB^T)}}B\xi,\qquad
\mathbb E[\eta\eta^T]=\frac{3BB^T}{\operatorname{tr}(BB^T)}.
$$

The trace stays at three. This preserves the expected energy of the **new random increment** at fixed local shear and dispersion amplitude. It does not guarantee equal energy after paths encounter different shear. The deformation bound $\lVert H_s\rVert_F\le0.48$ keeps the smallest singular value of $B$ above or equal to 0.04 for $0\le\alpha\le1$. A zero history or zero anisotropy gives the original isotropic draw. With $H_s=\operatorname{diag}(0.25,-0.25,0)$ and $\alpha=1$, the variance ratio of the first two axes is $1.5^2/0.5^2=9$.

The [marker integrator](../../../frameworks/athena/volume/mist.wgsl) uses this draw in the existing correlated velocity update. With $\rho=\exp(-\Delta t/0.040)$ and $\sigma$ the local shear speed times the dispersion coefficient,

$$
v'_{n+1}=\rho v'_n+\sigma\sqrt{1-\rho^2}\,\eta_n.
$$

Position uses the average of the old and new residual velocities plus the midpoint gas velocity. Opposite draws still cancel for a pair experiencing identical strain histories. The tensor follows local deformation. It approximates sheet orientation and can disagree with the density gradient when two sheets cross.

#### What changed in the camera comparison?

At frame 95 two distinct curls are visible in the new render. The larger arc is smoother and more circular than the photographed fold. The smaller curl looks like a thin hook beside the wick. The camera shows a brighter and more irregular fan of overlapping sheets between the two.

The table uses a blue-channel threshold above 16 on decoded 768 × 432 playback. The upper mask covers columns 100–379 and rows 110–189. The whole mask extends down to row 243. We define spread as the population standard deviation of the horizontal pixel centers in the binary mask. Intersection over union divides the shared area by the area visible in either image.

| Measurement | 40K | 40L | Camera |
|---|---:|---:|---:|
| Upper spread in pixels, frame 95 | 10.85 | 33.59 | 45.44 |
| Upper horizontal center, frame 95 | 236.23 | 219.46 | 239.45 |
| Upper pixels, frame 95 | 1,378 | 1,583 | 2,278 |
| Upper intersection over union, frame 95 | 17.37% | 31.33% | 100% |
| Whole-window intersection over union, frame 95 | 38.92% | 32.20% | 100% |
| Whole-window area growth from frame 94 to 95 | 928 | 959 | 4,828 |
| Mean absolute smoke RGB error in 8-bit values | 5.100 | 5.167 | 0 |

The final upper mask shares 921 pixels with the camera, up from 541. At frame 93, however, overlap falls from 337 shared upper pixels to 77. The simulated sheet opens too early and shifts too far left. A more convincing shape in a still frame can coincide with a worse sequence match.

At frames 93, 94 and 95 the upper region of the central gas slice contains 1, 3 and 12 tracked swirl peaks respectively. Phase 40K has zero there on those frames. The diagnostic uses a 4 per second cutoff, a minimum separation of 0.075 gas units and at most 48 peaks across the whole window. These measurements depend on the slice and detection settings. They do not measure vortex counts in the camera footage.

For a separate test we held the 40L gas fixed and set the observer anisotropy to zero. The scalar dispersion coefficient remained 0.61. All 28 saved wake arrays and passive tracer contours matched byte for byte. All 28 sampled wick budgets agreed. Marker data and reconstructed mist changed on every captured frame.

| Upper region at the final simulation tick | Isotropic | Anisotropic |
|---|---:|---:|
| Center of optical depth in pixels | 216.69 | 216.44 |
| Pixels above optical depth 0.01 | 3,029 | 2,988 |
| Peak optical depth | 0.594 | 0.643 |

The peak rose by 8.1% while the footprint shrank by 1.4%. The horizontal center moved only a quarter of a pixel. This test supports a local change in concentration. The directional model alone does little to correct the path of the large curl. These are end-of-tick optical depths. The movie measurements include shutter integration and encoding.

### How can a smooth roll break into smaller eddies?

**Phase 40M.** A smooth smoke arc can be a poor match for a photographed plume even when the arc reaches the right location. Imagine marking two points along a straight vortex tube. If the velocity gradient between them varies along the tube, its axis bends and its length changes. Adjacent portions can move apart, drawing a sheet into several thinner folds. The camera also sees different depths superimposed.

There are three distinct questions here.

1. **Does the gas actually turn in three dimensions?** Inspect the staggered velocity field. A central slice misses rotation outside that plane.
2. **Does the turning survive without a prescribed vortex?** Run the round-inlet test with a perturbed lip, no smoke and no roll forcing. Compare the same gas with and without the correction.
3. **Does it look right in time?** Compare the decoded movie against the same camera frames. A stronger vortex alone says little about the timing or brightness of visible smoke.

#### Separate the scales before measuring stretching

Write $G_{ij}=\partial_j u_i$ and $\boldsymbol\omega=\nabla\times\mathbf u$. In an incompressible fluid the stretching term is $G\boldsymbol\omega$. The antisymmetric part of $G$ rotates about the vorticity axis, so it annihilates its own vorticity. Removing the trace also suppresses numerical expansion in a projected velocity field. Define

$$
S(G)=\tfrac12(G+G^T)-\tfrac13\operatorname{tr}(G)I,\qquad
P(G)=S(G)\boldsymbol\omega(G).
$$

[The wake shader](../../../engines/impulse/gas/wake.wgsl) first averages opposite MAC faces to the cell center. It then computes centered differences over offsets of one, two and four cells. A derivative over a larger distance responds less to many short waves. These overlapping stencils give a useful scale decomposition, with no claim of sharp frequency cutoffs.

$$
G_b=G_4,\qquad G_m=G_2-G_4,\qquad G_s=G_1-G_2.
$$

The three gradients sum to $G_1$. Because $P$ is quadratic, subtracting the same-scale terms leaves the interactions between distinct bands,

$$
\mathbf q=P(G_1)-P(G_b)-P(G_m)-P(G_s)
=\sum_{i\ne j} S(G_i)\boldsymbol\omega(G_j).
$$

For a linear velocity field all three stencils agree in the interior. The two residual bands vanish. For a planar incompressible shear, the spin is perpendicular to the plane and the strain cannot stretch that axis. Both cases provide simple tests. A transverse wave riding on a shear is different. Its local spin can be tilted by the much broader strain.

#### How do we keep the correction from feeding itself?

The solver already advects momentum and transports vortex particles. Adding a second full stretching update would double count part of that motion. An early experiment that returned the full cross-band residual increased late spin far too much in a free jet. The current correction keeps only the component that turns the local vorticity.

$$
\mathbf q_\perp=\mathbf q-\boldsymbol\omega
\frac{\mathbf q\cdot\boldsymbol\omega}{\max(\boldsymbol\omega\cdot\boldsymbol\omega,10^{-12})},
\qquad \mathbf A=C\,\Delta t\,h^2\mathbf q_\perp .
$$

Here $h$ is the smallest grid spacing. The potential has units of length squared per time. We cap its magnitude at the smaller of $0.04 h^2|\boldsymbol\omega|$ and $0.03 h^2/\Delta t$, fade it near the domain edge and average four cell values onto each edge. The staggered curl supplies the velocity increment $\delta\mathbf u=\nabla_h\times\mathbf A$. Each component uses two differences. Four potential samples bound the displacement along a single axis by $0.12h$ in one step. Zero timestep gives zero increment.

Shared edges make the divergence of that discrete curl vanish in open cells. There is a second useful property. Summation by parts on this open interior stencil gives

$$
\sum_f u_f\,\delta u_f=\sum_c \boldsymbol\omega_c\cdot\mathbf A_c .
$$

The right side vanishes to roundoff for the perpendicular update evaluated on the same field. This is a **first-order work check**. The finite step still contributes $\tfrac12|\delta\mathbf u|^2$. Advection, boundary masks, relaxation, WALE, vortex particles, coarse–fine exchange and pressure projection all affect energy. The identity does not imply exact energy conservation of the complete step. The update is an experimental numerical model. A grid-convergence study would be needed to establish how well it predicts physical transition.

[Wake::set_breakdown](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) leaves the generic solver unchanged until enabled. At positive gain the interaction potential takes the three scratch channels previously used for confinement. The fourth channel still carries the swirl magnitude for wake relaxation. The correction runs before the stress and pressure passes. With zero gain the previous confinement path remains available. The candle keeps confinement at zero.

#### An independent jet experiment

The [round-inlet test](../../../engines/impulse/compute/gpu/src/combustion/wake/inlet_tests.rs) emits a 0.20 s pulse into initially still air. It uses a radius of 0.1, peak speed 4.1, cell spacing 0.01 and 240 solver ticks per second, all in solver units. The two runs below use identical deterministic lip disturbances of amplitude 0.21 and no prescribed rolls. At tick 96 the inlet has been off for 0.20 s.

| Tick 96 diagnostic | Exchange off | Exchange gain 3.5 |
|---|---:|---:|
| Center of the advancing ring | 0.2803 | 0.2808 |
| Peak toroidal spin | 41.11 | 46.44 |
| Axial share of squared vorticity | 1.83% | 8.06% |
| Mean inward speed in the sample shell | 0.0396 | 0.0418 |

Axial spin increased while the ring traveled nearly the same distance. The lip perturbation seeds the instability. The test checks the development of three-dimensional motion without placing secondary eddies by hand. It cannot establish the turbulence spectrum of the candle footage. The [isolated GPU test](../../../engines/impulse/compute/gpu/src/combustion/wake/breakdown_tests.rs) additionally checks a planar shear, a transverse wave, finite forces, net impulse, discrete divergence and first-order work.

#### How the shot differs from the free jet

The [candle calibration](../../../apps/cinema/projects/morning/tealight/calibration.rs) keeps the three moving 40L modes as a short external drive. The return begins at 3.523 s, 30 ms later than 40L. The external roll window opens after 0.259 s and closes after 0.165 s more. Its end is 3.947 s. By the last nominal timestamp, 95/24 s, that extra forcing has stopped. Parent wind, the wake solve and particle transport continue.

A depth coordinate $\phi=(y-y_c)/a$ bends the center of each existing mode by

$$
(\delta x,\delta z)=Ba\left(\sin(3.1\phi)+0.22\sin(7.7\phi),\,0.52\sin(4.7\phi+0.7k)\right).
$$

Here $k$ is the mode index and $B=0.77$. The same spatial function is evaluated at shared corners for every solver step, with no random drawing per frame. It breaks spanwise symmetry. It remains prescribed, so a convincing camera match would still involve calibration.

A second change models unloading of the sheltered wick. Let $a_p$ denote the lagged pressure proxy from 40K and $d_p$ its instantaneous drive. The excess $e=\max(0,a_p-d_p)$ briefly increases vertical jet speed by $12e$ and adds $7ea_p$ to the permeability scale. Both terms are zero during increasing pressure when the lagged value is lower. We evaluate the drive **before** adding lift. The existing finite wick ledger limits the discharged tracer. These coefficients describe the photographed shot and have no independent pressure or temperature measurements behind them.

#### Did more vortices make the smoke more realistic?

Compare the same shot with the new curl correction switched off and on. At frame 95 the short-wave ratio rose from 0.0919 to 0.0991 and mean squared spin rose from 2,942 to 3,047 in solver units. The fraction of spin energy outside the viewing axis barely changed (82.66% to 82.60%). Most of the difference from 40L (60.07%) was already present in the control with the new inlet and release settings.

Now follow the aerosol. The final central slice had 26 upper rotational peaks versus 12 in 40L. Yet the sum of projected optical depth in the upper window fell from 447 to 240, while the whole window rose from 2,337 to 3,372. An eddy can turn clear air. To make it visible, tracer must reach it before it decays.

At threshold 16 the final whole-window intersection over union with the camera improved from 32.2% to 48.0%. Upper overlap fell from 31.3% to 25.2%. From frames 94 to 95 the simulated mask gained 896 pixels while the camera gained 4,828. These are changes in projected visibility, not measurements of gas volume. The comparison suggests testing vertical transport and the timing of entrainment before changing aerosol yield again.

### How does a vortex acquire visible smoke?

Imagine two neighboring parcels, one filled with aerosol and the other almost clear. A vortex can stretch and turn both. Only the first contributes appreciably to the smoke image. The missing link between rotational motion and visibility is **entrainment**, the uptake of surrounding fluid into a moving stream. In this shot, a rising stream can pull smoke sideways off the low ribbon and carry it upward. It can also dilute the smoke with clear air.

#### Start with the flux through a disk

Use a horizontal section of a locally vertical jet. Let $r$ measure distance from the centerline, $z$ height and $b$ the width. Take a Gaussian example with vertical velocity $w=W(z)\exp(-r^2/b^2)$. For constant density $\rho$ its volume flux $Q$ and vertical momentum flux $M$ are

$$
Q=2\pi\int_0^\infty rw\,dr=\pi b^2W,\qquad
M=2\pi\rho\int_0^\infty rw^2\,dr=\frac{\pi\rho}{2} b^2W^2.
$$

If $M$ stays constant while $b$ grows, $W$ falls as $1/b$ and $Q$ grows as $b$. Where does the extra air come from? Integrating incompressibility over a fixed radius $R$ gives

$$
\frac{dQ_R}{dz}=-2\pi R u_r(R,z).
$$

An increase in upward flux requires inward radial velocity at that radius. This is why the lab measures the velocity on **both** sides of a still-air experiment. A uniform sideways translation would fail the test.

#### Add momentum and let the gas draw in the aerosol

The [wake solver](../../../engines/impulse/gas/wake.wgsl) implements a reduced model of the returning puff. The Gaussian above motivates a spreading core. The GPU adds **vertical acceleration**, so the quantity we normalize here is force per unit height. Let $s=z-z_0>0$ and let $\boldsymbol{\ell}$ describe the horizontal slope of the axis.

$$
b=b_0+\alpha s,\quad
\mathbf d=\mathbf x_{xy}-\mathbf x_{0,xy}-s\boldsymbol{\ell},\quad
a_z=A R(t)\,S(s/b_0)\left(\frac{b_0}{b}\right)^2
\exp\left(-\frac{\mathbf d\cdot\mathbf d}{b^2}\right).
$$

$S$ is the cubic smoothstep clamped to $[0,1]$. Below the inlet the acceleration is zero. Above the ramp, integrating $a_z$ over an infinite horizontal plane gives $\pi b_0^2 A R(t)$ for every width. Finite boundaries, obstacles and the edge taper limit this identity on the actual grid. The calculation does not enforce conservation of total jet energy.

The shader samples the positive Z face of the staggered grid, applies $\Delta t\,a_z$ to the trial velocity and uses the existing pressure projection. In the interior its idealized form is

$$
\nabla^2\phi=\nabla\cdot\mathbf u^*,\qquad
\mathbf u^{n+1}=\mathbf u^*-\nabla\phi.
$$

Here $\phi$ is the pressure impulse divided by density. The transverse pressure gradients accelerate neighboring gas toward the rising core. The parent gas supplies thermal buoyancy. In the late 40M captures the wet-wick temperature had already fallen to about 293 K. The extra momentum represents a fitted jet deflection, with no additional heat or fuel source. The prescribed shear layer and the previously documented vortex interaction continue to operate.

#### When does the rising flow start?

In the [shot calibration](../../../apps/cinema/projects/morning/tealight/calibration.rs) the lagged pressure proxy $a_p$ follows the instantaneous drive $d_p$. The upward component of the local jet before the wick lift is $v_z$. Define

$$
R_* = S\left(\frac{(t-t_a)U}{D}\right)
\max\left([a_p-d_p]_+,\,a_p\,\mathrm{clamp}(v_z/10,0,1)\right),
\qquad
R^{n+1}=R_*+(R^n-R_*)e^{-\Delta t/0.018}.
$$

The clock starts at the fitted shear arrival $t_a$, with inlet diameter $D=0.332$ and speed $U=6\sqrt{1.31}$ in gas units per second. The response has an 18 ms time constant. Taking the larger signal avoids adding two estimates of the same returning impulse. The model can respond to upward turning before the pressure has completely decayed. The state resets on replay. The coefficients are shot parameters, not measurements of the photographed flow.

#### How can a sheet fold in depth?

A broad upward push alone tends to lift the ribbon as one piece. For a crosswind along the X axis, we also model a pair of streamwise vortices. Think of the two sides of the core rolling in opposite directions. One part of the sheet can rise while the center passes underneath it. From the camera, several heights can then appear at the same horizontal position.

The signed pair coefficient is $k$. The X component of a vector potential is

$$
\Psi_x=-kAR(t)d_y S(s/b_0)
\exp\left[-\left(\frac{d_x}{1.45b}\right)^2
-\left(\frac{d_y}{0.55b}\right)^2
-\left(\frac{s-1.55b_0}{1.25b_0}\right)^2\right].
$$

The correction is $(0,\partial_z\Psi_x,-\partial_y\Psi_x)$. With a negative coefficient the central sheet receives less upward acceleration and its flanks receive more. Shared edge values ensure that the two mixed differences cancel inside the grid. Summing the vertical correction over depth telescopes to the two boundary values. Walls and tapering can alter this result, so we still project the combined velocity. The pair is a model of unresolved turning in a crossflow, not a measurement of the filmed vortices.

#### Count layers without counting noise

The [band detector](../../../apps/cinema/validation/tealight_bands.py) uses the blue channel because the light smoke contrasts with a warm background. It smooths the image with eight passes of a separable three-tap binomial kernel (standard deviation 2 pixels). In each column it finds maxima above 16. A peak must drop by at least five code values on **each** side within 18 pixels, stopping at a higher peak. Repeating at three and eight gives a sensitivity check. A column with at least three peaks suggests overlapping layers. A single physical sheet can fold across the same column repeatedly, and different sheets may project to one peak. The count cannot determine the number of vortices.

#### Measure mass crossing a plane

The [marker integrator](../../../frameworks/athena/volume/mist.wgsl) samples the updated gas by midpoint advection with the existing correlated dispersion. Marker mass includes vapor and condensate. Condensation can change visibility without changing their sum.

For each consecutive pair of snapshots, match the slot and check that age advanced by $1/24$ s. Reused slots represent new parcels. For a horizontal plane at $z=1.03$ in gas coordinates, sum the masses above it and check

$$
M^{n+1}_{+}-M^n_{+}=m_\uparrow-m_\downarrow+m_{\text{new above}}-m_{\text{retired above}}.
$$

The [transfer analyzer](../../../apps/cinema/validation/tealight_entrainment.py) counts endpoint changes. A parcel that goes up and comes back within one frame is invisible to this measurement. The plane spans the domain, while the camera crop has perspective and finite lateral bounds. Compare turnover, marker inventory, optical depth and mask overlap separately.

### Why does a thin smoke sheet appear in bursts?

In a backlit plume a single column of the image can cross the same folded sheet several times. A new bright ridge can appear through advection, condensation or simple overlap along the viewing ray. A bright ridge by itself gives no measurement of vorticity. Phase 40O follows the release, the shape of the moving parcel and its phase composition separately.

#### A wet pore takes time to open

The [vent model](../../../apps/cinema/projects/morning/tealight/calibration.rs) receives the previous experiment's permeability demand $k$ during the returning puff. It transmits a base of at most $k_0=0.041$ immediately. The excess $q=\max(0,k-k_0)$ passes through two first-order stages in series,

$$
\dot x=(q-x)/\tau,\qquad \dot y=(x-y)/\tau .
$$

Each stage has time constant $\tau$ equal to half the requested mean delay. An isolated impulse has the unit-area response $t\exp(-t/\tau)/\tau^2$. This spreads a sudden opening into a gradual response. For a fixed input over one time step, let $u=\Delta t/\tau$. The exact update is

$$
x'=q+(x-q)e^{-u},\qquad
y'=q+\left[y-q+u(x-q)\right]e^{-u}.
$$

Use **old** $x$ on the right. Feeding $x'$ directly into the second stage would shift the pulse when the time step changes. Zero delay bypasses both stages.

A second input models the intermittent passage of shear structures past the exposed wick. Given relative gas speed $U$, jet diameter $D$ and a fitted dimensionless shedding frequency $St$, the convective phase advances by $2\pi St\,U\Delta t/D$. Sampling at the midpoint of the step gives an aperture

$$
a(\theta)=\frac{(1+\cos\theta)^2}{3/2},\qquad
k_{\rm eff}=\min(k,k_0)+y'\left[1+C\,s\,(a-1)\right].
$$

Here $s$ follows the greater of the instantaneous and lagged pressure proxies with a 24 ms relaxation and $C$ is a contrast from zero to one. The aperture is nonnegative and has unit mean over a cycle of uniform phase. That property does **not** guarantee equal total discharge under varying pressure. The [wick solver](../../../engines/impulse/gas/wax.wgsl) still applies the resulting rate to its finite residue inventory. A stopped puff can leave more material in the wick.

#### A curved material line needs a second difference

The [marker shader](../../../frameworks/athena/volume/mist.wgsl) separates the birth distribution into two narrow layers across the wet tip. The same stratified samples carry the same mass per release step. A signed tilt shared by the batch follows the convective phase. This is an effective source model for an unresolved wick. Once released, every sample follows the simulated velocity.

Let $\mathbf d$ be the old tangent offset of a child from its parent and $\mathbf u_-,\mathbf u_0,\mathbf u_+$ the velocities sampled at the two ends and the midpoint. The two differences have distinct meanings.

$$
\mathbf v_{\rm stretch}=\tfrac12(\mathbf u_+-\mathbf u_-),\qquad
\mathbf v_{\rm bend}=\tfrac12(\mathbf u_++\mathbf u_-)-\mathbf u_0.
$$

A uniform translation cancels in both differences. Under linear shear the second difference vanishes. In a curved velocity field the ends can move together relative to the middle. The GPU accumulates this second difference over time, projects away its component along the stretching axis and relaxes the result at 28 per second. The bow $\mathbf b$ is bounded to 0.42 voxel in grid coordinates. Both endpoints are stored for shutter interpolation.

With each side carrying fraction $f$ of the parent's integer mass, place the samples at offsets

$$
-2f\mathbf b,\qquad -\mathbf d+(1-2f)\mathbf b,\qquad
+\mathbf d+(1-2f)\mathbf b.
$$

Multiplying by weights $1-2f,f,f$ gives zero mean offset. The implementation uses the rounded side mass to compute $f$. The spatial kernel narrows along compression by adding a positive semidefinite term proportional to $(0.48 I-H)^2$ to its metric, where $H$ is the symmetric strain history. The kernels are normalized independently before clipping at open boundaries. Finite voxel sampling still limits the smallest visible fold.

#### Dilution can leave vapor behind

A dilute parcel may have too little total material for all of it to stay condensed. A practical reduced model estimates a local concentration $c$ using cloud-in-cell scatter and gather on an $80\times32\times48$ lattice. Both phases contribute to $c$. A marker that is about to be recycled contributes nothing. New births enter the estimate at the following step. The [GPU driver](../../../frameworks/athena/volume/mist.rs) clears and reuses optical scratch memory for this operation, separately for each replay bank.

Let $m$ be the fraction of the wake exposed to fresh air. The bulk model uses $\dot m=(1-m)p/0.075$, where $p$ is the larger pressure proxy in the return flow. For effective saturation concentration $c_s$ and the prior thermal equilibrium fraction $L_T$, use

$$
L_*=\min\left(L_T,\,\max(0,1-m c_s/\max(c,\epsilon))\right).
$$

The existing condensation and evaporation rates relax the liquid fraction toward $L_*$. Gas advection, boundary exits and marker replacement affect the airborne inventory. Changing phase alone conserves the sum of vapor and condensate. The saturation value is fitted in solver units. The model does not solve a species energy equation or recover a measured vapor pressure.

## 9. Verification and exercises

Run from the workspace root. The second and third commands require a compute adapter.

~~~sh
cargo test --locked --release -p athena-impulse --lib airflow::
cargo test --locked --release -p impulse-fields --lib combustion::wake -- --include-ignored --nocapture --test-threads=1
cargo test --locked --release -p athena --features rt --lib volume:: -- --include-ignored --test-threads=1
~~~

[CPU tests](../../../engines/impulse/airflow/tests.rs) check pulse timing, superposition, steady jet momentum, entrainment, fan swirl, wall damping and fractional geometry. [GPU tests](../../../engines/impulse/compute/gpu/src/combustion/wake.rs) compare staggered samples against the CPU field, check zero normal flow on closed faces and compare flux imbalance before and after projection. For the photographed validation scene, follow the [tea-light guide](../../../showcase/tealight/README.md).

### Lab A · Verify a solution you already know

On $[0,1]^3$, set $\phi=\sin(\pi x)\sin(\pi y)\sin(\pi z)$. This pressure vanishes on the boundary and satisfies $-\nabla^2\phi=3\pi^2\phi$. Feed the analytical right-hand side to the solver. Compare its output with the sampled analytical solution using a relative Euclidean norm. Use a stricter solve tolerance of $10^{-4}$ and a budget of 42 PCG iterations to separate linear-solve error from discretization error.

### Lab B · Move a wave without changing its shape

Give the gas unit X velocity and a transverse component $u_y=0.2+0.15\sin(2\pi x)$. Transport it a quarter wavelength at Courant number 0.5. The exact solution shifts the sine by 0.25. Compare samples over whole wavelengths away from boundaries. At constant density, the signed sum of transverse velocities is proportional to momentum there. Also check the minimum and maximum. A correct mean alone can hide numerical blur.

| Resolution | Lab A pressure relative error | PCG iterations | Lab B velocity RMS error | Relative transverse momentum drift |
|---|---:|---:|---:|---:|
| 12 | 0.005731 | 7 | 0.005079 | $1.76\times10^{-7}$ |
| 24 | 0.001429 | 9 | 0.001374 | $6.48\times10^{-8}$ |
| 48 | 0.000357 | 13 | 0.000389 | $1.72\times10^{-7}$ |

Resolution means intervals per axis in Lab A and cells per wavelength in Lab B. These values are from one local GPU run. Estimate an observed order by $p=\log_2(E_h/E_{h/2})$. The pressure errors give about 2.0. The wave errors give about 1.9 and 1.8. Neither experiment establishes the order of the full candle simulation.

### Lab C · Measure the pressure projection around a wall

In the cut-face benchmark, compute the RMS of the weighted flux imbalance over interior cells before and after projection. In the previous twelve-sweep Jacobi run, the ratio was 0.7642. With the new solver it was 0.01934 after 11 PCG updates. The target was 0.025. One PCG update includes a V-cycle and reductions and costs more than a Jacobi sweep. Measure wall-clock cost separately from error reduction. The number is specific to this benchmark. Measure the true residual separately on production ticks before assuming the same ratio for every frame.

**Exercise.** Lower the PCG budget to two iterations, rerun Lab C and inspect the reported residual. Then restore the original budget, halve the grid spacing in Lab A and compare the change in discretization error. Which error did changing the iteration count actually affect?

### Lab D · Test the closure without a renderer

Run the [LES tests](../../../engines/impulse/compute/gpu/src/combustion/wake/les_tests.rs) directly with

```sh
cargo test --locked --release -p impulse-fields --lib combustion::wake::les_tests -- --include-ignored --nocapture --test-threads=1
```

**Grid dependence.** Start with $v(x)=\sin(2\pi x)$, $u=w=0$. Apply just the Smagorinsky stress for 0.005 s. Compute the decrease in mean kinetic energy per second over whole wavelengths away from boundaries. For this field, the continuous dissipation is $(C_s\Delta)^2\langle|\partial_x v|^3\rangle$. Doubling the resolution should reduce it by a factor approaching four.

| Cells per wavelength | Energy loss per second | Previous / current |
|---:|---:|---:|
| 16 | 0.009932 | — |
| 32 | 0.002593 | 3.83 |
| 64 | 0.000657 | 3.95 |

**A deliberately severe wall test.** Separate moving gas and still gas with a blocked X face. Give the adjacent face a quarter opening. Choose a long 0.05 s timestep to exercise the viscosity cap. Both closures kept the quiet half unchanged and preserved heat exactly. The largest absolute change in the domain mean of any velocity component was below $1.3\times10^{-10}$ in this local run.

| Model | Final / initial kinetic energy | Cells at the cap out of 163,840 |
|---|---:|---:|
| Smagorinsky | 0.896886 | 72,921 |
| WALE | 0.898523 | 68,345 |

These counts apply only to this stress test. The production shot does not read back the viscosity field.

**Now restore the other operators.** Drive one localized roll in a 256 × 80 × 16 wake for five ticks. Sum half the squared face speeds over the grid, using unit face masses. The final pressure solve converged in two updates for all six cases.

| Confinement scale | Off | Smagorinsky | WALE |
|---|---:|---:|---:|
| 0 | 0.313835 | 0.313808 | 0.313805 |
| 1 | 0.350852 | 0.350817 | 0.350805 |

Turning on confinement changes the resolved energy by about 12% here. Switching from no closure to WALE changes it by less than 0.02%. A larger effect in one experiment does not establish the same ranking in a reacting plume. It does show why measuring confinement separately matters.

**Exercise.** Use the simple shear from section 6. Predict the two viscosities before running the test. Then halve the time step in the wall test, advance twice and compare the number of capped cells and the energy loss. Keep the total elapsed time fixed.

### Lab E · Verify particle transfer, replay and circulation

Run the [vortex tests](../../../engines/impulse/compute/gpu/src/combustion/wake/vortex.rs) on a compute adapter.

```sh
cargo test --locked --release -p impulse-fields --lib combustion::wake::vortex -- --include-ignored --nocapture --test-threads=1
```

1. **Translation and deformation.** Set $\Delta x=0.125$, $u_x=1$ and $\Delta t=0.0625$. The vortex should move half a cell with constant spin. Next use the affine example in section 6. Sum the integer deposits over the entire transfer grid and compare each component with its rounded analytical prediction. This tests signed transfer separately from velocity recovery.
2. **Velocity recovery.** Place one positive Z vortex off center in an otherwise stationary anisotropic grid. Set the heat channel to 0.75. After the curl update, test for nonzero velocity, unchanged heat and small discrete divergence. One GPU run gave peak absolute X velocity 0.0474993 and maximum interior absolute divergence $2.98\times10^{-8}$ before pressure projection.
3. **Dye at a wall.** Carry a passive sample four cells in a single tick toward a plane of blocked faces. The sample must retire before crossing the wall. Its last stored position should still be on the starting side.
4. **Repeatability.** Reset the same uniform inflow with one localized roll, advance four ticks and compare floating-point values on the same GPU. Repeat with tracer readout disabled. The velocity arrays were identical in both checks.

**What happens when confinement and vortex particles are combined?** The following controlled experiment uses WALE, a uniform X velocity of 0.5 and a 256 × 80 × 16 grid. It varies only confinement and the particle path. The uniform background contributes $327680\times 0.5^2/2=40960$ to the sum of kinetic energies with unit face masses. Subtract this baseline to make the much smaller differences visible. The result includes any cross term with the mean flow.

| Confinement scale | Grid only | Grid plus vortex particles |
|---|---:|---:|
| 0 | 0.242719 | 0.205576 |
| 1 | 0.276314 | 0.235404 |

Particle feedback reduced the energy above baseline in this experiment. Consider a newly forced roll. The old particles initially carry less spin than the newly driven grid. Their residual opposes part of that rise. Later, if the grid loses a roll faster than particles do, the correction can act in the other direction. This sign change is a reason to measure the effect rather than assuming that adding particles always amplifies turbulence.

**Exercise.** Set the feedback rate to zero, leave transport enabled and repeat the experiment. Predict what should happen to the velocity and to the particle history separately. Then shorten the memory by doubling the relaxation rate. Compare the resulting velocity to the grid-only case.

### Lab F \u00b7 Move a refinement boundary without creating sources

Run the [refinement tests](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement.rs) on a compute adapter.

~~~sh
cargo test --locked --release -p impulse-fields --lib combustion::wake::refinement -- --include-ignored --nocapture --test-threads=1
~~~

1. **Allocation.** Move an isolated concentration peak, reduce it through the hysteresis band, then oversubscribe a 75-slot pool. Verify priority, uniqueness and that the retired blocks disappear. Compare a fresh block with a previously active one at the same indicator value.
2. **Transport.** Use unequal parent widths of 1/64, 1/128 and 1/32. Sum the four child velocities on each parent face and divide by four. Average the eight heat samples. Recompute divergence from all six faces of each child and subtract its parent value. Compare a transported field with a fresh reconstruction to check that history survives changes of slot.
3. **Obstacles and replay.** Put a wall across the fine region. Check for invalid fine samples where the wall cuts a cell. Reset the history and repeat the same input to test deterministic replay.

In the GPU run over 9,600 parent cells the maximum absolute face-average error was $2.98\times10^{-8}$ in velocity units. The heat mean error was $2.38\times10^{-7}$ and the divergence difference was $3.81\times10^{-6}$ per second. Small differences here demonstrate consistency between levels. The parent solve can still have a nonzero divergence residual.

**Exercise.** Keep the concentration threshold fixed and halve the slot budget. Plot the number of denied blocks by priority. Does a lower particle visibility change the places that receive fine cells? To isolate the effect of the transport solver, hold the condensation law fixed as well as the aerosol yield.

### Lab G \u00b7 Check both directions of the coupling

Use the same command as Lab F. The [coupled regression](../../../engines/impulse/compute/gpu/src/combustion/wake/refinement.rs) first transports a uniform field, then imposes transverse sine waves in two velocity components. Move the indicator from x = 32 to 36 to 40. Replay the sequence after clearing history. Finally disable feedback and compare the projected parent velocities.

| Check | Observed result on the test adapter |
|---|---:|
| Active parents checked per sample | 3,264 |
| Maximum absolute face-average error | $2.98\times10^{-8}$ |
| Maximum mean thermal error | $1.19\times10^{-7}$ |
| Maximum child divergence difference from its parent | $7.99\times10^{-6}$ per second |
| Largest parent velocity change versus uncoupled wake | 0.01603 gas units per second |
| Reset and replay of projected parent velocities | Identical |

The last two checks answer different questions. Disabling the return path should change a nonuniform flow. Resetting and replaying the same coupled calculation should reproduce it. A perfectly uniform flow should survive either path. Small divergence differences alone would also be possible with the one-way 40G scheme.

Run the source and aerosol checks separately.

~~~sh
cargo test --release --locked -p athena-impulse --lib airflow
cargo test --release --locked -p impulse-fields --lib source_faces_match_cpu -- --include-ignored
cargo test --release --locked -p athena --features rt --lib shear_dispersion -- --include-ignored
~~~

The [ring test](../../../engines/impulse/airflow/tests.rs) integrates the signed axial volume flux in three planes and checks the numerical divergence of a tilted ring. The face test compares the CPU source and the GPU field before projection. The [dispersion test](../../../frameworks/athena/volume/mist.rs) uses marker pairs at the same point in stationary gas and in shear. It checks deterministic replay, opposite velocity increments in equal conditions and unchanged mass.

**Exercise.** Repeat the close-up at three dispersion strengths. Keep the source, lighting, shutter, exposure and optical coefficient fixed. Plot coverage at several thresholds. Then hold transport fixed and vary the opacity multiplier alone. Which experiment changes the passive tracer logs? Why can a larger visible area coincide with a smaller peak intensity?

### Lab H · Does the vortex keep moving after the inlet stops?

Run the [isolated experiment](../../../engines/impulse/compute/gpu/src/combustion/wake/inlet_tests.rs) on a compute device. The first command exercises the CPU sources. The second includes a normally ignored GPU test. To capture the signed sections used in the figure, set `$env:IMPULSE_JET_SLICE = "1"` before running it.

~~~powershell
cargo test --release --locked -p athena-impulse --lib airflow::
cargo test --release --locked -p impulse-fields --lib inlet_tests -- --include-ignored --nocapture --test-threads=1
~~~

To regenerate the illustration, save the test log and pass it to the [section plotter](jet_section.py). The diagnostic evaluates each curl component at a shared staggered edge before averaging the adjacent edges onto the central plane. The diverging scale clips at ±40 per second so the later structures remain visible. Numerical peak values in the table use the full range.

~~~powershell
$env:IMPULSE_JET_SLICE = "1"
cargo test --release --locked -p impulse-fields --lib inlet_tests -- --include-ignored --nocapture --test-threads=1 *> target/jet.log
python docs/physics/airflow/jet_section.py target/jet.log target/jet.svg
Remove-Item Env:IMPULSE_JET_SLICE
~~~

The grid has 256 × 80 × 52 cells with spacing 0.01 and 240 steps per second. The axis points along +X. A single pulse starts at x = −0.01, with radius 0.10, width 0.022, length 0.10, speed 4.1 and duration 0.20 s. Begin in still gas with WALE, no prescribed circulation, no confinement, no particles and no heat input. Compare a smooth lip with a perturbed one. Check the GPU face velocities against the CPU profile before projection.

Begin measuring at x = 0.12, beyond the end of the slab at x = 0.09. Average each pair of opposite faces to recover the cell velocity and take centered differences. Within radius 0.21, weight each cell's x coordinate by the square of its positive azimuthal curl. Dividing the weighted sum by the sum of weights gives the rotation centroid. Also divide the sum of squared axial curl by the sum of squared curl magnitudes. The two measurements separate translation from tilting.

| Time (s) | Centroid (x) | Peak positive azimuthal curl (1/s) | Axial share | Inward speed | Outward speed |
|---|---:|---:|---:|---:|---:|
| 0.20 | 0.1747 | 79.41 | 0.19% | 0.0323 | 0.0922 |
| 0.30 | 0.2352 | 53.21 | 0.92% | 0.0478 | 0.0603 |
| 0.40 | 0.2803 | 41.11 | 1.83% | 0.0396 | 0.0434 |

These readings come from the perturbed run. At 0.40 s the smooth control reached x = 0.2802 with an axial share of 1.48%. The perturbation increased the axial share with very little effect on travel distance. In the annulus from 0.14 to 0.16, average the positive and negative parts of radial speed separately over all sampled cells. Both are nonzero. This shows exchange across the shell, even while the net signed velocity there is outward. A true entrained mass measurement would require tracking ambient fluid or integrating flux on a moving boundary.

**Exercise.** The centroid travels 10.56 cells in 0.20 s after shutoff. Estimate its mean speed and compare it with the imposed peak of 4.1. Repeat with zero perturbation. Does the center still move? Does the axial fraction rise as quickly? A moving torus can exist in axisymmetric flow, even when axial curl is almost zero.

### Lab I · Trace a missing fold from the wick to the sensor

Use the repository root, an RT-capable GPU, Python with NumPy and FFmpeg. Start in a clean shell. Budget about 3 GB of scratch space per captured sequence. Diagnostic readbacks deliberately synchronize the GPU, so disable them for performance measurements.

~~~powershell
cargo build --locked --release -p athena-cinema --features rt --bin cinema
$env:ATHENA_TEA_CALIBRATION = "40j"
$env:ATHENA_TEA_DIAGNOSTICS = "target/tea/observed"
target/release/cinema.exe study tealight 95..96 768 192 target/tea/observed-image halton 120 3.2 auto
python apps/cinema/validation/tealight_transport.py target/tea/observed target/tea/report/fields

$env:ATHENA_TEA_DIAGNOSTICS = "target/tea/control"
$env:ATHENA_TEA_DISPERSION = "0"
target/release/cinema.exe study tealight 95..96 768 192 target/tea/control-image halton 120 3.2 auto
python apps/cinema/validation/tealight_transport.py target/tea/control target/tea/report/no-dispersion
python apps/cinema/validation/tealight_transport_pair.py target/tea/report target/tea/observed target/tea/control
Remove-Item Env:ATHENA_TEA_DIAGNOSTICS
Remove-Item Env:ATHENA_TEA_DISPERSION
Remove-Item Env:ATHENA_TEA_CALIBRATION
~~~

Seeking to frame 95 advances through all 28 capture times. These commands render only the final image per take. To compare playback, use a full 96-frame 768 × 432 production movie at 24 fps and the original normal-speed camera video described above. The [decoder](../../../apps/cinema/validation/tealight.py) selects the nearest camera timestamp starting at camera frame 360. The [viewer](../../../apps/cinema/validation/tealight_transport_view.py) reads the same files as the comparison tool. Put the movie at `target/tea/report/playback.mp4` and set `$camera` to the local reference file.

~~~powershell
$report = "target/tea/report"
python apps/cinema/validation/tealight_transport_compare.py "$report/fields" "$report/playback.mp4" $camera --output "$report/masks.csv"
python apps/cinema/validation/tealight_transport_view.py $report $camera
python -m unittest discover -s apps/cinema/validation -p "test_tealight_transport.py"
~~~

Open `explore.html` in the report directory. Step through frames 91–95 and locate the teal and amber regions above the dashed line.

| Output | What to inspect |
|---|---|
| `history.csv` | Circulation, marker inventory, drift speed and optical totals per tick sampled at 24 fps |
| `contours.csv` | Persistent tracer-loop IDs, velocity, circulation, perimeter and largest edge |
| `cores.csv` | Short-lived swirl tracks, distance to the nearest opposite sign and closing speed |
| `cohort.csv` | The surviving or already born members of the final upper-window group at earlier times |
| `NNN.npz` | Projected raw and condensed mass, deposited signal, optical depth and signed planar swirl |
| `paired.csv` | [Paired wake and optical differences](../../../apps/cinema/validation/tealight_transport_pair.py) |
| `masks.csv` | Thresholded coverage, centroids, overlap and missed pixels at three optical depths |

**Exercise.** Compare a vortex track with a nearby material contour. Do their centers separate as the contour stretches? Then check whether the missing camera pixels coincide with empty marker bins, low condensed fraction or small optical depth. Try this in multiple frames before proposing a change to the source or lighting.

### Lab J · Calibrate a return puff and replay the same gas

Start with a clean environment. Use the build, Python and GPU requirements in Lab I. Keep at least 6 GB of temporary space free for the two captures. The [shot controls](../../../apps/cinema/projects/morning/tealight/calibration.rs) apply to the finite inlet path.

| Variable | Default in 40K | Meaning |
|---|---|---|
| `ATHENA_TEA_CALIBRATION` | `40k` | Select `40j` for the pre-calibration pressure and wind law. Clear other overrides first. |
| `ATHENA_TEA_JET_TIMING` | `-0.053,-0.017` | Second and third onset offsets in seconds, bounded to ±0.12. |
| `ATHENA_TEA_PITCH` | 0.17 | Vertical slope of the return, from −0.6 to 0.6. |
| `ATHENA_TEA_MOMENTUM` | 1.11 | Nominal momentum ratio from 0.25 to 2.25. |
| `ATHENA_TEA_VENT_LAG` | 0.042 | Response time in seconds, from 0.005 to 0.15. |
| `ATHENA_TEA_STRIPPING` | 3.55 | Pressure multiplier gain from 0 to 8. |
| `ATHENA_TEA_AIRFLOW` | `0.15,-0.04,-0.65,-0.33,-0.32` | Parent wind corrections. |
| `ATHENA_TEA_REBOUND` | 0.46 | Short horizontal return scale. |
| `ATHENA_TEA_REPLAY_DRIVER` | Unset | Allocate the reference bank with this dispersion coefficient in [0, 1]. |
| `ATHENA_TEA_DISPERSION` | 0.76 | Coefficient of the observed bank. |

**Run the controls.** The following commands advance the entire shot through frame 95 while rendering just the last frame. Both diagnostic sequences still include frames 68–95.

~~~powershell
cargo build --locked --release -p athena-cinema --features rt --bin cinema
$root = "target/tea/phase40k"
$env:ATHENA_TEA_CALIBRATION = "40k"
$env:ATHENA_TEA_DIAGNOSTICS = "$root/reference"
target/release/cinema.exe study tealight 95..96 768 192 "$root/on" halton 120 3.2 auto
$env:ATHENA_TEA_REPLAY_DRIVER = "0.76"
$env:ATHENA_TEA_DISPERSION = "0"
$env:ATHENA_TEA_DIAGNOSTICS = "$root/frozen"
target/release/cinema.exe study tealight 95..96 768 192 "$root/off" halton 120 3.2 auto
python apps/cinema/validation/tealight_transport.py "$root/reference" "$root/fields"
python apps/cinema/validation/tealight_transport.py "$root/frozen" "$root/no-dispersion"
python apps/cinema/validation/tealight_transport_pair.py $root "$root/reference" "$root/frozen"
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS, Env:ATHENA_TEA_DISPERSION, Env:ATHENA_TEA_REPLAY_DRIVER
~~~

Inspect `paired.csv` before attributing a difference to the marker model. It reports the relative Euclidean difference of the three stored wake velocity channels. Also compare the two `history.csv` files. The wick budget should agree even while the optical area changes.

**Inspect the replay.** Follow Lab I with `$report = $root` to supply `playback.mp4`, the original camera path and `masks.csv`. Generate the viewer with the current phase label.

~~~powershell
python apps/cinema/validation/tealight_transport_view.py $root $camera --phase 40K
~~~

**Repeat the parameter search.** Supply a directory of synchronized reference PNGs named `076.png` through `095.png` at 768 × 432. For this shot the source index for frame $n$ is $360+\operatorname{round}(n\,30000/(1001\cdot24))$. The [playback decoder](../../../apps/cinema/validation/tealight.py) uses the same camera alignment. The preview script clears inherited tea-light controls in its child processes and renders the eight settings sequentially. With existing previews, omit the sweep option and pass their folders after the reference directory.

~~~powershell
python apps/cinema/validation/calibrate_tealight.py $reference --cinema target/release/cinema.exe --sweep "$root/previews"
python -m unittest discover -s apps/cinema/validation -p "test_tealight_calibration.py"
cargo test --release --locked -p athena-cinema --features rt --bin cinema calibration::tests
cargo test --release --locked -p athena --features rt --lib frozen_driver -- --include-ignored
~~~

**Exercise.** Vary the pressure lag at fixed momentum and plot the cumulative released tracer alongside the center of the upper cohort. Next vary momentum while keeping the lag fixed. Compare which parameter moves the center and which changes the onset of visible smoke. Check the earlier x = 250 crossing before accepting a new fit.

### Lab K · Separate the roll from particle dispersion

Use the build and reference movie from Lab I. To reproduce the previous work, explicitly select `40k` for Lab J or `40j` for Lab I. Select `40l` explicitly for this experiment. The camera is used only during comparison. All times refer to the physical solver clock.

| Variable | 40L default | Role |
|---|---:|---|
| `ATHENA_TEA_ROLL_GAIN` | 1.21 | Signed strength $G$ of the leading roll. Set to zero to remove all three modes. |
| `ATHENA_TEA_ROLL_DELAY` | 0.235 | Delay $t_d$ in seconds after the third puff starts |
| `ATHENA_TEA_ROLL_HEIGHT` | 0.454 | Leading height $H$ above the tip at unit travel |
| `ATHENA_TEA_ROLL_TRAVEL` | 0.404 | Convective speed fraction $c$ |
| `ATHENA_TEA_ROLL_RATIO` | 0.72 | Strength ratio $r$ for the lower mode |
| `ATHENA_TEA_SECONDARY` | −1.5 | Signed multiplier for the smaller trailing roll |
| `ATHENA_TEA_ANISOTROPY` | 0.98 | Strength of the deformation tensor, in [0, 1] |
| `ATHENA_TEA_DISPERSION` | 0.61 | Strength of the stochastic velocity, in [0, 1] |
| `ATHENA_TEA_OBSERVER_ANISOTROPY` | Same as driver | Override the tensor strength in the observer after attaching a replay driver |

An explicit `ATHENA_TEA_ROLLS` selects the historical six modes instead of the moving modes. Start with no inherited tea-light controls. The following PowerShell commands render a single image for each take and record all 28 field snapshots. Reserve at least 6 GB for the temporary captures.

~~~powershell
$root = "target/tea/phase40l"
$env:ATHENA_TEA_CALIBRATION = "40l"
$env:ATHENA_TEA_DIAGNOSTICS = "$root/reference"
target/release/cinema.exe study tealight 95..96 768 192 "$root/primary" halton 120 3.2 auto

$env:ATHENA_TEA_REPLAY_DRIVER = "0.61"
$env:ATHENA_TEA_OBSERVER_ANISOTROPY = "0"
$env:ATHENA_TEA_DIAGNOSTICS = "$root/frozen"
target/release/cinema.exe study tealight 95..96 768 192 "$root/control" halton 120 3.2 auto
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS, Env:ATHENA_TEA_REPLAY_DRIVER, Env:ATHENA_TEA_OBSERVER_ANISOTROPY

python apps/cinema/validation/tealight_transport.py "$root/reference" "$root/fields"
python apps/cinema/validation/tealight_transport.py "$root/frozen" "$root/isotropic"
python apps/cinema/validation/tealight_transport_pair.py $root "$root/reference" "$root/frozen" --observer isotropic
cargo test --release --locked -p athena --features rt --lib shear_dispersion -- --include-ignored
cargo test --release --locked -p athena-cinema --features rt --bin cinema calibration::tests
~~~

In `paired.csv`, `on` and `off` refer to anisotropy for this experiment. Both banks keep the same scalar dispersion. Confirm that the relative wake difference vanishes before comparing their optical-depth footprints. The [driver](../../../frameworks/athena/volume/mist.rs) snapshots its anisotropy before the observer override. This prevents a different marker distribution from changing which gas cells receive refinement.

To build the viewer, follow Lab I with `$report = $root` to supply the full 96-frame 40L `playback.mp4`, the reference path `$camera` and `masks.csv`. Then run

~~~powershell
python apps/cinema/validation/tealight_transport_view.py $root $camera --phase 40L
~~~

Measure upper and whole-window overlap separately with the [mask analyzer](../../../apps/cinema/validation/tealight_rollup.py). Set `$baseline` to the 40K movie. Horizontal spread is the population standard deviation of visible pixel centers. An empty mask has no center. The tool leaves the corresponding CSV entry empty.

~~~powershell
python apps/cinema/validation/tealight_rollup.py $baseline "$root/playback.mp4" $camera --output "$root/rollup.csv"
~~~

**Exercise.** Set `ATHENA_TEA_SECONDARY=0` in a separate run. Inspect the smaller fold near the wick. Then disable all three modes with `ATHENA_TEA_ROLL_GAIN=0` while keeping the same dispersion and release. This tests the forcing separately from the observer comparison. To study spontaneous turbulence, start from the unforced case and vary grid spacing and inlet perturbation. Look for persistence over multiple frames and depth slices.

### Lab L · Test three-dimensional breakdown

Use the same build, Python environment and camera alignment as Labs I–K. Start with a clean environment. Explicitly set `ATHENA_TEA_CALIBRATION=40l` to reproduce the prior experiment. Set `ATHENA_TEA_CALIBRATION=40m` explicitly for this experiment. An analytic jet uses the historical path.

| Variable | Default | Range and meaning |
|---|---:|---|
| `ATHENA_TEA_EXCHANGE` | 3.5 | 0 to 8. Set to zero to disable the multiscale curl update. |
| `ATHENA_TEA_BEND` | 0.77 | 0 to 1. Set to zero for an unbent external roll. |
| `ATHENA_TEA_SHEAR_DURATION` | 0.165 | 0.09 to 0.32 seconds. Duration of the fitted roll forcing. |
| `ATHENA_TEA_RELIEF` | 7 | 0 to 10. Additional permeability under a falling drive. |
| `ATHENA_TEA_LIFT` | 12 | 0 to 16 gas units per second. Lift scale during unloading. |

The return uses timing offsets `-0.053,0.013`, pitch 0.20, momentum ratio 1.31, lag 0.057 s, stripping gain 6.6 and rebound 0.61. Parent airflow corrections are `0.15,-0.04,-0.65,0.35,0.01`. The six roll parameters in Lab K become 1.84, 0.259, 0.535, 0.43, 0.44 and −1.45 in table order. Scalar dispersion drops to 0.22 while anisotropy stays at 0.98. A version comparison therefore includes changes in timing, release and particle transport.

**Isolate the solver first.** These GPU tests exercise the actual production compute kernels.

~~~powershell
cargo test --release --locked -p impulse-fields --lib breakdown_tests -- --include-ignored --nocapture
cargo test --release --locked -p impulse-fields --lib inlet_tests -- --include-ignored --nocapture
cargo test --release --locked -p athena-cinema --features rt --bin cinema calibration::tests
python -m unittest discover -s apps/cinema/validation -p "test_tealight_breakdown.py"
~~~

**Compare two shots.** Render just the final frame while capturing the preceding field history. Reserve about 6 GB of scratch space for both takes. Each analysis uses the final six timestamps. Set `$camera` to the local normal-speed reference as in Lab I.

~~~powershell
$root = "target/tea/phase40m"
foreach ($phase in @("40l", "40m")) {
    $env:ATHENA_TEA_CALIBRATION = $phase
    $env:ATHENA_TEA_DIAGNOSTICS = "$root/$phase/raw"
    target/release/cinema.exe study tealight 95..96 768 192 "$root/$phase/image" halton 120 3.2 auto
    python apps/cinema/validation/tealight_breakdown.py "$root/$phase/raw" "$root/$phase/structure.csv"
    python apps/cinema/validation/tealight_transport.py "$root/$phase/raw" "$root/$phase/fields"
}
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS
~~~

The [3D analyzer](../../../apps/cinema/validation/tealight_breakdown.py) collocates the staggered face components in an interior slab above the cup. It measures mean squared spin, the share in the X and Z components, the squared one-cell versus two-cell curl difference divided by total squared spin, the signed stretching rate and the RMS cross-band contribution to enstrophy production. The last two measures use the resolved field, before the perpendicular projection used to construct the additional correction. The one-cell versus two-cell ratio is a scale indicator. It is sensitive to discretization and does not replace an energy spectrum.

For a matched gas control, keep the 40M shot settings and repeat with the exchange disabled. The capture start limits readback to six snapshots. The solver still advances from the original initial condition.

~~~powershell
$env:ATHENA_TEA_CALIBRATION = "40m"
$env:ATHENA_TEA_DIAGNOSTICS = "$root/control/raw"
$env:ATHENA_TEA_DIAGNOSTICS_FROM = "90"
$env:ATHENA_TEA_EXCHANGE = "0"
target/release/cinema.exe study tealight 95..96 768 192 "$root/control/image" halton 120 3.2 auto
python apps/cinema/validation/tealight_breakdown.py "$root/control/raw" "$root/control/structure.csv"
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS, Env:ATHENA_TEA_DIAGNOSTICS_FROM, Env:ATHENA_TEA_EXCHANGE
~~~

Compare the complete time series. For a separate test, set `ATHENA_TEA_ROLL_GAIN=0` to remove all three prescribed rolls. Never infer the effects of one coefficient from the 40L-to-40M version comparison alone.

**Compare playback.** Supply a full 96-frame 40M movie as `$root/40m/playback.mp4` and a matching 40L movie as `$root/40l/playback.mp4`. A single frame from the field test cannot substitute for either movie.

~~~powershell
python apps/cinema/validation/tealight_rollup.py "$root/40l/playback.mp4" "$root/40m/playback.mp4" $camera --output "$root/40m/rollup.csv"
python apps/cinema/validation/tealight_transport_compare.py "$root/40m/fields" "$root/40m/playback.mp4" $camera --output "$root/40m/masks.csv"
python apps/cinema/validation/tealight_transport_view.py "$root/40m" $camera --phase 40M --baseline-fields "$root/40l/fields"
~~~

Check upper and whole-window overlap at several thresholds. Compare the rate of growth before and after the visible sheet opens. A mask can grow by moving a wide diffuse region just above the threshold without producing any of the sharply folded ridges visible in the camera.

### Lab M · Track mass across the upper plume

Start with a clean environment and the release build in Lab I. Select the finite inlet. Set `ATHENA_TEA_CALIBRATION=40n` to reproduce this lab. The parent buoyancy and wake flow remain active in both cases. The 40N shot also strengthens the existing lower roll. Its signed amplitude is $-0.66$ times that of the upper one. The two roles are different. The new streamwise pair folds the sheet through depth, and the existing lower roll turns it in the XZ plane.

Use three runs to separate these effects.

1. Start with `ATHENA_TEA_CALIBRATION=40m` for the old wake.
2. Set `ATHENA_TEA_CALIBRATION=40n` and `ATHENA_TEA_ROLL_RATIO=0.44` for entrainment with the old shear settings. With this setup `ATHENA_TEA_ENTRAINMENT=0` removes both new accelerations.
3. Keep the 40N calibration selected, clear the roll and entrainment overrides and run 40N with its new lower roll. Compare the second run with the third before crediting any change in sheet separation to the rising core.

| Environment variable | Default | Effect |
|---|---:|---|
| `ATHENA_TEA_ENTRAINMENT` | 310 | Peak acceleration scale in gas units per second squared, before multiplication by the response |
| `ATHENA_TEA_FETCH` | 0.29 | Horizontal displacement left of the wick in gas units |
| `ATHENA_TEA_CORE` | 0.228 | Initial Gaussian radius in gas units |
| `ATHENA_TEA_TILT` | 0.48 | Leftward displacement per unit rise |
| `ATHENA_TEA_SPREAD` | 0.18 | Increase in radius per unit rise |
| `ATHENA_TEA_PAIR` | -0.47 | Signed strength of the streamwise pair, zero for the rising core alone |
| `ATHENA_TEA_ROLL_RATIO` | 0.66 | Strength of the earlier lower XZ roll relative to the upper one |

The origin is 0.13 gas units below the tip. A gas unit in this shot spans $0.554\times 38$ mm. These values describe one scale and source geometry. Use the reference only in validation.

**Step 1.** Run the isolated [GPU test](../../../engines/impulse/compute/gpu/src/combustion/wake/plume_tests.rs) and marker accounting tests. A still domain must show upward motion in the center and inward motion at the base, then return to zero after reset with the forcing removed.

~~~powershell
cargo test --release --locked -p impulse-fields --lib plume_tests -- --include-ignored
cargo test --release --locked -p athena-cinema --features rt --bin cinema calibration::tests
python -m unittest discover -s apps/cinema/validation -p "test_tealight_entrainment.py"
~~~

**Step 2.** For a short comparison, request six states while rendering just the last image. The gas always advances from the start. At 24 fps, a six-state capture gives five transfer intervals.

~~~powershell
$root = "target/tea/phase40n"
foreach ($phase in @("40m", "40n")) {
    $env:ATHENA_TEA_CALIBRATION = $phase
    $env:ATHENA_TEA_DIAGNOSTICS = "$root/$phase/raw"
    $env:ATHENA_TEA_DIAGNOSTICS_FROM = "90"
    target/release/cinema.exe study tealight 95..96 768 192 "$root/$phase/image" halton 120 3.2 auto
    python apps/cinema/validation/tealight_entrainment.py "$root/$phase/raw" "$root/$phase/transfer.csv"
    python apps/cinema/validation/tealight_transport.py "$root/$phase/raw" "$root/$phase/fields" --first 90
}
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS, Env:ATHENA_TEA_DIAGNOSTICS_FROM
~~~

**Step 3.** Compare both runs. The wick ledger columns `released`, `retained` and `oxidized` should agree. Check `balance_error` before interpreting any crossing. Repeat with `--plane 0.85` and `--plane 1.15` and separate upward and downward motion. Does the increase at the lower plane precede the increase at the higher one?

**Step 4.** Count the distinct bands in both decoded movies once the 96-frame sequences are available. A three-layer crossing in a preview can disappear when sampling noise falls or the codec changes the faint ridge contrast.

~~~powershell
python apps/cinema/validation/tealight_bands.py "$root/40m/playback.mp4" "$root/40n/playback.mp4" $camera --output "$root/40n/bands.csv"
~~~

For a full comparison capture all 28 snapshots from frame 68, render the complete movies as in Lab L and compute the masks. Use `--phase 40N --baseline-fields "$root/40m/fields"` for the viewer with the 40N output directory. The short six-state experiment alone cannot populate the viewer.

#### What changed in the rendered shot?

At the final frame the baseline, entrainment-only and tuned runs reached 48.0%, 64.5% and 59.8% whole-window overlap respectively. Upper-window overlap was 25.2%, 49.4% and 46.6%. The control makes the tradeoff visible. The camera has 36 columns with at least three distinct bands. The three simulations have 5, 0 and 21. Area and layer separation give different rankings.

At the fixed plane the measured final upper inventory was 2.68 times the 40M inventory with the same wick release. The remaining problem is timing. Between the last two frames the simulated mask gained 1,676 pixels against 4,828 for the camera. These numbers describe the calibrated shot at the stated threshold. They do not establish a universal entrainment coefficient.

### Lab N · Separate smoke timing from sheet thickness

The finite inlet selects `ATHENA_TEA_CALIBRATION=40o` by default. Use a clean environment for the lab. The defaults below reproduce the selected shot. All times use simulation seconds.

| Variable | Default | Purpose |
|---|---:|---|
| `ATHENA_TEA_PORE_LAG` | 0.028 | Mean delay for the two-stage pressure response |
| `ATHENA_TEA_BURST` | 0.83 | Modulation of the excess vent conductance |
| `ATHENA_TEA_SHEDDING` | 0.25 | Dimensionless convective frequency |
| `ATHENA_TEA_SHEET` | 0.81 | Fractional source reshaping and kernel compression at full drive |
| `ATHENA_TEA_CURVATURE` | 1.35 | Gain on the transverse second velocity difference |
| `ATHENA_TEA_SATURATION` | 0.00021 | Effective saturation in tracer units per cubic gas unit |
| `ATHENA_TEA_DISPERSION` | 0.165 | Shear-driven unresolved dispersion |
| `ATHENA_TEA_ROLL_RATIO` | 0.65 | Relative lower-roll strength |

**1. Isolate the math.** The CPU tests check the step response, the mean aperture at constant drive and reset. The GPU tests check sample redistribution, the sign of the curvature and concentration at known cell centers.

~~~powershell
cargo test --release --locked -p athena-cinema --features rt --bin cinema calibration::tests
cargo test --release --locked -p athena --features rt --lib volume::mist -- --include-ignored --test-threads=1
python -m unittest discover -s apps/cinema/validation -p "test*tealight*.py"
~~~

**2. Compare the same shot.** Use the release build and camera setup from Lab I. For a short experiment change `84..96` to `93..96` and 1536 to 192. The simulation still advances from its initial state. Leave space for roughly 2.6 GB of raw fields per run.

~~~powershell
$root = "target/tea/phase40o"
foreach ($phase in @("40n", "40o")) {
    $env:ATHENA_TEA_CALIBRATION = $phase
    $env:ATHENA_TEA_DIAGNOSTICS = "$root/$phase/raw"
    target/release/cinema.exe study tealight 84..96 768 1536 "$root/$phase/image" halton 120 3.2 auto
    python apps/cinema/validation/tealight_transport.py "$root/$phase/raw" "$root/$phase/fields"
    python apps/cinema/validation/tealight_entrainment.py "$root/$phase/raw" "$root/$phase/flux.csv"
}
Remove-Item Env:ATHENA_TEA_CALIBRATION, Env:ATHENA_TEA_DIAGNOSTICS
~~~

For a matched control in 40O, set the first two controls, sheet strength, curvature and saturation to zero, then use the 40N dispersion of 0.22 and lower-roll ratio of 0.66. The shedding frequency becomes irrelevant. Restore one mechanism at a time. Keep the camera, shutter, extinction and yield fixed. Compare the sum of retained, released and oxidized residue at matching ticks. A difference in released mass alone is expected when conductance changes.

**3. Measure the visible folds.** Use full 96-frame movies for the playback commands. To generate every frame, render `0..96` above and encode using the same settings as Lab I. Compute the masks and open the viewer as in Lab L, selecting phase 40O and pointing the baseline at the 40N field directory.

~~~powershell
python apps/cinema/validation/tealight_bands.py "$root/40n/playback.mp4" "$root/40o/playback.mp4" $camera --output "$root/40o/bands.csv"
python apps/cinema/validation/tealight_rollup.py "$root/40n/playback.mp4" "$root/40o/playback.mp4" $camera --output "$root/40o/rollup.csv"
python apps/cinema/validation/tealight_transport_compare.py "$root/40o/fields" "$root/40o/playback.mp4" $camera --output "$root/40o/masks.csv"
python apps/cinema/validation/tealight_transport_view.py "$root/40o" $camera --phase 40O --baseline-fields "$root/40n/fields"
~~~

For each detected ridge the [measurement code](../../../apps/cinema/validation/tealight_bands.py) searches upward and downward for the first crossing at half its local prominence. It interpolates each crossing between adjacent pixels. The difference is a **vertical image width**. A slanted sheet and a horizontal sheet of the same physical thickness can give different widths. The `thin` column counts widths below eight pixels at the stated resolution. Read it alongside the median, the count of columns with three distinct bands and the growth in visible area. A faint layer that drops below the threshold can disappear from all three measurements.

#### What survived the final render?

The camera shows 76 columns with at least two bands and 36 with at least three in the closing frame. The 40N values were 101 and 21. The 40O values were 78 and 40. At the stricter eight-level drop the three-band count also moved closer, from 8 to 31 against 30 in the camera. Yet the median vertical width at the five-level drop increased from 9.86 to 10.16 pixels against 9.43. Better separation does not imply narrower bands.

The plume occupied 5,651 pixels at frame 94 against 6,454 previously and 3,767 on camera. At frame 95 it reached 6,987 against 8,595 on camera. The visible area grew by 1,336 pixels in one frame, compared with 4,828 in the footage. The new run has less early coverage and more residue in the wick at the end. The largest difference in total wick inventory between the two runs was below 0.00000004 solver units. The next useful experiment is to isolate the timing of the release peak from transverse transport, keeping the total released amount fixed.
