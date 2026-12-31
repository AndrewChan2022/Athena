# After the flame

[**Play the native teaser and compare stills**](https://andrewchan2022.github.io/Athena/tealight/film.html) · [MP4](teaser.mp4) · [Rust scene](../../apps/cinema/projects/morning/tealight.rs) · [Interactive WebGPU version](#interactive-webgpu-study)

| Prism RT · lit | Prism RT · after extinction |
|---|---|
| [![Lit tea light](lit.png)](lit.png) | [![Smoke drifting from the wick](after.png)](after.png) |
| Camera · frame 360 | Camera · frame 480 |
| [![Filmed flame](reference/flame.png)](reference/flame.png) | [![Filmed smoke](reference/smoke.png)](reference/smoke.png) |

The first pair comes from the native renderer. The second pair comes from [Giles Laurent’s recording](#reproduce-the-filmed-frames). The scene uses the two camera frames to set visual targets. No part of the Rust render loads photographs, video frames or the browser shader.

## Phase 40O · After the flame

The [filmstrip](filmstrip.svg) pairs two 1,280 × 720 exposures at 2,048 samples per pixel. The opening frame shows the flame above the molten wax. At four seconds the wick still glows as the smoke folds back on itself. Open either still above to see its full field of view.

The [four-second film](teaser.mp4) runs at 24 fps. It carries forward the lit interval from 40N and uses 40O for frames 67–95. The closing still is a separate exposure at the end of the shot. The [airflow guide](../../docs/physics/airflow/README.md) follows the smoke from the wick to the image. The browser study uses a standalone shader.

## Phase 39A–39L on the native renderer

### Measurements and assumptions

The exact tea light in the recording is unknown. These sources constrain separate parts of the model.

| Quantity | Evidence | Use in the simulation |
|---|---|---|
| Paraffin consumption | [WEDO, three tea lights, slide 43](https://www.alafave.org/wp-content/uploads/2015/02/WEDO-WCCIIIEngFinal.pdf#page=43) reports 3.26, 3.18 and 2.69 g/h over four hours | The third candle supplies a low-output operating point. Its average becomes the hot-wick evaporation limit of 0.7472 mg/s. |
| Net heat of combustion | [Hamins et al., NIST](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=861302#page=10) measured 43.3 ± 0.3 kJ/g for their paraffin | The coarse gas energy returned to the wick and wax uses 43,300 mJ/mg. Complete combustion at the selected rate would release about 32.4 W of chemical power. |
| Size | [Allin tea lights, catalog p. 12](https://www.allincandle.com/uploads/Allin-Candles-Product-Catalogue.pdf#page=12) lists 38 mm cups with a nominal 15 mm flame | The cup provides an approximate image scale. The nominal flame height is a check on scale only. |

Edit `CONSUMPTION_G_H` and `HEAT_KJ_G` in [the scene](../../apps/cinema/projects/morning/tealight.rs) to try a different wax or wick. The finite wax supply, wick temperature and remaining fibers can all reduce the actual vapor rate. The GPU test `tealight_fuel_budget_and_reaction_sheet` reads the change in cumulative vapor mass over two simulated seconds. Agreement with the limit verifies the units and the feed path. It cannot establish the burn rate of the filmed candle.

### What is resolved

1. **39A · Local grid.** A [160 × 128 × 256 window](../../engines/impulse/compute/gpu/src/combustion/patch.rs) around the wick receives face velocities from the 128³ pressure solve and vapor from the moving wick tip. One fine cell is approximately 0.105 mm if the cup is 38 mm across. The coupling is one-way. The fine fields do not add heat or fuel back to the coarse simulation.
2. **39B · Diffusion flame.** The [GPU solver](../../engines/impulse/gas/patch.wgsl) backtraces the gas flow and diffuses scalars. A paraffin surrogate, C₂₄H₅₀, requires 36.5 molecules of O₂ per molecule of fuel. The reaction consumes the lesser of available oxygen and fuel expressed in oxygen equivalents. The region near the wick runs short of oxygen. A cross-section through the hot region should show a weaker reaction in the center than on either side. Reaction kinetics, entrainment, draft and quenching are fitted. The heat field uses relative units.
3. **39C · Reconstruction.** The [volume shader](../../frameworks/athena/volume/flame_front.wgsl) interpolates two successive states at shutter time and applies cubic B-spline weights along each axis before evaluating emission. Prism samples a 128 × 80 × 192 optical grid. Each 8³ brick includes a one-cell halo when bounding its neighbors for trilinear sampling. After both source states quench, the renderer switches to the smoke volume and keeps the parent flame emission off.

### Soot and light transport in 39D–39F

4. **39D · Evolution and emission.** [Impulse](../../engines/impulse/gas/patch.wgsl) transports a separate soot volume fraction with the same velocity and time step as the gas. At each step it integrates `df/dt = formation × (limit − f) − loss × f` at fixed local rates. Formation favors hot fuel-rich gas above the wet wick. Oxidation increases with oxygen availability. The fitted ceiling is 6 ppm. The position of the peak and the falloff toward the tip can be compared with [measurements of candle flames](https://www.sciencedirect.com/science/article/abs/pii/S0894177716303053) and [published extinction measurements](https://www.combustion-institute.it/proceedings/MCS-7/papers/PFC/PFC-07.pdf#page=5). The model uses a passive tracer, with no feedback into the coarse heat or carbon budget.
5. **39E · Optical coefficients.** [Athena](../../frameworks/athena/volume/flame_front.wgsl) reconstructs soot alongside the reaction fields. It maps local heat, unburned fuel and cooling near the wick to an effective soot temperature. Each band uses the thermal source `jλ = κλ Bλ(T)`, with Planck radiance normalized at 620 nm and 1650 K. The [Rayleigh approximation](https://www.mdpi.com/1424-8220/24/4/1292) gives `κλ = 6π E(m) f / λ` for a dimensionless fraction and wavelength in meters. The shader converts ppm and nm, uses E(m) = 0.26 and scales inverse meters by 0.038 m per scene unit. The thermal bands are 620, 550 and 460 nm. Prism uses the green band plus a small scattering term for its scalar extinction. CH\* and C₂\* have separate fitted yields around the [431 and 516 nm bands](https://www.sciencedirect.com/science/article/pii/S1290072916310067). The camera gains, molecular yields and temperature map remain approximations. This treatment resolves three bands and shares a single free path across them.
6. **39F · Camera response.** [Cinema](../../apps/cinema/projects/morning/tealight/optics.rs) uses a smooth highlight shoulder and three normalized blur kernels with separate weights per sensor band. The focused image keeps the remaining fraction for each channel. A second shoulder compresses highlights before the standard display transform. This camera model affects developed images only. Render the same frame with `halton-raw` to inspect the thermal source and molecular emission without spatial filtering and lens diffusion.

As the draft quenches the flame, the local rate and a strain-dependent excitation factor suppress the blue emission. The GPU checks measure the soot profile, transmission through the flame, separation of blue and warm emission, replay after seeking and extinction. The camera tests check that the response is monotone and a centered impulse retains its energy in each band before tone mapping. The recorded video is used exclusively for comparison.

### Wick, wax and extinction in 39G–39H

7. **39G · Cotton and molten wax.** [The wick generator](../../apps/cinema/projects/morning/tealight/wick.rs) sweeps three twisted yarns, 33 fine fibers and 15 tapered ember segments using a transported frame. Their geometry stays fixed during the shot. The exposed ends now use the 39I thermal model. At each shutter time, [the pool shader](../../apps/cinema/projects/morning/pool.wgsl) interpolates column height changes and liquid fractions, displaces the surface, and updates its normals and color. A fitted wetting collar and pinned outer rim approximate the meniscus. This surface model does not solve fluid motion around individual fibers.
8. **39H · Cross-flow and validation.** A wider domain preserves the fine cell spacing and leaves 108 cells downwind. The hot gas experiences a sheltered base, lateral shear and downwash. The transverse speed also reduces the radiative yield of short-lived excited molecules. The puff releases additional condensate tracer from the finite supply and launches smoke tracers above the wick. Exposure stays constant within each frame while the lighting and material fields evolve. The timing, strength of the draft and lighting are fitted to this shot.

### Wick heat and smoke reconstruction in 39I–39J

9. **39I · Incandescence and transparency.** [The thermal pass](../../apps/cinema/projects/morning/tealight/char.wgsl) advances three lumped char temperatures at the same 192 Hz as Impulse. The wet wick temperature, oxygen, remaining fiber and local flame shielding drive a fitted heat source. The tips exchange heat with the wet core and lose heat through convection and radiation. The response is one-way and does not alter the conserved wax or gas budgets. Rewinding resets the temperatures before warm-up. [The vertex shader pass](../../apps/cinema/projects/morning/pool.wgsl) interpolates them in time and uses the Wien approximation at 625, 545 and 460 nm relative to a 1225 K calibration point. The peak RGB radiance is fitted. [Prism](../../engines/prism/docs/rt-materials.md) evaluates the same vertex modulation on camera rays and sampled light paths. The fixed triangle positions preserve the light tree bounds. In the lower flame, the optical model now reduces the absorbing soot fraction and attenuates molecular emission in the fuel-rich zone. Charred cotton remains diffuse, with gaps between fibers.
10. **39J · Folds and materials.** The original [mist pass](../../frameworks/athena/volume/mist.wgsl) released up to 2,048 markers per step, keeping 256 cohorts. Quadratic B-spline weights distribute each contribution over a 3 × 3 × 3 neighborhood. Rounding the cumulative sum limits quantization loss on faint strands. The pressure solve and optical volume retain their previous dimensions. [The development pass](../../apps/cinema/projects/morning/tealight/optics.rs) uses local variance in linear light to suppress dim sampling noise before lens diffusion. It uses no prior frames. The native shot also changes the foil roughness and metallic fraction, surface debris size, overhead bounce and lens spread. Use `halton-raw` to inspect the signal before spatial filtering and development.

### Jet dynamics and photographic calibration in 39K–39L

11. **39K · Wake and entrainment.** The [Impulse momentum pass](../../engines/impulse/gas/combustion.wgsl) applies a spreading jet before projecting the face velocities. The forced region weakens downstream, leaving the solver to transport the wake. A Smagorinsky model estimates unresolved momentum exchange from the symmetric velocity gradient. The eddy viscosity is `(Cs Δ)² √(2 S:S)`, where Δ is the geometric mean grid spacing. Each pair of adjacent cells uses the same face coefficient. The explicit diffusion weights sum to at most 0.88. The [tea-light driver](../../apps/cinema/projects/morning/burner.rs) enables this at 2.76 s. Other candles retain their existing inlet when the coefficient is zero. The [marker integrator](../../frameworks/athena/volume/mist.wgsl) samples the projected flow with an additional short-lived crosswind at the vent. The old oscillating marker velocities are removed. Vortices below the 128³ pressure grid remain modeled. The cold-jet test `spreading_jet_rolls_up_and_projects` checks opposite signs of curl, inward velocity after the pulse, finite velocities and divergence reduction.
12. **39L · Flame and camera.** During the gust, [the nested solver](../../engines/impulse/gas/patch.wgsl) backtraces from a midpoint through the height-dependent crosswind and downwash. Faster flow above the sheltered wick bends the reaction sheet. A fitted mixing rate reduces the excess heat and oxygen deficit where fresh air enters. The [camera](../../apps/cinema/projects/morning/tealight.rs) holds exposure steady through the leading gust. After extinction it raises exposure smoothly by 0.04 EV and then by a further 0.29 EV. This response, the incident lighting and the puff strengths are fitted to this recording. The renderer uses no camera frames at runtime.

### Smoke transport and wax optics in 39M–39N

**40O · Intermittent smoke sheets.** The finite inlet now defaults to `ATHENA_TEA_CALIBRATION=40o`. Learn [how a thin sheet bends and changes phase](../../docs/physics/airflow/README.md#why-does-a-thin-smoke-sheet-appear-in-bursts) and [measure the bands and their timing](../../docs/physics/airflow/README.md#lab-n--separate-smoke-timing-from-sheet-thickness). All four optical settings for yield, extinction, shutter and exposure stay fixed in the comparison.

**40N · Turbulent entrainment.** Select `ATHENA_TEA_CALIBRATION=40n` to reproduce this experiment. Follow [aerosol through a rising stream](../../docs/physics/airflow/README.md#how-does-a-vortex-acquire-visible-smoke) and [measure its transfer across a plane](../../docs/physics/airflow/README.md#lab-m--track-mass-across-the-upper-plume). This experiment changes gas momentum and preserves the 40M wick release and optical settings.

**40M · Multiscale vortex interaction.** Select `ATHENA_TEA_CALIBRATION=40m` to reproduce this experiment. Read [how a smooth roll breaks into smaller eddies](../../docs/physics/airflow/README.md#how-can-a-smooth-roll-break-into-smaller-eddies) and run [Lab L](../../docs/physics/airflow/README.md#lab-l--test-three-dimensional-breakdown) to compare a pulsed inlet with the fitted candle shot.

**40L · Rolling smoke sheets.** Set `ATHENA_TEA_CALIBRATION=40l`. [The airflow lesson](../../docs/physics/airflow/README.md#how-does-a-smoke-sheet-roll-up) derives the moving gas forcing and directional particle dispersion. [Lab K](../../docs/physics/airflow/README.md#lab-k--separate-the-roll-from-particle-dispersion) compares it with isotropic motion under the same velocity field.

**40K · Return puff and wick calibration.** Select `ATHENA_TEA_CALIBRATION=40k` for this version. Select `40j` for the preceding shot with the original release pulse. [Puff calibration](../../docs/physics/airflow/README.md#how-can-we-move-the-upper-curl-without-changing-opacity) explains how to change momentum, pitch and vent response independently. [Lab J](../../docs/physics/airflow/README.md#lab-j--calibrate-a-return-puff-and-replay-the-same-gas) reproduces the search and the frozen-velocity control.

**40J · Transport diagnostics.** Set `ATHENA_TEA_DIAGNOSTICS` to an output directory to capture the gas, passive tracer contours, marker inventory and mist extinction at frame boundaries. The [worked experiment](../../docs/physics/airflow/README.md#where-does-a-smoke-curl-disappear) explains the measurements. [Lab I](../../docs/physics/airflow/README.md#lab-i--trace-a-missing-fold-from-the-wick-to-the-sensor) builds an interactive viewer and compares dispersion on and off. Leave the variable unset for regular rendering.

**40I · Turbulent jet.** The coupled shot defaults to `ATHENA_TEA_JET=inlet`. Three short puffs drive a shear layer at the right boundary. The solver transports the resulting vortices with the six prescribed rolls, both moving rings and wake confinement disabled. Try `ATHENA_TEA_PUFFS=0.82,1,0` to remove the last inlet pulse while keeping the parent wind. The [airflow lesson](../../docs/physics/airflow/README.md#how-does-a-jet-shed-a-vortex-ring) shows a measured cross-section and the isolated still-air experiment.

**40H · Coupled wake.** Set `ATHENA_TEA_JET=analytic` to reproduce the earlier control. The default `ATHENA_TEA_REFINEMENT=coupled` feeds fine motion back into the pressure solve. The [worked lesson](../../docs/physics/airflow/README.md#how-does-fine-motion-change-the-whole-wake) explains the two half-steps, pressure correction, moving vortex rings and aerosol dispersion. Set `ATHENA_TEA_RINGS` to `0,0` for a ring-free comparison or `ATHENA_TEA_DISPERSION` to `0` to track only resolved motion. Use `ATHENA_TEA_OPACITY=1` to isolate the original mass extinction coefficient. The [movie validator](../../apps/cinema/validation/tealight.py) reports projected smoke area for four blue-channel thresholds.

**40G · Adaptive smoke transport.** The one-way shot uses a sparse 2:1 grid near the wick, steep smoke gradients and fast rotation. Young aerosol condenses more slowly. To reproduce 40F, set `ATHENA_TEA_REFINEMENT` to `off` and `ATHENA_TEA_CONDENSATION` to `legacy`. For the grid alone, use `on` and `legacy`. Use `on` and `delayed` to reproduce 40G. Clear other overrides before comparing versions. See the [grid diagram and worked example](../../docs/physics/airflow/README.md#how-can-a-moving-plume-get-finer-cells).

**40F · Vortex particles and smoke amount.** The example uses two-way coupling between the refined wake and moving vortex samples. Its default aerosol yield is 1.4. Set `ATHENA_TEA_SMOKE` between 0 and 2 to change the mass carried by newly emitted mist without changing the gas. Starting with the 40F settings, set `ATHENA_TEA_VORTICES` to `off` and `ATHENA_TEA_SMOKE` to `1` to reproduce 40E. The [particle lesson](../../docs/physics/airflow/README.md#how-can-a-particle-remember-rotation) explains the curl update, passive tracer diagnostics and numerical checks.

**40E · Subgrid turbulence.** The refined wake uses WALE by default. Set `ATHENA_TEA_LES` to `off` to disable LES (also use the 40E settings above to reproduce 40D), `smagorinsky` for the strain model or `wale` for the squared velocity gradient model. The [LES tutorial](../../docs/physics/airflow/README.md#6-what-does-large-eddy-simulation-actually-model) walks through the GPU update and shows how to compare the three models on a single frame.

**40D · Airflow solver.** The candle now extends the wake to 183 layers to include the tabletop. Its staggered velocity update uses RK3 and bounded cubic interpolation. A multigrid-preconditioned conjugate gradient solve projects flux through partially open faces. The [airflow course](../../docs/physics/airflow/README.md) derives the equations and shows how to measure visible smoke delay. The earlier settings below describe the development history.

**39M · Refining the wake.** The [nested Impulse grid](../../engines/impulse/compute/gpu/src/combustion/wake.rs) covers the full length of the gas domain, the central half of its width and heights from 1/8 to 5/8 of the domain. Its 256 × 80 × 112 cells occupy the space of 128 × 64 × 64 parent cells. The cell dimensions are approximately 0.288 × 0.211 × 0.241 mm at the nominal cup scale. This is a fixed, one-way refinement. The [compute passes](../../engines/impulse/gas/wake.wgsl) sample staggered parent velocities, backtrace the fine velocity and heat fields, apply limited vorticity confinement, then project using 12 weighted Jacobi steps. The driven boundaries and finite relaxation rate keep this smaller solve coupled to the gust. A time step of zero initializes the wake from the parent on every replay.

**What the particles mean.** A marker stands for a parcel of vented tracer. It has no visible sphere radius. The [mist integrator](../../frameworks/athena/volume/mist.wgsl) spreads the same released inventory over 4,096 births per tick. Each of the 256 cohorts stores both shutter endpoints, heat and two condensed fractions. The 1,048,576 slots cover 1.33 seconds at 192 Hz. The tracer fades out before reuse. The GPU test checks a single release under hot and cold conditions.

Heat relaxes toward the transported gas field. The fraction of the tracer in droplets relaxes toward a cooler, more condensed state or back toward vapor on reheating. Only condensed tracer contributes to the marker splat. The age envelope models diminishing optical visibility. These rates and the vent profile are fitted. They do not predict the size distribution of real droplets. In 39M–39N the 320 × 64 × 192 optical grid used quadratic deposition over 27 cells. The next section covers its replacement. Inspect the velocity solve when a curl is missing, the deposition when a filament breaks apart and light sampling when a stationary field looks grainy.

**39N · Scattering and surfaces.** [Prism RT](../../engines/prism/src/raytracing/path/volume.wgsl) stratifies direct illumination over each source at thermal scattering events in the first two Halton path segments for rigs of up to 16 sources. For power-weighted panels it accounts for the selection probability already in the light PDF. Through 39P the phase-function MIS weight used the original mixture PDF. Larger rigs retain single-source sampling.

The [pool shader](../../apps/cinema/projects/morning/pool.wgsl) recovers liquid thickness from the column height, melt fraction and 10.5% volume expansion. A two-flux scattering slab over the solid wax returns the diffuse reflectance, including repeated internal reflections. Its RGB coefficients are artistic calibration parameters. Prism still traces the surface and thickness-dependent direct transmission. The [mesh generator](../../apps/cinema/projects/morning/tealight/surfaces.rs) samples crystal tint and small shrinkage depressions in rest coordinates, adjusts the pressed foil and adds stable hairline marks on the supporting glass. The supporting slab retains a smooth dielectric boundary with absorption.

### Wake transport and droplet optics in 39O–39P

**39O · Retaining fine structure.** The [wake solver](../../engines/impulse/gas/wake.wgsl) first predicts the velocity and heat at the end of a step. A reverse trace through the predictor gives an estimate of transport error. Add half of the difference between the original and reverse-transported values to the prediction. Clamp each corrected component to the extrema of its eight original donors. At open boundaries the solver keeps the first prediction. Parent relaxation, confinement and pressure projection follow correction. The flow uses a common midpoint characteristic for the packed face velocities and cell heat.

Vortex stretching already occurs in velocity transport. To orient the confinement force, the solver estimates the local change in curl from the velocity gradient times vorticity, subtracting isotropic expansion. It limits this increment to 35% of the current magnitude. This is an approximation for restoring lost circulation. The [GPU tests](../../engines/impulse/compute/gpu/src/combustion/wake.rs) check translation error and donor bounds on a smooth wave, uniform-field preservation and divergence reduction.

**39P · Local deformation.** The [mist shader](../../frameworks/athena/volume/mist.wgsl) stores a symmetric strain history per marker. It rotates with the flow, relaxes toward zero in quiet air and interpolates between simulation ticks. A compact ellipsoid in voxel coordinates follows this strain. Its metric is the identity minus the strain tensor. A Frobenius norm cap of 0.48 ensures a positive metric and keeps the support within two cells along every axis. The shader normalizes the weights over a 4 × 4 × 4 neighborhood before clipping to the domain. It accumulates both condensed mass and its liquid-fraction moment. The optical grid size is unchanged.

**What controls optical size?** The physical droplets are far smaller than a grid cell. The [optical lookup](../../frameworks/athena/volume/wax_optics.rs) uses a lognormal distribution weighted by mass, with a fitted median diameter of 565 nm and log standard deviation of 0.30 at full condensation. This choice puts most of the mass in the 400–800 nm interval reported for white particles during extinction in [Fine, Cass and Simoneit](https://authors.library.caltech.edu/records/8aqf8-z8b57). They studied church candles. The distribution is a starting assumption for this tea light. It represents neither the measured number distribution nor the soot produced during burning.

The model holds droplet number fixed during growth, so diameter scales with the cube root of condensed fraction. It assumes lossless spheres with an index of 1.43, matching the scene wax. A [Mie series](https://miepython.readthedocs.io/en/stable/07_algorithm.html) integrates scattering cross-section per unit mass and the angular first moment at 625, 545 and 460 nm over 33 diameter bins. The resulting 65-row table is sampled at the cell's mass-weighted liquid fraction. Prism uses the strongest band as the common free-flight rate, the band ratios for scattering color, and the scattering-weighted asymmetry for its phase function. This approximation preserves a single transport rate. Optical concentration, draft timing and wick venting are calibrated to this shot. Radiometric measurements of its aerosol are unavailable.

### Airflow and smoke sampling in 39Q–39R

**39Q · Two stages of airflow.** The [tea-light study](../../apps/cinema/projects/morning/tealight.rs) applies the early crosswind to the exposed reaction sheet. In 39Q the sheltered vent received 55% of this initial slip, which fades with distance. After extinction, a broad second sweep around 3.18 s carries the first curl away. A shorter off-axis jet lifts the next sheet, then turns and recoils. The [burner](../../apps/cinema/projects/morning/burner.rs) varies wick permeability with the combined inlet speed and releases stored tracer during the trailing gust. These durations and velocities are fitted to this shot. The camera supplies no flow field or texture to the simulation.

**39R · Direct transmission and scattering.** For a primary Halton ray that crosses non-emitting smoke in air and reaches the sky or a light panel, [Prism](../../engines/prism/src/raytracing/path/integrator.wgsl) already knows the endpoint radiance. Let the integrated transmittance be `T`. Accumulate `T × endpoint` in the visible pass. Sample the collision with optical depth `−log(1 − u × (1 − T))`, where `u` is uniform. Multiply the scattered path by `1 − T`. This gives thin smoke a sample even when most paths would pass straight through. Surface hits keep probabilistic branching. Luminous bricks keep the emission integral.

When Prism samples all `N` sources at the first thermal scattering event, it uses `N × light_pdf` against the phase density in both MIS weights. A flag travels with the continuation for one bounce, including through wavefront queue compaction. Mesh emitters and volume emitters have independent proposals. The [resident slab test](../../engines/prism/tests/optics.rs) checks both a single-sample absorbing slab and a conservative scattering slab under uniform illumination.

**Reconstruction.** For the macro shot, exposures opening from 2.81 s onward use [opposite pairs of samples](../../apps/cinema/projects/morning/tealight/optics.rs) along four axes at one and two pixels. Each pair estimates the center of a smooth slope. Variance, curvature and the dimmer local level limit its weight across a fold. A highlight needs support on both sides along at least one axis. This biased spatial step affects the displayed scattering layer on background rays. It preserves the visible endpoint, leaves geometry and mixed surface pixels alone and uses no frame history. Raw film and EXR stay available for inspecting the transport result.

### Vortex interaction and layered smoke in 39S–39T

**39S · Two spatial scales.** The [nested gas solver](../../engines/impulse/gas/wake.wgsl) averages adjacent staggered faces before estimating velocity gradients with centered differences at one and four cell widths. The wider stencil estimates a broad curl. Subtract it from the short-stencil curl to obtain the residual. The broad gradient tilts the residual vorticity, and the gradient difference acts on the broad curl. Limit that correction to 35% of the local curl magnitude. The combined field guides confinement with a displacement cap of one fifth of the smallest cell per step. Slow the relaxation toward the parent from 24 to 11 per second in strongly rotating regions. The existing pressure solve projects the result.

This is a two-scale approximation on the existing 256 × 80 × 112 patch. It introduces no random forcing or extra simulation grid. The [GPU test](../../engines/impulse/compute/gpu/src/combustion/wake.rs) places an eight-cell sinusoid in a linear shear and checks the sign and magnitude of the induced tilt on opposite sides. The [shot](../../apps/cinema/projects/morning/tealight.rs) also adjusts the timing of the air inlet, the vent footprint and the optical concentration. The current shelter factor is 0.595.

**39T · Overlapping populations.** The [marker shader](../../frameworks/athena/volume/mist.wgsl) evaluates the existing Mie lookup table separately at each marker’s interpolated condensed fraction. A marker deposits mass, three scattering coefficients and the first angular moment weighted by mean scattering. After all deposits, divide the accumulated moment by the accumulated mean coefficient to estimate the cell’s phase asymmetry. Two different populations can now coexist in a cell without averaging their sizes before the nonlinear lookup. The fixed-point buffer uses 20 bytes per voxel, up from 8. Prism still traces a single extinction rate and a single angular lobe per sample. The [overlap test](../../frameworks/athena/volume/mist.rs) checks two equal masses at different stages of condensation.

**Detail in the displayed image.** The [macro optics pass](../../apps/cinema/projects/morning/tealight/optics.rs) retains a separate reconstructed scattering layer. At a width of 768 pixels it compares that layer with opposing taps two and four pixels away, giving more weight to fine ridges. At least three valid pairs and support along a tangent are needed to enhance a ridge. Variance limits the gain to at most 32% and the pass leaves the directly transmitted background unchanged. This is a spatial adjustment to displayed frames. It never reads an adjacent frame or any camera footage. Raw and linear EXR outputs bypass it.

### Fitting the gust and tracking thin smoke in 39U–39V

**39U · Inverse airflow calibration.** The [airflow fitter](../../apps/cinema/validation/fit_tealight.py) estimates five dimensionless corrections to the [tea-light boundary conditions](../../apps/cinema/projects/morning/tealight.rs). They control horizontal drift in the initial puff, horizontal and vertical drift in the middle gust, and horizontal and vertical drift in the trailing gust. Positive values act toward the right or upward. Each value stays in [−1, 1]. The corrections begin at 2.76 seconds. They leave the initial flame alone.

To fit the same shot, supply a local copy of the [Giles Laurent camera clip](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) and install NumPy and FFmpeg. Run these commands from the repository root.

~~~sh
cargo build --locked --release -p athena-cinema --features rt --bin cinema
python apps/cinema/validation/fit_tealight.py --camera path/to/camera.webm --output target/tea/fit.json
~~~

The script renders up to ten 512 × 288 tests at 192 samples per pixel with two shutter times. It selects the camera image nearest each frame of the 24 fps simulation, starting the shot at camera frame 360. In a fixed crop above the cup, blue intensity above code 10 estimates smoke against the warm background. The fitter measures position, spread, displacement and occupancy in 14 regions. It reduces the influence of dim frames. Every third frame beginning at 68 is reserved for validation. Displacements use only frames from the same partition.

Five one-sided finite differences estimate the response of the rendered observations to each control. A regularized least-squares step uses robust weights and bounded coordinate updates. Each new render updates the response matrix with a rank-one secant correction. The script selects the lowest measured training loss and writes all trials to JSON. This is a shot-specific fit. A single camera cannot uniquely determine the underlying 3D velocity field.

To try another fit, set `ATHENA_TEA_AIRFLOW` to the five comma-separated values from `controls` before rendering. Use `0,0,0,0,0` to remove the fitted correction while retaining adaptive tracking. Unset the variable to restore the shipped fit. No camera file is needed to render.

**39V · Adaptive aerosol tracking.** The [mist pass](../../frameworks/athena/volume/mist.wgsl) measures the magnitude of each parcel’s accumulated strain. In stretched sheets it moves part of the condensate into two symmetric samples along the estimated principal stretch direction. These samples follow different local velocities. A relaxation term keeps them within a voxel of their parent. As the flow calms, their shares decay and the parcel returns to one sample. The two samples share the parent’s thermal and condensation history.

Both shutter endpoints store a separation vector and a split weight. Interpolating them preserves motion through the shutter. Equal integer mass goes to both sides and the center keeps the remainder. Each narrower kernel is normalized before boundary clipping. This adds 32 MiB of GPU history. The carrier gas, wake and optical grids keep their existing dimensions. Refinement increases the local sampling of aerosol transport and reconstruction. It cannot resolve a vortex absent from the velocity field.

### Smoke folds and localized airflow in 39W–39X

**39W · Measuring fold shape.** The [contour analysis](../../apps/cinema/validation/tealight_folds.py) takes the blue channel of a 256 × 128 patch above the cup, starting at (128, 112) on a 768 × 432 image. Three binomial smoothing passes suppress noise. Two soft contour bands around blue codes 9 and 24 follow faint outer wisps and brighter interior folds. The gradient magnitude estimates the length of each contour. The divergence of the regularized unit gradient estimates signed curvature in inverse pixels. Positive and negative bends accumulate separately so opposite turns cannot cancel. A second difference at a two-pixel offset measures fine ridges in a less blurred copy. Each feature is pooled in 16 × 16 pixel tiles, preserving its approximate position.

The [fitter](../../apps/cinema/validation/fit_tealight_folds.py) includes these three features alongside the existing motion measurements. It puts extra weight on the closing frame and explicitly scores its horizontal and vertical position and spread. Frame 95 is now one of 19 fitting frames. The other nine frames from the previous holdout partition remain reserved. All comparisons of calibration losses must use the same partition and feature weights. These measurements depend on scene lighting and focus, so match the camera and exposure first.

**39X · Forcing the wake.** Six time-varying Gaussian stream functions act on the [refined gas velocities](../../engines/impulse/gas/wake.wgsl). Each has an x-z center, radius and signed amplitude. Its strength decays away from the depth midplane. Evaluate the potential at the corners shared by neighboring velocity faces. Use its negative z difference for x acceleration and its positive x difference for z acceleration. Their discrete divergence cancels in the interior. Integrate the acceleration at the solver timestep, taper near the patch boundary and project the result. Marker advection and strain refinement then use this velocity field. No image coordinates enter the solver.

The six bounds and timing curves live in [the shot](../../apps/cinema/projects/morning/tealight.rs). Each normalized amplitude is in [−1, 1]. To repeat calibration after building the release binary, use the same local video as for 39U.

~~~sh
python apps/cinema/validation/fit_tealight_folds.py --camera path/to/camera.webm --output target/tea/fold-fit.json
~~~

This command renders a zero-control baseline, six perturbations and up to ten more pilots at 512 × 288. One search proposes changes from all measured features. A second search uses just the four closing-frame moments to propose larger steps. Both searches rank the candidates by the same training score. The script writes the selected coefficients and every measured trial to JSON. It leaves the source unchanged. Set `ATHENA_TEA_ROLLS` to the six comma-separated numbers from `controls` to try that fit. Set it to `0,0,0,0,0,0` for the 39V airflow, or unset it to use the compiled fit. The earlier five-parameter calibration disables these rolls during its own pilots.

## Render the shot

Start at the repository root with Rust, Cargo and a Vulkan GPU supporting ray queries. The native scene runs a 128³ simulation even at preview resolution. For a quick test, use a small frame and 64 samples per pixel.

~~~sh
cargo run --locked --release -p athena-cinema --features rt --bin cinema -- study tealight 0 480 64 target/preview halton 120 3.2 auto
~~~

Open `target/preview/tealight-000.png`. Change `0` to `end` to see the smoke at the closing boundary. To render at the gallery settings and produce all 96 frames of the silent teaser, use the same binary at the settings below. On Windows the executable is `target/release/cinema.exe`.

~~~sh
target/release/cinema study tealight 0 1280 2048 target/stills halton 120 3.2 auto
target/release/cinema study tealight end 1280 2048 target/stills halton 120 3.2 auto
target/release/cinema study tealight all 768 1536 target/movie halton 120 3.2 auto
ffmpeg -framerate 24 -i target/movie/tealight-%03d.png -frames:v 96 -an -vf "scale=out_color_matrix=bt709:out_range=pc" -c:v libx264 -qp 1 -preset slow -pix_fmt yuvj420p -color_range pc -colorspace bt709 -color_primaries bt709 -color_trc bt709 -movflags +faststart target/teaser.mp4
~~~

To rebuild the README artwork, copy `target/stills/tealight-000.png` and `target/stills/tealight-096.png` to `showcase/tealight/lit.png` and `showcase/tealight/after.png` respectively. Run `node showcase/tealight/filmstrip.mjs` from the repository root. The script embeds both PNGs in one SVG and frames them with two viewing windows. It requires no npm packages.

The last four arguments of the renderer select Halton sampling with spatial filtering, a 120° shutter, f/3.2 and focus at the camera target. An interval such as `62..74` renders the transition only. The solver advances from its warm-up state to the first requested frame. Rendering a range avoids recomputing that history for every image.

## How the shot works

1. **Simulate the burn.** [Impulse](../../engines/impulse/compute/gpu/src/combustion/candle.rs) couples a 47 × 47 × 8 wax enthalpy grid and a finite wick to a 128³ gas grid. [Cinema](../../apps/cinema/projects/morning/burner.rs) advances the coupled state at 192 steps per second with 288 warm-up steps. The simulated wax drives the visible pool, heat transfer and vapor release.
2. **Blow out the flame.** In [`draught`](../../apps/cinema/projects/morning/tealight.rs) a localized puff crosses the wick. A second gust lifts the trailing plume. The crosswind changes the rate at which the wick releases stored condensate, so both puffs draw from the same finite reservoir. The [gas pass](../../engines/impulse/gas/combustion.wgsl) reduces the flammable fraction with distance above the wick. The [wick pass](../../engines/impulse/gas/wax.wgsl) cools the wick and vents residual condensate. Adjust the gust center to move the transition or the jet radius to change the wake. The glowing fiber groups cool at different rates.
3. **Turn the simulated fields into light.** [Athena](../../frameworks/athena/volume/flame_front.rs) interpolates the nested flame fields at shutter times. The [conversion shader](../../frameworks/athena/rendering/rt/convert.wgsl) assigns absorption and scattering to the cooler plume after extinction. The mixing length, temperature response and color gains are calibrated approximations.
4. **Track the smoke folds.** [Mist](../../frameworks/athena/volume/mist.rs) starts 2.5 seconds into the shot. Up to 1,048,576 markers follow the nested wake and the surrounding 128³ gas simulation with a midpoint integrator. [The compute shader](../../frameworks/athena/volume/mist.wgsl) advects the markers through the projected wake and near-vent draft. At each shutter time it interpolates positions and deposits optical density into a 320 × 64 × 192 volume. The optical grid preserves stretched folds in the image plane. Its resolution is independent of both pressure solves.
5. **Light the set.** The [scene](../../apps/cinema/projects/morning/tealight.rs) builds the wax, charred cotton and a closed slab of tinted glass. The [surface generator](../../apps/cinema/projects/morning/tealight/surfaces.rs) shares a deformation field between the aluminum wall and its crimp. The dents, oxidation, pits and glass scratches stay fixed to their surfaces. Rays can reflect off the glass or travel through it with wavelength-dependent absorption. Area lights illuminate the foreground. A soft flag dims the side reflection before the puff arrives. The overhead bounce fades separately at extinction. Both light curves are fitted to the shot. The distant highlights use analytic disks prefiltered for a clipped lens pupil. Change `sky` for the arrangement of the lights and `studio` for the reflections on the cup.
6. **Expose the film.** [Prism RT](../../engines/prism/src/raytracing/path) traces a thin lens and the participating medium with a ten-bounce budget and 16 shutter samples at the production settings. Common sample seeds stabilize static objects. [Lens diffusion](../../apps/cinema/projects/morning/tealight/optics.rs) spreads a bounded amount of bright light before display mapping. Use `halton-raw` to inspect the underlying render.

## Check the timing and image differences

With Python, NumPy and FFmpeg installed, run the [measurement script](../../apps/cinema/validation/tealight.py). Omit `--camera candle.webm` to check the generated clip alone.

~~~sh
python apps/cinema/validation/tealight.py target/teaser.mp4 --camera candle.webm
cargo test --release --locked -p athena-cinema --features rt --bin cinema tealight -- --include-ignored --test-threads=1
~~~

To isolate sampling grain, keep the simulation and camera fixed, then render frame 95 twice. The validator compares both PNGs before video compression and the timestamp-matched original at 768 × 432. The sampling measurements use the plume window described below.

~~~sh
target/release/cinema study tealight 95 768 384 target/normal halton 120 3.2 auto
target/release/cinema study tealight 95 768 3072 target/high halton 120 3.2 auto
python apps/cinema/validation/tealight.py target/teaser.mp4 --camera candle.webm --plume-stills target/normal/tealight-095.png target/high/tealight-095.png
~~~

The script measures a fixed region above the wick at 768 × 432. It counts pixels whose brightest channel exceeds 165 on the 8-bit scale. The first frame with fewer than 85 such pixels marks extinction. It also reports vertical gaps in the flame, bright frames after extinction and variation in a quiet background patch. To compare a previous render as well, add `--baseline previous.mp4`. Both inputs must contain 96 frames at 24 fps. For each frame the script selects the nearest camera timestamp from the original recording, starting at frame 360. The flame window spans x 350–440 and y 150–235, excluding the upper bounds, for frames 0–63. For the same frames, `silhouette` compares the topmost row with two bright pixels, the maximum bright pixel count per row and the intersection over union of the bright masks. It also reports the mean absolute difference per RGB channel on a 0–255 scale. The moving windows in `detail_rgb_8bit` track the filmed tip over the first 64 frames. The halo window takes ten pixels on each side of the photographed flame, skipping the first two outside each edge, over the first 46 rows. The 12 × 22 wick window starts 49 pixels below the filmed tip and includes the blue base. Lower error values indicate closer pixel agreement. They cannot establish realism or tell you whether a given smoke curl has the right shape.

The `gust` window covers frames 64–66. `gust_edge_mae_px` compares the second percentile of bright horizontal coordinates above the cup. The `ember` and `wax_after` windows cover frames 67–95. `flame_second_difference` measures frame-to-frame changes in motion and brightness during the first 64 frames. It includes both physical motion and sampling noise.

The `photographic` measurements compare mean luma on the encoded 8-bit images. Three fixed windows sample a dark patch, a midtone disk and a bright disk. The validator reports their mean absolute errors over all 96 frames and separately during exposure recovery from frame 67 onward. The `gust_overlap` field averages intersection over union of the two bright masks for frames 64–66. These checks complement the single-edge gust measurement.

The `plume` diagnostics measure a fixed region at x 130–357 and y 120–237, excluding the upper bounds, for frames 68–95. `pixel_residual_rms` compares each pixel with its four neighbors. `eight_pixel_contrast_rms` measures differences between rows eight pixels apart. Compare the two together because suppressing fine variation can also erase smoke folds. Both include background, compression artifacts and real scene detail.

In the Phase 40O MP4, the first dark frame is 67 at 2.792 s. In the recording it is frame 444, 2.803 s after frame 360. The difference is 11 ms, less than a single 24 fps frame. The encoded shot has no detected vertical gaps or re-ignition. The shapes of the smoke curls and the reflection below the cup remain visibly different. The camera stills span 4.004 seconds. Movie frame 95 starts at 3.958 seconds. The separate `end` command opens the shutter at 4.000 seconds and writes `tealight-096.png` for the gallery. Keep the stills out of the movie directory so the encoder reads exactly 96 frames.

### Published comparison before Phase 39

The table compares the encoded videos with the recording at 768 × 432. Each window uses fixed pixel coordinates measured from the top left. The upper bounds are exclusive. The smoke window also contains some background.

| Window | Frames | [Previous release](https://github.com/AndrewChan2022/Athena/blob/e298b99/showcase/tealight/teaser.mp4) | [Before Phase 39](https://github.com/AndrewChan2022/Athena/blob/bc88869/showcase/tealight/teaser.mp4) | Error reduction |
|---|---:|---:|---:|---:|
| Full image | 0–95 | 10.61 | 8.84 | 16.6% |
| Aluminum · x 298–491, y 286–338 | 0–95 | 14.28 | 8.34 | 41.6% |
| Reflection · x 283–564, y 371–432 | 0–95 | 28.15 | 11.16 | 60.4% |
| Smoke · x 95–410, y 105–246 | 68–95 | 8.99 | 6.04 | 32.8% |

The revised plume has finer folds near the wick. Its outermost curl still falls short of the filmed plume on the left. The glass shows a stronger circular highlight, and the wax surface is more uniform than the one in the recording.

## Interactive WebGPU study

[Burning](https://andrewchan2022.github.io/Athena/tealight/index.html#flame) · [Extinguished](https://andrewchan2022.github.io/Athena/tealight/index.html#smoke) · [Download the standalone example](https://andrewchan2022.github.io/Athena/tealight.zip)

Choose **Blow out** or **Relight**. Vary **Draft** to stretch the plume. Pause to inspect a fold. **Show filmed reference** switches the display to a still from the camera.

### Run locally

From this directory or the unzipped example, run `python -m http.server 8000 --bind 127.0.0.1` and open [localhost](http://127.0.0.1:8000/). This standalone example only needs a WebGPU browser. Browsers without WebGPU show stills captured from the shader.

- [index.html](index.html) provides the playback and reference controls.
- [study.js](study.js) creates a WebGPU pipeline, sends four uniform values and draws one fullscreen triangle. The reference images are HTML elements, never GPU inputs.
- [tealight.wgsl](tealight.wgsl) models a brushed cylindrical sleeve and reflected light, an emissive flame profile and defocused apertures. The smoke pass integrates 24 samples along the viewing direction through a warped density sheet. Change `width` in `plume` to vary dispersion.
- [style.css](style.css) sets the responsive layout.

This example approximates the appearance in real time. For the separate native combustion simulation see [Impulse gas](../../engines/impulse/gas), [Cinema field evaluation](../../apps/cinema/projects/morning/fields.rs) and [the native candle commands](../README.md#flame-and-smoke).

## Reproduce the filmed frames

The photographic images are from [Lighting and blowing of a candle (normal speed)](https://commons.wikimedia.org/wiki/File:028_Lighting_and_blowing_of_a_candle_%28normal_speed%29_Video_by_Giles_Laurent.webm) by **Giles Laurent**, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). These are stills scaled from 3840 × 2160 to 768 × 432. They retain CC BY-SA 4.0. The project software uses [MITNC-1.0](../../LICENSE).

Save the original WebM from the linked file page as `candle.webm`. The zero-based frame indices are 360 and 480 at 30000/1001 fps. These FFmpeg commands extract them without audio.

~~~sh
ffmpeg -i candle.webm -an -vf "select=eq(n\,360),scale=768:432,format=rgb24" -frames:v 1 filmed-flame.png
ffmpeg -i candle.webm -an -vf "select=eq(n\,480),scale=768:432,format=rgb24" -frames:v 1 filmed-smoke.png
~~~

The [Phase 37D comparison script](../../apps/cinema/validation/candle_extinction.py) measures a shorter window around extinction in this same recording.
