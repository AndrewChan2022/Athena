// All passes consume the solver's storage buffers on the render device.
struct Vertex {
    position: vec3f,
    color: u32,
    normal: vec3f,
    object: u32,
}

@group(0) @binding(0) var<storage, read> field: array<vec4f>;
@group(0) @binding(1) var<storage, read> reference: array<vec4f>;
@group(0) @binding(2) var<storage, read> topology: array<u32>;
@group(0) @binding(3) var<storage, read_write> vectors: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> output: array<Vertex>;
@group(0) @binding(5) var<storage, read_write> majorant: atomic<u32>;
@group(0) @binding(6) var<uniform> ids: vec4u;

@compute @workgroup_size(128)
fn plume(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&vectors) - 1u) {
        return;
    }
    let z = f32(i / 4096u);
    let smoke = max(field[i].x, 0.0);
    let heat = saturate((field[i].y - 0.065) / 0.64) * min(z / 2.3, 1.0);
    let flame = vec3f(49.0, 6.0 + 19.0 * heat, 0.36 + 3.0 * heat) * heat;
    let base = vec3f(0.4, 8.0, 31.0) * heat * exp(-0.58 * z);
    let sigma = 22.0 * smoke + 3.0 * heat;
    vectors[i] = vec4f(flame + base, sigma);
    // Positive float bits are monotone. Emission needs at least 8 / 1.6.
    let rate = select(sigma, max(5.0, sigma), heat > 0.0);
    atomicMax(&majorant, bitcast<u32>(rate));
}

@compute @workgroup_size(128)
fn heights(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&vectors)) {
        return;
    }
    var p = reference[i];
    if (i < arrayLength(&vectors) / 2u) {
        p.z = field[i].x;
    }
    vectors[i] = p;
}

// The adjacency table lists ordered neighbour pairs for each point.
@compute @workgroup_size(128)
fn normals(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&vectors)) {
        return;
    }
    let p = field[i].xyz;
    var sum = vec3f(0.0);
    for (var j = topology[i]; j < topology[i + 1u]; j += 2u) {
        let u = field[topology[j]].xyz - p;
        let v = field[topology[j + 1u]].xyz - p;
        let n = cross(u, v);
        let area = length(n);
        if (area > 1e-18) {
            sum += (n / area) * atan2(area, dot(u, v));
        }
    }
    var normal = vec3f(0.0, 0.0, 1.0);
    if (dot(sum, sum) > 1e-20) {
        normal = normalize(sum);
    }
    vectors[i] = vec4f(normal, 0.0);
}

@compute @workgroup_size(128)
fn triangles(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&output)) {
        return;
    }
    let point = topology[i];
    output[i] = Vertex(field[point].xyz, 0xffffffffu, reference[point].xyz, 0u);
}

// Fixed birth slots. Zero radii disable the corresponding TLAS instance.
@compute @workgroup_size(128)
fn spray(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&output)) {
        return;
    }
    let p = field[2u * i];
    output[i] = Vertex(p.xyz, bitcast<u32>(p.w), vec3f(0.0), ids.x + i);
}


@group(0) @binding(7) var<storage, read> slots: array<vec2u>;
@group(0) @binding(8) var<storage, read> draw: array<u32>;

@compute @workgroup_size(128)
fn pool_spray(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&output)) {
        return;
    }
    let packed = i;
    let slot = slots[packed];
    var p = vec4f(0.0);
    var label = 0u;
    if (packed < draw[1]) {
        p = field[2u * packed];
        label = ids.x + slot.x + (slot.y - 1u) * arrayLength(&slots);
    }
    output[slot.x] = Vertex(p.xyz, bitcast<u32>(p.w), vec3f(0.0), label);
}


@compute @workgroup_size(128)
fn displace(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i < arrayLength(&vectors)) {
        vectors[i] = vec4f(reference[i].xyz + field[i].xyz, 0.0);
    }
}


fn water_level(xy: vec2f) -> f32 {
    let q = xy / 0.015 + 191.5;
    let cell = vec2u(q);
    let k = cell.x + cell.y * 384u;
    let f = fract(q);
    let row0 = mix(field[k].x, field[k + 1u].x, f.x);
    let row1 = mix(field[k + 384u].x, field[k + 385u].x, f.x);
    return mix(row0, row1, f.y);
}

// Each of the 768 polar samples drives two 34-segment walls, a
// semicircular lip and a submerged closing face (80 points per section).
@compute @workgroup_size(128)
fn ejecta(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&vectors) {
        return;
    }
    let i = id.x / 80u;
    let j = f32(id.x % 80u);
    let a = 6.283185307 * f32(i) / 768.;
    let dir = vec2f(cos(a), sin(a));
    let rim = field[384u * 384u + i];
    let u = min(1., min(j, 79. - j) / 34.);
    let cap = 3.14159265 * saturate((j - 34.) / 11.);
    let h = max(-0.19, rim.y);
    let tip = max(0.335, rim.x);
    // Terminate a returning sheet at the local surface. The cap shrinks
    // with its clearance so submerged sections cannot protrude as shards.
    let clearance = max(0., h - water_level(tip * dir));
    let t = smoothstep(0., 0.12, clearance);
    let root = 0.335 + 0.81 * (tip - 0.335);
    let rise = u * u * (1.28 - 0.28 * u);
    let z = rise * clearance;
    let wrinkles = 0.016 * sin(14. * a + 6. * z) + 0.011 * sin(31. * a - 8. * z)
        + 0.008 * cos(52. * a + 9. * z) + 0.003 * sin(83. * a - 9. * z);
    let wall = root + 0.08 * z + t * wrinkles;
    let bend = mix(wall, tip, rise * rise * (3. - 2. * rise));
    let lip = 0.024 + 0.007 * sin(19. * a) + 0.005 * sin(37. * a);
    let width = 0.011 + 0.24 * pow(1. - u, 2.05) + (lip - 0.011) * smoothstep(0.87, 1., u);
    let xy = dir * (bend + width * cos(cap));
    let foot = water_level(xy);
    // Keep the long closing triangles below troughs even where the two
    // feet straddle a wave. Sink the entire section as the rim falls.
    let exposed = foot - 0.005 + z + t * lip * sin(cap);
    let submerged = min(foot - 0.04, -0.02) - 0.045 * (1. - u);
    let height = select(mix(submerged, exposed, t), -0.85, u == 0.);
    vectors[id.x] = vec4f(xy, height, 1.);
}

// Reconstruct at half voxel spacing before shading. Linear interpolation
// of already exponentiated radiance produces visible terraces at the rim.
const OPTICAL_SIDE = 128u;
const OPTICAL_COUNT = OPTICAL_SIDE * OPTICAL_SIDE * OPTICAL_SIDE;
const OPTICAL_BRICKS = OPTICAL_COUNT / 512u;
const OPTICS_START = OPTICAL_COUNT + 1u + OPTICAL_BRICKS;

// Backtrace two sets of material coordinates through staggered face
// velocities. Reset them half a cycle apart at zero blending weight.
fn gas_index(p: vec3u) -> u32 {
    return p.x + 64u * (p.y + 64u * p.z);
}

@compute @workgroup_size(128)
fn advect_smoke(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let q = vec3u(i % 64u, (i / 64u) % 64u, i / 4096u);
    let low = max(q, vec3u(1u)) - 1u;
    let velocity = 0.5 * (field[2u * i].xyz + vec3f(
        field[2u * gas_index(vec3u(low.x, q.yz))].x,
        field[2u * gas_index(vec3u(q.x, low.y, q.z))].y,
        field[2u * gas_index(vec3u(q.xy, low.z))].z));
    let step = velocity / f32(ids.y);
    let back = vec3f(q) - step / vec3f(0.025, 0.025, 0.05);
    let f = fract(back);
    var a = vec3f(0.);
    var b = vec3f(0.);
    for (var k = 0u; k < 8u; k++) {
        let offset = vec3u(k, k >> 1u, k >> 2u) & vec3u(1u);
        let p = vec3i(floor(back)) + vec3i(offset);
        if all(p >= vec3i(0)) && all(p < vec3i(64)) {
            let j = 2u * gas_index(vec3u(p));
            let w = select(1. - f, f, offset != vec3u(0u));
            a += reference[j].xyz * w.x * w.y * w.z;
            b += reference[j + 1u].xyz * w.x * w.y * w.z;
        }
    }
    let age = ids.x % ids.y;
    let weight = 0.5 - 0.5 * cos(6.283185307 * f32(age) / f32(ids.y));
    vectors[2u * i] = vec4f(select(a + step, vec3f(0.), age == 0u), weight);
    vectors[2u * i + 1u] = vec4f(select(b + step, vec3f(0.), age == ids.y / 2u), 1. - weight);
}

@group(0) @binding(7) var<storage, read> prior_flow: array<vec4f>;
@group(0) @binding(8) var<storage, read> flow: array<vec4f>;

// Band-limited variation along the deformed material sheets. Modulate
// existing cold aerosol only. No density is injected into empty space.
fn filaments(p: vec3f) -> f32 {
    let bend = sin(dot(p, vec3f(22., 13., 11.))) + 0.6 * sin(dot(p, vec3f(-27., 25., 18.)));
    let ridge = sin(dot(p, vec3f(78., -11., 12.)) + 2.1 * bend);
    let fold = sin(dot(p, vec3f(34., 28., -19.)) - 1.9 * bend);
    return 0.54 * ridge + 0.32 * fold + 0.14 * (2. * ridge * ridge - 1.);
}

fn smoke_detail(p: vec3f, fraction: f32) -> f32 {
    let position = (p + 0.5) * vec3f(0.025, 0.025, 0.05);
    let f = fract(p);
    var detail = 0.;
    for (var m = 0u; m < 2u; m++) {
        var prev = vec4f(0.);
        var next = vec4f(0.);
        for (var k = 0u; k < 8u; k++) {
            let delta = vec3u(k, k >> 1u, k >> 2u) & vec3u(1u);
            let j = 2u * gas_index(min(vec3u(p) + delta, vec3u(63u))) + m;
            let w = select(1. - f, f, delta != vec3u(0u));
            prev += prior_flow[j] * w.x * w.y * w.z;
            next += flow[j] * w.x * w.y * w.z;
        }
        detail += mix(prev.w * filaments(position - prev.xyz),
            next.w * filaments(position - next.xyz), fraction);
    }
    return detail;
}

@group(0) @binding(9) var<storage, read> reaction: array<vec2f>;

@group(0) @binding(10) var<storage, read> previous_fine: array<f32>;
@group(0) @binding(11) var<storage, read> current_fine: array<f32>;

struct OpticalGas {
    scalar: vec4f,
    activity: f32,
}

fn reconstructed_gas(i: u32) -> OpticalGas {
    // Native gas has exactly one staggered cell per optical voxel.
    // Interpolate in time only, preserving resolved turbulence.
    if ids.w == 2u {
        let blend = bitcast<f32>(ids.x);
        let j = 2u * i + 1u;
        let state = mix(reference[j], field[j], blend);
        var activity = 1.;
        if ids.z != 0u {
            let pair = reaction[i];
            activity = smoothstep(0.32, 1.7, mix(pair.x, pair.y, blend));
        }
        return OpticalGas(state, activity);
    }
    let cell = vec3u(i % OPTICAL_SIDE, (i / OPTICAL_SIDE) % OPTICAL_SIDE, i / (OPTICAL_SIDE * OPTICAL_SIDE));
    let p = clamp((vec3f(cell) + 0.5) * 0.5 - 0.5, vec3f(0.), vec3f(63.));
    let f = fract(p);
    var scalar = vec4f(0.);
    var rate = 0.;
    for (var k = 0u; k < 8u; k++) {
        let delta = vec3u(k, k >> 1u, k >> 2u) & vec3u(1u);
        let q = min(vec3u(p) + delta, vec3u(63u));
        let j = 2u * (q.x + 64u * q.y + 4096u * q.z) + 1u;
        let w = select(1. - f, f, delta != vec3u(0u));
        let t = bitcast<f32>(ids.x);
        let weight = w.x * w.y * w.z;
        scalar += mix(reference[j], field[j], t) * weight;
        if ids.z != 0u {
            let pair = reaction[j / 2u];
            rate += mix(pair.x, pair.y, t) * weight;
        }
    }
    let fine = ids.w != 0u;
    if fine {
        let vent = mix(previous_fine[i], current_fine[i], bitcast<f32>(ids.x));
        scalar.x = mix(vent, scalar.x, smoothstep(0.10, 0.38, scalar.y));
    }
    if scalar.x > 0.00001 && scalar.y < 0.72 {
        let cold = 1. - smoothstep(0.23, 0.72, scalar.y);
        scalar.x *= 1. + cold * select(0.96, 0.36, fine) * smoke_detail(p, bitcast<f32>(ids.x));
    }
    // Gas-only callers without a reaction field retain the initial model.
    let activity = select(1., smoothstep(0.32, 1.7, rate), ids.z != 0u);
    return OpticalGas(scalar, activity);
}

// Relative three-band Planck radiance. The normalized temperature field
// is calibrated to 2020 K at the peak of the coupled candle study.
fn incandescent(kelvin: f32) -> vec3f {
    let nm = vec3f(620., 540., 455.);
    let x = min(vec3f(80.), 14387769. / (nm * kelvin));
    return pow(620. / nm, vec3f(5.)) * (exp(14387769. / (620. * 2020.)) - 1.) / (exp(x) - 1.);
}

// Use separate absorption and scattering coefficients for incandescent
// soot and the aerosol carried away by the cooled plume.
struct OpticalUnits {
    extent: vec3f,
    extinction: f32,
    emission: vec3f,
    aerosol: f32,
    reaction: vec4f,
}
@group(0) @binding(12) var<uniform> units: OpticalUnits;

fn thermal_cell(i: u32, gas: OpticalGas) {
    let scalar = gas.scalar;
    let soot = max(scalar.x, 0.);
    let heat = saturate(scalar.y / 1.16);
    let vapor = max(0., scalar.z);
    let oxygen = saturate(1. - scalar.w);
    let hot = smoothstep(0.24, 0.68, heat);
    let incandescent_soot = hot * soot;
    let aerosol = units.aerosol * (1. - hot) * soot * (1. + 0.85 * (1. - smoothstep(0.08, 0.32, heat)));
    let absorption = units.extinction * (13. * incandescent_soot + 6. * aerosol);
    let scattering = units.extinction * (1.3 * incandescent_soot + 26. * aerosol);
    let sigma = absorption + scattering;
    let albedo = mix(vec3f(0.83, 0.92, 1.), vec3f(1., 0.83, 0.61), hot);
    let g = mix(0.45, 0.13, hot);
    vectors[OPTICS_START + i] = vec4f(scattering * albedo, sigma * g);

    // Oxygen-starved vapor is cooler than its cell-average gas. Resolve
    // the blue reaction shell separately from broadband soot incandescence.
    let rich = smoothstep(0.22, 1.4, vapor) * (1. - oxygen);
    // Unoxidized vapor at the wick has not yet formed luminous soot.
    // Weight the hot sheet by reactant mixing and local fuel loading.
    let interior = smoothstep(0.34, 1.35, vapor) * (1. - smoothstep(0.08, 0.55, oxygen));
    let sheet = smoothstep(0.16, 0.65, heat) * (1. - interior);
    let mixed = 4. * oxygen * (1. - oxygen);
    let temperature = 293. + 1727. * pow(heat, 0.74) * (1. - 0.28 * rich);
    // Require a flammable mixture. Residual trace vapor after a gust
    // should scatter incident light without glowing blue in cold air.
    let burning = smoothstep(0.395, 0.59, heat) * smoothstep(0.018, 0.15, vapor)
        * oxygen * vapor / (0.15 + vapor);
    let blue = vec3f(0.13, 1.05, 3.95) * burning * gas.activity * mixed * exp(-32. * soot);
    let thermal = 400. * 13. * incandescent_soot * sheet * incandescent(temperature);
    // Clean flames radiate mainly at the reaction front. Keep scattering
    // in the spent gas even when the luminous reaction has shut down.
    let front = mix(1., gas.activity, units.reaction.x);
    // Resolve an induction zone in fresh vapor. Oxidation of carbon
    // particles lags blue molecular light near the fuel-rich root.
    let layer = i / (OPTICAL_SIDE * OPTICAL_SIDE);
    let height = (f32(layer) + 0.5) * units.extent.z / f32(OPTICAL_SIDE);
    let age = (height - units.reaction.z) / units.reaction.w;
    let developed = smoothstep(0.03, 1.22, age);
    let maturity = mix(1., developed, units.reaction.x);
    let chem = mix(1., 1. - smoothstep(0.45, 1.35, age), units.reaction.x);
    let emission = units.emission * thermal * front * maturity
        + units.extinction * blue * units.reaction.y * chem * vec3f(1., 1. - 0.46 * units.reaction.x, 1.);
    let luminous = max(emission.r, max(emission.g, emission.b)) > 1e-5;
    vectors[i] = vec4f(select(vec3f(0.), emission, luminous), sigma);
}

// The legacy study has 64³ cells with two vec4s per simulated cell.
// Blend physical fields before applying the nonlinear temperature response.
@compute @workgroup_size(128)
fn combustion(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if ids.y != 0u {
        var gas = reconstructed_gas(i);
        // Filter the hot reaction sheet over adjacent gas cells before
        // the nonlinear temperature conversion. Preserve cold aerosol detail.
        if units.reaction.x > 0. && gas.scalar.y > 0.08 {
            let xyz = vec3u(i % OPTICAL_SIDE, (i / OPTICAL_SIDE) % OPTICAL_SIDE,
                i / (OPTICAL_SIDE * OPTICAL_SIDE));
            if all(xyz > vec3u(0u)) && all(xyz < vec3u(OPTICAL_SIDE - 1u)) {
                var scalar = gas.scalar * 2.;
                var activity = gas.activity * 2.;
                for (var stride = 1u; stride <= OPTICAL_SIDE * OPTICAL_SIDE; stride *= OPTICAL_SIDE) {
                    let a = reconstructed_gas(i - stride);
                    let b = reconstructed_gas(i + stride);
                    scalar += a.scalar + b.scalar;
                    activity += a.activity + b.activity;
                }
                let weight = smoothstep(0.08, 0.38, gas.scalar.y) * units.reaction.x;
                gas = OpticalGas(mix(gas.scalar, scalar / 8., weight), mix(gas.activity, activity / 8., weight));
            }
        }
        thermal_cell(i, gas);
        return;
    }
    let j = 2u * i + 1u;
    let scalar = mix(reference[j], field[j], bitcast<f32>(ids.x));
    let smoke = max(scalar.x, 0.);
    let heat = saturate(scalar.y / 1.15);
    let fuel = saturate(scalar.z);
    let temperature = 293. + 1760. * pow(heat, 0.8);
    // Relative Planck radiance, normalized at 610 nm and 2053 K.
    let wavelengths = vec3f(610., 545., 460.);
    let exponent = min(vec3f(80.), 14387769. / (wavelengths * temperature));
    let radiance = pow(610. / wavelengths, vec3f(5.)) * (exp(14387769. / (610. * 2053.)) - 1.)
        / (exp(exponent) - 1.);
    let burning = saturate(heat * (1. - 0.5 * fuel));
    let core = fuel * saturate(1. - scalar.w) * smoothstep(0.06, 0.43, heat);
    let emission = 61. * radiance * burning + vec3f(0.1, 0.65, 3.) * core * (1. - heat);
    let sigma = 14. * smoke + 1.45 * burning;
    let value = select(vec3f(0.), emission, max(emission.r, max(emission.g, emission.b)) > 1e-5);
    vectors[i] = vec4f(value, sigma);
}

// One lane per brick. Include neighbouring halo samples so that interpolation
// inside an empty brick cannot exceed its bound at a face, edge or corner.
@compute @workgroup_size(128)
fn brick_rates(@builtin(global_invocation_id) id: vec3u) {
    let thermal = arrayLength(&vectors) > 262657u;
    let side = select(64u, OPTICAL_SIDE, thermal);
    let n = side / 8u;
    let start = vec3u(id.x % n, (id.x / n) % n, id.x / (n * n)) * 8u;
    let lo = max(start, vec3u(1u)) - 1u;
    let hi = min(start + 9u, vec3u(side));
    var rate = 0.;
    var peak = 0.;
    for (var z = lo.z; z < hi.z; z++) {
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                let c = vectors[x + side * (y + side * z)];
                rate = max(rate, c.w);
                if any(c.rgb > vec3f(0.)) {
                    peak = max(peak, max(c.r, max(c.g, c.b)));
                    rate = max(rate, select(24., 0.01, thermal));
                }
            }
        }
    }
    vectors[side * side * side + 1u + id.x] = vec4f(peak, rate, 0., 0.);
    atomicMax(&majorant, bitcast<u32>(rate));
}

// A single group reduces the power-weighted centroid and RMS extent.
// The proposal affects variance only. Emission outside it remains visible.
var<workgroup> moment: array<vec4f, 128>;
var<workgroup> second: array<f32, 128>;

@compute @workgroup_size(128)
fn emission_bounds(@builtin(local_invocation_index) lane: u32) {
    let spacing = units.extent / f32(OPTICAL_SIDE);
    var sum = vec4f(0.);
    var r2 = 0.;
    for (var i = lane; i < OPTICAL_COUNT; i += 128u) {
        let power = dot(vectors[i].rgb, vec3f(0.2126, 0.7152, 0.0722));
        if power == 0. {
            continue;
        }
        let position = vec3f(vec3u(i % OPTICAL_SIDE, (i / OPTICAL_SIDE) % OPTICAL_SIDE, i / (OPTICAL_SIDE * OPTICAL_SIDE)));
        let p = (position + 0.5) * spacing;
        sum += vec4f(p, 1.) * power;
        r2 += dot(p, p) * power;
    }
    moment[lane] = sum;
    second[lane] = r2;
    workgroupBarrier();
    for (var k = 64u; k > 0u; k /= 2u) {
        if lane < k {
            moment[lane] += moment[lane + k];
            second[lane] += second[lane + k];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        let energy = max(moment[0].w, 1e-20);
        let center = moment[0].xyz / energy;
        let variance = max(0., second[0] / energy - dot(center, center));
        let radius = 1.65 * sqrt(variance + dot(spacing, spacing) / 6.);
        vectors[OPTICS_START + OPTICAL_COUNT] = vec4f(center, select(0., radius, moment[0].w > 0.));
    }
}
