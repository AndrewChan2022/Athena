// Reconstruct before computing emission. The nonnegative partition of
// unity avoids ringing in the black gas on either side of a thin front.
@group(0) @binding(0) var<uniform> inputs: vec4f;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@group(0) @binding(2) var<storage, read> next_field: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> majorant: atomic<u32>;

@group(0) @binding(5) var<storage, read> soot: array<f32>;
@group(0) @binding(6) var<storage, read> soot_next: array<f32>;
@group(0) @binding(7) var<storage, read_write> reconstructed: array<f32>;

const SIZE = vec3u(128u, 80u, 192u);
const N = SIZE.x * SIZE.y * SIZE.z;
const OPTICAL = N + 1u + N / 512u;

fn coord(i: u32, size: vec3u) -> vec3u {
    return vec3u(i % size.x, (i / size.x) % size.y, i / (size.x * size.y));
}

fn address(p: vec3u) -> u32 {
    return p.x + SIZE.x * (p.y + SIZE.y * p.z);
}

fn cubic(t: f32) -> vec4f {
    let u = 1. - t;
    return vec4f(u*u*u, 4. - 6.*t*t + 3.*t*t*t, 4. - 6.*u*u + 3.*u*u*u, t*t*t) / 6.;
}

fn knot(p: u32, n: u32, k: u32) -> u32 {
    return clamp(p + k, 1u, n) - 1u;
}

@compute @workgroup_size(128)
fn along_x(@builtin(global_invocation_id) id: vec3u) {
    let x = (f32(id.x % SIZE.x) + 0.5) * (160. / f32(SIZE.x)) - 0.5;
    let weights = cubic(fract(x));
    var density = 0.;
    var field = vec4f(0.);
    for (var k = 0u; k < 4u; k++) {
        let j = (id.x / SIZE.x) * 160u + knot(u32(x), 160u, k);
        density += weights[k] * mix(soot[j], soot_next[j], inputs.x);
        field += weights[k] * mix(src[j], next_field[j], inputs.x);
    }
    output[id.x] = field;
    reconstructed[id.x] = density;
}

@compute @workgroup_size(128)
fn along_y(@builtin(global_invocation_id) id: vec3u) {
    let p = coord(id.x, SIZE);
    let y = (f32(p.y) + 0.5) * (128. / f32(SIZE.y)) - 0.5;
    let weights = cubic(fract(y));
    var density = 0.;
    var field = vec4f(0.);
    for (var k = 0u; k < 4u; k++) {
        let j = p.x + SIZE.x * (knot(u32(y), 128u, k) + 128u * p.z);
        density += weights[k] * soot[j];
        field += weights[k] * src[j];
    }
    output[id.x] = field;
    reconstructed[id.x] = density;
}

// Band centers in nm. Normalize Planck radiance to the 620 nm band
// at 1650 K. The ratio removes the common 2 h c^2 factor.
const BANDS = vec3f(620., 550., 460.);
const C2_NM_K = 14387769.;

fn planck(kelvin: f32) -> vec3f {
    let exponent = min(vec3f(80.), C2_NM_K / (BANDS * kelvin));
    let reference = exp(C2_NM_K / (620. * 1650.)) - 1.;
    return pow(620. / BANDS, vec3f(5.)) * reference / (exp(exponent) - 1.);
}

fn soot_temperature(s: vec4f, height: f32) -> f32 {
    // Map the solver's excess heat to an effective particle temperature.
    // Cold vapor and heat transfer to the wet wick delay incandescence.
    let hot = pow(smoothstep(0.35, 1.455, s.z), 0.55);
    let vapor = 1. - 0.19 * smoothstep(0.025, 0.75, s.x);
    let cooling = 380. * (1. - smoothstep(-0.01, 0.224, height - 0.045 * smoothstep(0.015, 0.15, s.x)));
    // Particles outside the active front approach the cooler gas.
    let spent = 180. * (1. - smoothstep(0.019, 1.45, s.w));
    return max(293., 293. + 1430. * hot * vapor - cooling - spent);
}

fn molecular_light(s: vec4f, height: f32) -> vec3f {
    // CH* at 431 nm and the C2* Swan band at 516 nm projected onto
    // three camera channels. Yields are proxies for excited populations.
    let rich = s.x / (s.x + max(0., 1. - s.y) + 0.001);
    let front = smoothstep(0.12, 0.49, s.z) * (1. - smoothstep(0.64, 1.32, s.z));
    let fresh = 1. - smoothstep(0.02, 0.19, height);
    // A fitted sublinear response broadens the shoulder of the
    // molecular band on the lean side. The yield goes to zero at quench.
    let lean = front * inverseSqrt(0.065 + max(0., s.w));
    let primary = 1. - smoothstep(0.15, 0.42, height);
    let ch = vec3f(0.004, 0.072, 1.06) * (0.040 * fresh + 1.14 * front + 1.14 * primary * lean);
    let swan = vec3f(0.015, 1., 0.17) * (0.007 + 0.021 * rich) * fresh;
    let dilution = 1. - 0.83 * fresh * smoothstep(0.025, 0.45, rich);
    return dilution * max(0., s.w) * (ch + swan) * smoothstep(-0.075, 0.053, height);
}

@compute @workgroup_size(128)
fn shade(@builtin(global_invocation_id) id: vec3u) {
    let p = coord(id.x, SIZE);
    let z = (f32(p.z) + 0.5) * (256. / f32(SIZE.z)) - 0.5;
    let weights = cubic(fract(z));
    var density = 0.;
    var s = vec4f(0.);
    for (var k = 0u; k < 4u; k++) {
        let j = address(vec3u(p.xy, knot(u32(z), 256u, k)));
        s += weights[k] * src[j];
        density += weights[k] * soot[j];
    }
    // Along a bent flame the products have traveled farther than
    // their vertical displacement. Limit wick cooling to its vicinity.
    let rise = (z + 0.5) * 0.005 - 0.18;
    let downstream = max(0., 0.54 - (f32(p.x) + 0.5) * (0.80 / f32(SIZE.x)) - 0.08);
    let height = rise + length(vec2f(max(rise, 0.), downstream)) - max(rise, 0.);
    // Rayleigh absorption per scene unit, 6 pi E(m) f_v / wavelength.
    // Use the same opacity in the thermal source function and transport.
    // Reduce the fraction of absorbing soot in the cool, fuel-rich zone.
    let luminous = smoothstep(-0.01, 0.19, height);
    let soot_fraction = mix(0.67, 1., luminous);
    let absorption = soot_fraction * (6. * 3.14159265 * 0.26 * 1e3 * inputs.z * max(0., density)) / BANDS;
    let blackbody = planck(soot_temperature(s, height));
    let continuum = absorption * blackbody * 2320. * vec3f(1., 2.6, 10.6);
    let emission = continuum + inputs.w * sqrt(max(0., inputs.w)) * molecular_light(s, height) / inputs.y;
    // Prism uses scalar free paths. Approximate visible extinction with
    // the green band and reserve a small part for elastic scattering.
    let scattering = absorption.g * 0.0025;
    let sigma = absorption.g + scattering;
    let lit = max(emission.r, max(emission.g, emission.b)) > 0.0001;
    output[id.x] = vec4f(select(vec3f(0.), emission, lit), sigma);
    output[OPTICAL + id.x] = vec4f(vec3f(scattering), 0.13 * sigma);
}

@compute @workgroup_size(128)
fn bound(@builtin(global_invocation_id) id: vec3u) {
    let start = 8u * coord(id.x, SIZE / 8u);
    let lo = max(start, vec3u(1u)) - 1u;
    let hi = min(start + 9u, SIZE);
    var peak = vec4f(0.);
    for (var z = lo.z; z < hi.z; z++) {
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                peak = max(peak, output[address(vec3u(x, y, z))]);
            }
        }
    }
    let power = max(peak.r, max(peak.g, peak.b));
    let rate = max(peak.w, select(0., 0.01, power > 0.));
    output[N + 1u + id.x] = vec4f(power, rate, 0., 0.);
    atomicMax(&majorant, bitcast<u32>(rate));
}

var<workgroup> moment: array<vec4f, 128>;
var<workgroup> second: array<f32, 128>;

@compute @workgroup_size(128)
fn proposal(@builtin(local_invocation_index) lane: u32) {
    let size = SIZE / 8u;
    let spacing = vec3f(0.80, 0.64, 1.28) * inputs.y / vec3f(size);
    var sum = vec4f(0.);
    var r2 = 0.;
    for (var i = lane; i < N / 512u; i += 128u) {
        let power = output[N + 1u + i].x;
        let p = (vec3f(coord(i, size)) + 0.5) * spacing;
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
        output[OPTICAL + N] = vec4f(center, select(0., radius, moment[0].w > 0.));
    }
}
