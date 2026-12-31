struct Corner {
    p: vec3f,
    color: u32,
    n: vec3f,
    label: u32,
}

@group(0) @binding(0) var<storage, read> rest: array<Corner>;
@group(0) @binding(1) var<storage, read> previous: array<vec4f>;
@group(0) @binding(2) var<storage, read> current: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> output_rows: array<Corner>;
@group(0) @binding(4) var<uniform> settings: vec4f;

@group(0) @binding(5) var<storage, read> old_wall: array<vec4f>;
@group(0) @binding(6) var<storage, read> new_wall: array<vec4f>;

// Smooth the contact trace with a quadratic B-spline. The last two
// components provide analytic circumferential and axial derivatives.
fn trace_wall(p: vec3f) -> vec3f {
    let tau = 6.283185307;
    let cols = 192;
    let rows = i32(arrayLength(&old_wall)) / cols;
    let uv = vec2f(atan2(p.y, p.x) / tau, (p.z - 0.16) / 1.24) * vec2f(f32(cols), f32(rows));
    let base = vec2i(round(uv));
    var value = vec3f(0.);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let q = base + vec2i(x, y);
            let i = (q.x + cols) % cols + cols * clamp(q.y, 0, rows - 1);
            let d = uv - vec2f(q);
            let a = 1.5 - abs(d);
            let w = select(0.5 * a * a, 0.75 - d * d, abs(d) < vec2f(0.5));
            let dw = select(-sign(d) * a, -2. * d, abs(d) < vec2f(0.5));
            let height = mix(old_wall[i].z + old_wall[i].w, new_wall[i].z + new_wall[i].w, settings.x);
            value += height * vec3f(w.x * w.y, dw.x * w.y, w.x * dw.y);
        }
    }
    return value * vec3f(1., f32(cols) / (tau * length(p.xy)), f32(rows) / 1.24);
}

fn sample_offset(i: u32) -> f32 {
    return mix(previous[i].w, current[i].w, settings.x);
}

fn elevation(p: vec2f) -> f32 {
    let side = u32(settings.z);
    let uv = clamp(p / settings.y + 0.5 * (settings.z - 1.), vec2f(0.), vec2f(settings.z - 1.));
    let base = min(vec2u(uv), vec2u(side - 2u));
    let f = uv - vec2f(base);
    let i = base.y * side + base.x;
    let low = mix(sample_offset(i), sample_offset(i + 1u), f.x);
    let high = mix(sample_offset(i + side), sample_offset(i + side + 1u), f.x);
    return mix(low, high, f.y) * (1. - smoothstep(0.37, 0.416, length(p)));
}

@compute @workgroup_size(256)
fn deform(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&rest) {
        return;
    }
    var corner = rest[i];
    let p = corner.p.xy;
    if corner.p.z > 1.28 && length(p) < 0.416 {
        let dx = vec2f(0.5 * settings.y, 0.);
        let slope = vec2f(elevation(p + dx) - elevation(p - dx),
            elevation(p + dx.yx) - elevation(p - dx.yx)) / settings.y;
        corner.p.z += elevation(p);
        corner.n = normalize(corner.n - vec3f(corner.n.z * slope, 0.));
    }
    if length(p) > 0.409 && corner.p.z > 0.16 {
        let film = trace_wall(corner.p);
        let n = normalize(p);
        corner.p += vec3f(film.x * n, 0.);
        corner.n = normalize(corner.n - vec3f(film.y * vec2f(-n.y, n.x), film.z));
    }
    output_rows[i] = corner;
}

// The gas source and the hot part of the wick follow the same burnt length.
@compute @workgroup_size(256)
fn filament(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&rest) {
        return;
    }
    var corner = rest[i];
    let offset = mix(previous[3].x, current[3].x, settings.x);
    let glow = mix(previous[5].w, current[5].w, settings.x);
    // Two counter-wound yarns in rest space follow the eroding tip.
    let z = corner.p.z;
    let radius = length(corner.p.xy);
    let radial = corner.p.xy / max(radius, 1e-6);
    let a = atan2(radial.y, select(radial.x, 1., radius < 1e-6));
    let t = saturate((z - 1.336) / 0.18);
    let twist = 146. * (z - 1.336);
    let strand = 0.78 * sin(4. * a + twist) + 0.22 * cos(3. * a - twist);
    let yarn = 0.5 + 0.5 * strand;
    let displacement = (0.0014 * strand + 0.00055 * cos(11. * a + twist)) * smoothstep(0., 0.01, radius);
    corner.p += vec3f(displacement * radial + vec2f(0.027, -0.009) * t * t, 0.);
    let burn = smoothstep(1.453, 1.512, z + displacement * 3.) * (1. - 0.55 * smoothstep(1.506, 1.52, z));
    let ember = burn * glow * (0.55 + 0.45 * yarn);
    // Exposed fibers cool last at the tip. Concentrate the residual
    // glow there as the bulk wick darkens.
    let tip = smoothstep(1.502, 1.522, z + 3. * displacement);
    let coal = tip * glow * (1. - glow) * (0.5 + 0.5 * yarn);
    let charcoal = mix(vec3f(0.04, 0.027, 0.019), vec3f(0.18, 0.123, 0.078), yarn);
    let color = charcoal + vec3f(1.18, 0.39 * ember, 0.068) * ember
        + vec3f(3.1, 1.05, 0.18) * coal;
    corner.color = pack4x8unorm(vec4f(color, 1.));
    corner.p.z += offset * saturate((z - 1.25) / 0.247);
    output_rows[i] = corner;
}

@compute @workgroup_size(256)
fn instances(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&output_rows) {
        return;
    }
    let a = previous[3u * i];
    let b = current[3u * i];
    let origin = select(b.xyz, a.xyz, a.w > 0.);
    let p = mix(origin, b.xyz, settings.x);
    let mass = mix(a.w, b.w, settings.x);
    let wet = mix(previous[3u * i + 2u].y, current[3u * i + 2u].y, settings.x);
    let volume = (1. - wet) * mass * settings.y * settings.y * 0.075 / settings.w;
    let r = pow(0.2387324 * volume, 1. / 3.);
    output_rows[i] = Corner(p, bitcast<u32>(r), vec3f(0.), 0x90000000u + i);
}

// The small cup has a pinned outer contact line. Sample the same 47 x 47
// column inventory as the full candle, with the active region centered
// on the wick. The raised wetting collar follows the local melt fraction.
fn meniscus(p: vec2f) -> vec3f {
    let side = u32(settings.z);
    let q = clamp(p / settings.y + 0.5 * (settings.z - 1.), vec2f(0.), vec2f(settings.z - 1.));
    let base = min(vec2u(q), vec2u(side - 2u));
    var state = vec4f(0.);
    for (var k = 0u; k < 4u; k++) {
        let c = vec2u(k & 1u, k >> 1u);
        let fraction = q - vec2f(base);
        let weight = select(1. - fraction, fraction, c != vec2u(0));
        let b = base + c;
        let j = b.x + side * b.y;
        state += weight.x * weight.y * mix(previous[j], current[j], settings.x);
    }
    let r = length(p);
    let wet = saturate(state.z / max(1e-6, state.x));
    let edge = 1. - smoothstep(0.34, 0.40, r);
    let capillary = (0.005 + 0.013 * wet) * exp(-max(r - 0.017, 0.) / 0.028);
    // Recover the liquid thickness from the same column expansion as Impulse.
    let depth = max(0., 0.075 + state.w) * 1.105 * wet / (1. + 0.105 * wet);
    return vec3f(0.45 * state.w + capillary, wet, depth + capillary) * edge;
}

// Two-flux approximation for a scattering melt layer over opaque wax.
// Sum repeated passes between the slab and the diffuse substrate.
fn melt_reflectance(depth: f32, substrate: vec3f) -> vec3f {
    let scattering = 9.;
    let a = 1. + vec3f(0.54, 1.53, 3.48) / scattering;
    let b = sqrt(a * a - 1.);
    let v = exp(-b * scattering * depth);
    let denominator = a + b + (b - a) * v * v;
    let reflection = (1. - v * v) / denominator;
    let transmission = 2. * b * v / denominator;
    return reflection + transmission * transmission * substrate / (1. - reflection * substrate);
}

@compute @workgroup_size(256)
fn tea_pool(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&rest) {
        return;
    }
    var corner = rest[i];
    let p = corner.p.xy - vec2f(0.010, -0.009);
    if corner.p.z > -0.03 && length(p) < 0.415 {
        let surface = meniscus(p);
        let dx = vec2f(settings.y * 0.38, 0.);
        let slope = vec2f(meniscus(p + dx).x - meniscus(p - dx).x,
            meniscus(p + dx.yx).x - meniscus(p - dx.yx).x) / (2. * dx.x);
        corner.p.z += surface.x;
        corner.n = normalize(corner.n - vec3f(slope * corner.n.z, 0.));
        let base = unpack4x8unorm(corner.color).rgb;
        let substrate = pow(base, vec3f(2.2));
        let diffuse = melt_reflectance(surface.z, substrate);
        let tint = pow(saturate(diffuse), vec3f(1. / 2.2));
        corner.color = pack4x8unorm(vec4f(tint, 1.));
    }
    output_rows[i] = corner;
}

// Fixed positions are important for Prism's light tree. Encode only the
// color, using the inverse of Prism's sRGB vertex decoding.
@compute @workgroup_size(256)
fn ember(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&rest) {
        return;
    }
    var corner = rest[i];
    let state = mix(previous[0], previous[1], settings.x);
    let group = corner.color & 255u;
    let exposed = smoothstep(0.114, 0.129, corner.p.z);
    let temperature = max(293., state[group] - 66. * (1. - exposed));
    // Wien approximation to Planck ratios relative to the calibrated 1225 K peak in each band.
    let exponent = vec3f(14387769.) / vec3f(625., 545., 460.);
    let relative = exp(exponent * (1. / 1225. - 1. / temperature));
    let rgb = saturate(relative * state.w);
    let color = select(1.055 * pow(rgb, vec3f(1. / 2.4)) - 0.055, 12.92 * rgb, rgb <= vec3f(0.0031308));
    corner.color = pack4x8unorm(vec4f(color, 1.));
    output_rows[i] = corner;
}
