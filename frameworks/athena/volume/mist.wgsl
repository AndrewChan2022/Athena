// Advect the optical residue of the wick. Positions are in gas units.
struct Params {
    tip: vec3f,
    dt: f32,
    span: vec3f,
    tick: f32,
    fraction: f32,
    extinction: f32,
}

struct Marker {
    start: vec3f,
    age: f32,
    end: vec3f,
    mass: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gas: array<vec4f>;
@group(0) @binding(2) var<storage, read> wick: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> markers: array<Marker>;
@group(0) @binding(4) var<storage, read_write> density: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> base: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> majorant: atomic<u32>;

const SIZE = vec3u(320u, 64u, 192u);
const N = SIZE.x * SIZE.y * SIZE.z;
const OPTICAL = N + 1u + N / 512u;
const OLD_OPTICAL = 128u * 128u * 128u + 4097u;
const FIXED = 262144.;
const BATCH = 1024u;

fn coord(i: u32, size: vec3u) -> vec3u {
    return vec3u(i % size.x, (i / size.x) % size.y, i / (size.x * size.y));
}

fn address(q: vec3u) -> u32 {
    return q.x + SIZE.x * (q.y + SIZE.y * q.z);
}

fn corner(i: u32) -> vec3u {
    return vec3u(i, i >> 1u, i >> 2u) & vec3u(1u);
}

fn weight(f: vec3f, c: vec3u) -> f32 {
    let w = select(1. - f, f, c != vec3u(0u));
    return w.x * w.y * w.z;
}

fn source_index(q: vec3u) -> u32 {
    let p = min(q, vec3u(127u));
    return p.x + 128u * (p.y + 128u * p.z);
}

fn face(p: vec3f, axis: u32) -> f32 {
    var q = p;
    q[axis] -= 0.5;
    q = clamp(q, vec3f(0.), vec3f(127.));
    var value = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        value += weight(fract(q), c) * gas[2u * source_index(vec3u(q) + c)][axis];
    }
    return value;
}

// Add divergence-free shear modes below the resolved jet scale. Their
// crests travel with the draft. They never depend on a render frame or seed.
fn shear(p: vec3f, k: vec3f, phase: f32) -> vec3f {
    let axis = vec3f(0.2, 1., 0.1);
    return normalize(cross(k, axis)) * sin(dot(k, p) + phase);
}

fn velocity(p: vec3f, t: f32) -> vec3f {
    let q = 128. * p / params.span - 0.5;
    let flow = vec3f(face(q, 0u), face(q, 1u), face(q, 2u));
    let d = p - params.tip;
    let v = d + t * vec3f(1.74, 0., -0.45);
    let rolls = shear(v, vec3f(12., -3., 11.), 2.3 * t)
        + shear(v, vec3f(-9., 7., 16.), -3.1 * t);
    let eddies = shear(v, vec3f(-27., -5., 17.), 4.6 * t)
        + shear(v, vec3f(19., 12., 24.), -6. * t);
    let wake = smoothstep(0.025, 0.51, -d.x);
    // Paired cross-stream rolls stretch the initially flattened vent.
    // These modes induce rotation along the jet, redistributing existing
    // marker mass into thin sheets without adding density.
    let axis = vec3f(1., 0., 0.);
    let k = vec3f(3.2, 17., -6.);
    let l = vec3f(-4.3, 8., 19.);
    let pair = normalize(cross(axis, k)) * sin(dot(k, v) + 2. * t)
        + normalize(cross(axis, l)) * sin(dot(l, v) - t);
    return flow + wake * (0.46 * rolls + 0.084 * eddies + 1.1 * pair);
}

@compute @workgroup_size(128)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let t = params.tick * params.dt;
    var particle = markers[i];
    var h = params.dt;
    if i / BATCH == u32(params.tick) % (arrayLength(&markers) / BATCH) {
        // Gaussian vent, integrated with a stratified disk and a staggered
        // birth time. The support integral is pi^(3/2) * (radius/4)^3.
        let mass = wick[2].w * h * 0.000059291 / f32(BATCH);
        if mass <= 0. {
            markers[i].mass = 0.;
            return;
        }
        let j = f32(i % BATCH);
        let u = fract((j + 0.5) / f32(BATCH) + fract(params.tick * 0.75487767));
        let r = 0.034 * sqrt(-log(max(1. - u, 0.000001)));
        let theta = 2.399963 * j + params.tick * 0.47;
        let origin = params.tip + vec3f(0., 5.22 * r * cos(theta), wick[3].x + 0.55 * r * sin(theta));
        h *= fract((j + 0.5) * 0.41421356);
        particle = Marker(origin, 0., origin, mass);
    }
    if particle.mass <= 0. {
        return;
    }
    let a = particle.end;
    let mid = a + 0.5 * h * velocity(a, t);
    let b = a + h * velocity(mid, t + 0.5 * h);
    if any(b < vec3f(0.)) || any(b >= params.span) {
        markers[i].mass = 0.;
        return;
    }
    markers[i] = Marker(a, particle.age + h, b, particle.mass);
}

@compute @workgroup_size(128)
fn deposit(@builtin(global_invocation_id) id: vec3u) {
    let marker = markers[id.x];
    let age = marker.age - (1. - params.fraction) * params.dt;
    if marker.mass <= 0. || age <= 0. {
        return;
    }
    let birth = min(1., age / max(marker.age, 1e-9));
    let p = mix(marker.start, marker.end, min(params.fraction, birth));
    let q = p * vec3f(SIZE) / params.span - 0.5;
    let dx = params.span / vec3f(SIZE);
    let lifetime = 1. - smoothstep(0.78, 1.30, age);
    let signal = marker.mass * lifetime * exp(-0.88 * age) / (dx.x * dx.y * dx.z);
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let v = vec3i(floor(q)) + vec3i(c);
        if all(v >= vec3i(0)) && all(v < vec3i(SIZE)) {
            atomicAdd(&density[address(vec3u(v))], u32(round(FIXED * signal * weight(fract(q), c))));
        }
    }
}

@compute @workgroup_size(128)
fn pack(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = (vec3f(coord(i, SIZE)) + 0.5) / vec3f(SIZE);
    let q = clamp(128. * p - 0.5, vec3f(0.), vec3f(127.));
    var thermal = vec4f(0.);
    var scatter = vec4f(0.);
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let j = source_index(vec3u(q) + c);
        let w = weight(fract(q), c);
        thermal += w * base[j];
        scatter += w * base[OLD_OPTICAL + j];
    }
    // Only replace cooled aerosol. Hot soot and all emission stay on
    // the thermochemical field. Retain a diffuse fraction in the wake.
    let g = scatter.a / max(thermal.a, 1e-10);
    let keep = 1. - 0.96 * smoothstep(0.24, 0.44, g);
    let sigma = min(210., f32(atomicLoad(&density[i])) * (params.extinction / FIXED));
    let optics = vec4f(vec3f(0.83, 0.92, 1.) * (26. / 32.), 0.45);
    output[i] = vec4f(thermal.rgb, keep * thermal.a + sigma);
    output[OPTICAL + i] = keep * scatter + sigma * optics;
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
