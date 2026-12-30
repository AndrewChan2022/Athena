// Passive optical transport on the 128^3 grid. The 64^3 MAC solver
// owns momentum, mass and energy. The fine scalar has no feedback.
@group(0) @binding(0) var<storage, read> gas: array<vec4f>;
@group(0) @binding(1) var<storage, read> previous: array<f32>;
@group(0) @binding(2) var<storage, read_write> predictor: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> wick: array<vec4f>;
struct Source {
    origin: vec3f,
    dt: f32,
    time: f32,
}
@group(0) @binding(5) var<uniform> source: Source;

const DX = vec3f(0.0125, 0.0125, 0.025);

fn address(q: vec3u, size: u32) -> u32 {
    return q.x + size * (q.y + size * q.z);
}

fn cell(i: u32) -> vec3f {
    return vec3f(f32(i % 128u), f32((i / 128u) % 128u), f32(i / 16384u));
}

fn corner(k: u32) -> vec3u {
    return vec3u(k, k >> 1u, k >> 2u) & vec3u(1u);
}

fn weight(f: vec3f, c: vec3u) -> f32 {
    let w = select(1. - f, f, c != vec3u(0u));
    return w.x * w.y * w.z;
}

// Interpolate each staggered component at its own face locations.
fn face(p: vec3f, axis: u32) -> f32 {
    var sample = p;
    sample[axis] -= 0.5;
    let q = clamp(sample, vec3f(0.), vec3f(63.));
    var v = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let j = address(min(vec3u(q) + c, vec3u(63u)), 64u);
        v += weight(fract(q), c) * gas[2u * j][axis];
    }
    return v;
}

// Divergence-free modes of a moving stream function. The individual
// wave vectors and velocities are orthogonal. Different phase speeds
// stretch the fine tracer without reseeding noise at each shutter.
fn roll(p: vec3f, axis: vec3f, k: vec3f, phase: f32) -> vec3f {
    return normalize(cross(axis, k)) * sin(dot(k, p) + phase);
}

fn eddies(position: vec3f, velocity: vec3f) -> vec3f {
    let t = source.time;
    let p = position - source.origin - vec3f(0., 0., 0.61 * t);
    let a = vec3f(0., 1., 0.);
    let b = vec3f(0.4, 0.9, 0.);
    let large = roll(p, a, vec3f(16., 4., 17.), 1.7 * t)
        + roll(p, a, vec3f(-19., 6., 14.), -2.3 * t);
    let small = roll(p, b, vec3f(35., -9., 23.), 3.1 * t)
        + roll(p, b, vec3f(-27., 16., 31.), -3.8 * t);
    let wake = smoothstep(0.015, 0.24, position.z - source.origin.z);
    let amplitude = (1. - wick[0].y) * wake * min(1., length(velocity) / 0.55);
    return amplitude * (0.19 * large + 0.105 * small);
}

@compute @workgroup_size(128)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let p = cell(id.x);
    let q = (p + 0.5) * 0.5 - 0.5;
    let velocity = vec3f(face(q, 0u), face(q, 1u), face(q, 2u));
    let delta = source.dt * (velocity + eddies((p + 0.5) * DX, velocity)) / DX;
    let back = p - delta;
    var density = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let x = vec3i(floor(back)) + vec3i(c);
        if all(x >= vec3i(0)) && all(x < vec3i(128)) {
            density += weight(fract(back), c) * previous[address(vec3u(x), 128u)];
        }
    }
    predictor[id.x] = vec4f(delta, density);
}

@compute @workgroup_size(128)
fn correct(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = cell(i);
    let step = predictor[i];
    let back = p - step.xyz;
    let ahead = p + step.xyz;
    let q = clamp((p + 0.5) * 0.5 - 0.5, vec3f(0.), vec3f(63.));
    var reversed = 0.;
    var lo = 1e9;
    var hi = 0.;
    var coarse = vec2f(0.);
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let upstream = vec3i(floor(back)) + vec3i(c);
        var old = 0.;
        if all(upstream >= vec3i(0)) && all(upstream < vec3i(128)) {
            old = previous[address(vec3u(upstream), 128u)];
        }
        lo = min(lo, old);
        hi = max(hi, old);
        let downstream = vec3i(floor(ahead)) + vec3i(c);
        if all(downstream >= vec3i(0)) && all(downstream < vec3i(128)) {
            reversed += weight(fract(ahead), c) * predictor[address(vec3u(downstream), 128u)].w;
        }
        let j = address(min(vec3u(q) + c, vec3u(63u)), 64u);
        coarse += weight(fract(q), c) * gas[2u * j + 1u].xy;
    }
    // Limit MacCormack corrections to the departure stencil. Seed hot
    // combustion products from the solver. In the cool plume the wick
    // vents through a narrower core than the gas source.
    let transported = clamp(step.w + 0.5 * (previous[i] - reversed), lo, hi);
    let v = ((p + 0.5) * DX - source.origin - vec3f(0., 0., wick[3].x)) / 0.0175;
    let injection = source.dt * wick[2].w * 3.3 * exp(-dot(v, v));
    let density = transported * exp(-0.87 * source.dt) + injection;
    output[i] = mix(density, coarse.x, smoothstep(0.10, 0.38, coarse.y));
}
