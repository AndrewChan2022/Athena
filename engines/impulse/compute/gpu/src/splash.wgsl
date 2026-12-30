// Fine splash. The first 384^2 records hold heights and vertical velocities.
// The next 768 hold cylindrical rim coordinates (radius, z, dr/dt, dz/dt).
struct Particle {
    pos: vec4f,
    vel: vec4f,
}
@group(0) @binding(0) var<uniform> clock: vec4f;
@group(0) @binding(1) var<storage, read> old: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> next: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> drops: array<Particle>;

const SIDE = 384u;
const RIM = SIDE * SIDE;
const COUNT = 768u;
const DX = 0.015;
const TAU = 6.283185307;

fn random(seed: u32) -> f32 {
    let x = seed * 747796405u + 2891336453u;
    let y = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return f32((y >> 22u) ^ y) * (1.0 / 4294967296.0);
}

fn height(xy: vec2f) -> f32 {
    let q = vec2u(clamp(xy / DX + 192., vec2f(0.), vec2f(383.)));
    return old[q.x + SIDE * q.y].x;
}

// Integrate the crown as a periodic string. Impulse variations at launch
// become fingers. Neighbour coupling damps short wavelengths as the rim expands.
fn rim(i: u32, t: f32) {
    let dt = clock.y;
    let a = TAU * f32(i) / f32(COUNT);
    let dir = vec2f(cos(a), sin(a));
    var p = old[RIM + i];
    if t < 0.0625 {
        p = vec4f(0.335, -0.05, 0., 0.);
    } else if p.z == 0. {
        let s = a + 0.021 * sin(7. * a) + 0.012 * cos(12. * a);
        let wave = 0.63 * sin(5. * s) + 0.32 * cos(9. * s) + 0.21 * sin(16. * s);
        let peaks = pow(0.5 + 0.5 * cos(17. * s + 1.6 * cos(5. * a)), 2.3);
        let lift = 2.56 + 0.69 * wave + peaks * (0.45 + 0.29 * sin(9. * a))
            + 0.48 * dir.y + 0.17 * sin(43. * a) + 0.082 * cos(69. * a) + 0.21 * cos(3. * a);
        p = vec4f(0.335, height(dir * 0.335), 1.23 + 0.13 * wave + 0.13 * cos(3. * a) + 0.08 * sin(13. * a), lift);
    } else if p.y > -0.18 {
        let left = old[RIM + (i + COUNT - 1u) % COUNT];
        let right = old[RIM + (i + 1u) % COUNT];
        let ds = p.x * TAU / f32(COUNT);
        let curvature = (left.xy + right.xy - 2. * p.xy) / (ds * ds);
        let acceleration = vec2f(-0.26, -9.81) + 0.006 * curvature;
        let v = p.zw + acceleration * dt;
        p = vec4f(p.xy + v * dt, v);
    }
    next[RIM + i] = p;
}

fn spray(i: u32, t: f32) {
    let dt = clock.y;
    let seed = i * 16u;
    let cluster = (i / 8u) * 53u;
    let launch = 0.088 + 0.265 * random(cluster + 3u) + 0.028 * random(seed);
    var p = drops[i];
    if t >= launch && t - dt < launch {
        let k = (u32(random(cluster + 5u) * 768.) + u32(9. * random(seed + 1u))) % COUNT;
        let q = old[RIM + k];
        let a = TAU * f32(k) / f32(COUNT);
        let dir = vec2f(cos(a), sin(a));
        let tangent = vec2f(-dir.y, dir.x);
        let size = 0.0014 + 0.0035 * random(seed + 4u) + 0.022 * pow(random(seed + 2u), 12.);
        let kick = 0.25 + 1.14 * random(cluster + 9u) + 0.8 * random(seed + 6u);
        if q.y > height(dir * q.x) {
            let drift = (random(seed + 7u) - 0.5) * 0.59;
            let speed = q.z + 1.18 * (random(seed + 8u) - 0.39);
            p.pos = vec4f(dir * q.x, q.y, size);
            p.vel = vec4f(speed * dir + drift * tangent, q.w + kick, 1.);
        }
    }
    if p.pos.w > 0. {
        let drag = 0.00052 / p.pos.w;
        p.vel = vec4f((p.vel.xyz - vec3f(0., 0., 9.81 * dt)) / (1. + drag * dt), 1.);
        p.pos = vec4f(p.pos.xyz + p.vel.xyz * dt, p.pos.w);
        if p.vel.z < 0. && p.pos.z < height(p.pos.xy) {
            p.pos.w = 0.;
        }
    }
    drops[i] = p;
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3u) {
    let t = clock.x - clock.w;
    let dt = clock.y;
    let i = id.x;
    if i < COUNT {
        rim(i, t);
    }
    if i < arrayLength(&drops) {
        spray(i, t);
    }
    let q = vec2u(i % SIDE, i / SIDE);
    if any(q == vec2u(0u)) || any(q == vec2u(SIDE - 1u)) {
        next[i] = vec4f(0.);
        return;
    }
    let xy = (vec2f(q) - 191.5) * DX;
    let h = old[i].x;
    let lap = old[i - 1u].x + old[i + 1u].x + old[i - SIDE].x + old[i + SIDE].x - 4. * h;
    var v = old[i].y + lap * (1.12 * 1.12 / (DX * DX)) * dt;
    if t >= 0. && t < 0.23 {
        let a = atan2(xy.y, xy.x);
        let r = length(xy);
        let ripple = 0.016 * sin(7. * a) + 0.012 * cos(11. * a) + 0.005 * sin(26. * a);
        let d = (r - 0.32 - t * 0.86 - ripple) / 0.085;
        let shape = 0.8 + 0.19 * sin(8. * a) + 0.28 * cos(13. * a) + 0.16 * sin(29. * a);
        let flank = (r - 0.52 - 0.65 * t + 0.75 * ripple) / 0.19;
        let ripples = cos(11. * flank - 12. * t) * exp(-flank * flank);
        let pressure = 29. * exp(-d*d) * shape - 59. * exp(-r*r / 0.039)
            + 9. * ripples * (1. + 0.32 * sin(17. * a));
        v += pressure * dt * sin(3.14159265 * t / 0.23);
    }
    let edge = 1. - smoothstep(2.35, 2.86, max(abs(xy.x), abs(xy.y)));
    v *= 0.991 * edge;
    next[i] = vec4f((h + v * dt) * edge, v, 0., 0.);
}
