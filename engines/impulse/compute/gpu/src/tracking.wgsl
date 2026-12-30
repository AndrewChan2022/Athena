// Backtrace with measured marker displacements. FLIP marker velocities alone
// do not include the pressure, collision and advection corrections.
struct Anchor {
    position: vec3f,
    generation: u32,
}

@group(0) @binding(10) var<storage, read_write> anchors: array<Anchor>;
@group(0) @binding(11) var<storage, read> previous: array<vec4f>;
@group(0) @binding(12) var<uniform> age: f32;
@group(0) @binding(13) var<storage, read_write> backtrace: array<vec4f>;

@compute @workgroup_size(256)
fn remember(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] || points[i].pos.w <= 0. {
        return;
    }
    let slot = slots[i];
    anchors[slot.x] = Anchor(points[i].pos.xyz, slot.y);
}

// Interpolate rest displacement with normalized support, keeping the empty
// side of a moving sheet from biasing its material towards world space.
fn trace_field(q: vec3f) -> vec4f {
    let n = lattice.size;
    if any(q < vec3f(0)) || any(q >= vec3f(n - vec3u(1))) {
        return vec4f(0);
    }
    let f = fract(q);
    let stride = vec3u(1, n.x, n.x * n.y);
    let base = dot(vec3u(floor(q)), stride);
    var sum = vec4f(0);
    for (var k = 0u; k < 8u; k++) {
        let shift = vec3u(k, k >> 1u, k >> 2u) & vec3u(1);
        let weight = 1. - abs(f - vec3f(shift));
        let old = previous[base + dot(shift, stride)];
        sum += weight.x * weight.y * weight.z * old.w * vec4f(old.xyz, 1.);
    }
    return vec4f(sum.xyz / max(sum.w, 1e-10), sum.w);
}

@compute @workgroup_size(256)
fn transport(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    let now = field[i];
    if now.w < 0.015 {
        return;
    }
    let n = lattice.size;
    let q = vec3u(i % n.x, i / n.x % n.y, i / (n.x * n.y));
    let x = bins.lower_pitch.xyz + vec3f(q) * lattice.cell;
    let center = bin_at(x);
    var weight = 0.;
    var matched = 0.;
    var motion = vec3f(0);
    var spread = 0.;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var s = run.x; s < run.y; s++) {
            let j = ids[s];
            let p = points[j].pos;
            if p.w <= 0. {
                continue;
            }
            let w = poly6(x - p.xyz);
            if w <= 0. {
                continue;
            }
            weight += w;
            let slot = slots[j];
            let old = anchors[slot.x];
            if old.generation == 0u || old.generation != slot.y {
                continue;
            }
            let dx = old.position - p.xyz;
            matched += w;
            motion += w * dx;
            spread += w * dot(dx, dx);
        }
    }
    if matched <= 1e-8 {
        return;
    }
    motion /= matched;
    let variance = max(0., spread / matched - dot(motion, motion));
    let cell2 = lattice.cell * lattice.cell;
    let support = smoothstep(0.40, 0.97, matched / weight);
    let flow = 1. - smoothstep(0.04, 0.9, variance / cell2);
    // When neighbours move in opposite directions the nearer half wins
    // alternately. Keep coherent translation, suppress that false drift.
    let agreement = dot(motion, motion) / max(1e-20, spread / matched);
    motion *= smoothstep(0.30, 0.70, agreement);
    let old = trace_field(vec3f(q) + motion / lattice.cell);
    let overlap = smoothstep(0.015, 0.22, min(now.w, old.w));
    let confidence = support * flow * overlap;

    // Use the same advected contour across cell ownership changes. Only
    // correct small density changes. Fresh surfaces and opened gaps win.
    let difference = old.w - now.w;
    let compatible = 1. - smoothstep(0.12, 0.42, abs(difference));
    let shape = confidence * compatible * exp(-age / 0.009);
    let level = now.w + shape * clamp(difference, -0.10, 0.10);

    // old.xyz is a displacement relative to the departure point.
    let carried = old.xyz + motion;
    let drift = length(carried - now.xyz);
    let same_sheet = 1. - smoothstep(1.5, 4., drift / bins.lower_pitch.w);
    if arrayLength(&backtrace) == arrayLength(&field) {
        backtrace[i] = vec4f(motion, confidence * same_sheet);
    }
    let lock = confidence * compatible * same_sheet * exp(-age / 0.032);
    field[i] = vec4f(mix(now.xyz, carried, lock), level);
}
