// Included after reconstruct.wgsl. Identity is (birth sample, birth cell).
// Each checkpoint owns a fresh graph. No primitive index from the atomic
// triangle stream is meaningful across two samples.
struct Track {
    position: vec3f,
    uv: u32,
    normal: u32,
    mask: u32,
    identity: vec2u,
}

@group(0) @binding(7) var<storage, read> movement: array<vec4f>;
@group(0) @binding(8) var<storage, read> history: array<Track>;
@group(0) @binding(9) var<storage, read_write> proposal: array<u32>;
@group(0) @binding(10) var<storage, read_write> winners: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read_write> updated: array<Track>;
@group(0) @binding(12) var<uniform> birth: u32;

const INDEX_MASK = 0x3fffffu;
const NONE = 0xffffffffu;

fn coord(i: u32) -> vec3u {
    return (vec3u(i) / strides()) % grid.size;
}

// Missing or newly deposited markers must not drag history from another
// surface. Interpolate only measured, confidence-weighted displacements.
fn departure(p: vec3f) -> vec4f {
    let q = clamp((p - grid.origin) / grid.cell, vec3f(0), vec3f(grid.size - vec3u(2)));
    let base = dot(vec3u(floor(q)), strides());
    var flow = vec4f(0);
    for (var k = 0u; k < 8u; k++) {
        let delta = shift(k);
        let w = 1. - abs(fract(q) - vec3f(delta));
        let m = movement[base + dot(delta, strides())];
        flow += (w.x * w.y * w.z * m.w) * vec4f(m.xyz, 1.);
    }
    return vec4f(p + flow.xyz / max(flow.w, 1e-8), flow.w);
}

// A prior vertex has at most one successor. Quantized score in the top
// ten bits and the exact cell index below it make ties order independent.
@compute @workgroup_size(256)
fn nominate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) {
        return;
    }
    proposal[i] = NONE;
    if source[i].mask == 0u || source[i].position.z <= 0.018 {
        return;
    }
    let v = source[i];
    let back = departure(v.position);
    let q = (back.xyz - grid.origin) / grid.cell;
    if back.w < 0.45 || any(q < vec3f(1)) || any(q >= vec3f(grid.size - vec3u(1))) {
        return;
    }
    var best = 1.;
    var parent = NONE;
    let base = vec3u(floor(q)) - vec3u(1);
    for (var k = 0u; k < 27u; k++) {
        let delta = vec3u(k % 3u, (k / 3u) % 3u, k / 9u);
        let j = dot(base + delta, strides());
        if history[j].mask == 0u {
            continue;
        }
        let old = history[j];
        let offset = (back.xyz - old.position) / grid.cell;
        let agreement = dot(v.normal, unpack4x8snorm(old.normal).xyz);
        let drift = 2. * length(unpack2x16snorm(v.uv) - unpack2x16snorm(old.uv)) / grid.cell;
        if agreement < 0.60 || drift > 2. || abs(dot(offset, v.normal)) > 0.40 {
            continue;
        }
        let cost = dot(offset, offset) * 1.55 + (1. - agreement) + 0.12 * drift * drift;
        if cost < best {
            best = cost;
            parent = j;
        }
    }
    proposal[i] = parent;
    if parent != NONE {
        let score = 1u + u32(1022. * (1. - best) * min(back.w, 1.));
        atomicMax(&winners[parent], (score << 22u) | i);
    }
}

fn predecessor(i: u32) -> u32 {
    let old = proposal[i];
    if old == NONE {
        return NONE;
    }
    let claim = atomicLoad(&winners[old]);
    return select(NONE, old, (claim & INDEX_MASK) == i);
}

// A link survives only if its two endpoints were connected in the
// previous graph and remain connected by the current density crossings.
fn linked(i: u32, j: u32) -> bool {
    if j == NONE {
        return false;
    }
    let delta = vec3i(coord(j)) - vec3i(coord(i));
    if dot(delta, delta) != 1 {
        return false;
    }
    let axis = u32(abs(delta.y) + 2 * abs(delta.z));
    let face = 2u * axis + u32(j > i);
    return (history[i].mask & (1u << face)) != 0u;
}

// Look up the actual old quad, including turns between coordinate planes.
// Four isolated matches or a permutation with a crossed edge are insufficient.
fn previous_diagonal(ids: vec4u) -> u32 {
    if any(ids == vec4u(NONE)) {
        return NONE;
    }
    let a = vec3i(coord(ids.x));
    let b = vec3i(coord(ids.y));
    let c = vec3i(coord(ids.z));
    let d = vec3i(coord(ids.w));
    let u = b - a;
    let v = d - a;
    if dot(u, u) != 1 || dot(v, v) != 1 || dot(u, v) != 0 || any(c != a + u + v) {
        return NONE;
    }
    let axis = dot(vec3i(1) - abs(u) - abs(v), vec3i(0, 1, 2));
    let owner = max(max(ids.x, ids.y), max(ids.z, ids.w));
    let mask = history[owner].mask;
    if (mask & (64u << u32(axis))) == 0u {
        return NONE;
    }
    let alternate = (mask >> (9u + u32(axis))) & 1u;
    return alternate ^ u32(owner == ids.y || owner == ids.w);
}

fn area(a: vec3f, b: vec3f, c: vec3f, n: vec3f) -> f32 {
    return dot(cross(b - a, c - a), n);
}

// Low six bits describe adjacent cells. Higher triplets record the quads
// owned by this cell, their diagonals and which diagonals were inherited.
fn track_faces(i: u32, old: u32) -> u32 {
    var mask = source[i].mask;
    for (var axis = 0u; axis < 3u; axis++) {
        if (mask & (64u << axis)) == 0u {
            continue;
        }
        let b = strides()[(axis + 1u) % 3u];
        let c = strides()[(axis + 2u) % 3u];
        let a0 = source[i].position;
        let a1 = source[i-b].position;
        let a2 = source[i-b-c].position;
        let a3 = source[i-c].position;
        let n = cross(a2 - a0, a3 - a1);
        let first = min(area(a0, a1, a2, n), area(a0, a2, a3, n));
        let second = min(area(a0, a1, a3, n), area(a1, a2, a3, n));
        var diagonal = u32(first < 0.35 * second);
        let last = previous_diagonal(vec4u(old, predecessor(i-b), predecessor(i-b-c), predecessor(i-c)));
        if last != NONE && select(first, second, last == 1u) > 0.15 * max(first, second) {
            diagonal = last;
            mask |= 4096u << axis;
        }
        mask |= diagonal << (9u + axis);
    }
    return mask;
}

@compute @workgroup_size(256)
fn reconcile(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) {
        return;
    }
    var v = source[i];
    vertices[i].mask = 0u;
    updated[i].mask = 0u;
    if v.mask == 0u {
        return;
    }
    if v.position.z <= 0.018 {
        vertices[i] = v;
        return;
    }
    // Re-evaluate the particle isosurface before matching positions. This
    // keeps the stationary solution independent of the number of samples.
    let q = (v.position - grid.origin) / grid.cell;
    if all(q >= vec3f(1)) && all(q < vec3f(grid.size - vec3u(2))) {
        let sample = contour(q);
        let slope = length(sample.xyz);
        let outward = -sample.xyz / max(1e-8, slope);
        let trust = smoothstep(0.025, 0.13, slope) * smoothstep(0.32, 0.84, dot(v.normal, outward))
            * smoothstep(0.018, 0.075, v.position.z);
        let correction = clamp((sample.w - 0.5) / max(slope, 0.025), -0.12, 0.12);
        v.position += 0.93 * grid.cell * correction * trust * outward;
        v.normal = safe_normal(mix(v.normal, outward, 0.22 * trust));
    }
    let old = predecessor(i);
    var confidence = 0.;
    var identity = vec2u(birth, i);
    v.mask = track_faces(i, old);
    if old != NONE {
        var links = 0u;
        for (var a = 0u; a < 6u; a++) {
            if (v.mask & (1u << a)) == 0u {
                continue;
            }
            let step = strides()[a / 2u];
            let j = select(i - step, i + step, (a & 1u) != 0u);
            if linked(old, predecessor(j)) {
                links++;
            }
        }
        if links >= 2u {
            identity = history[old].identity;
            let back = departure(v.position);
            let offset = (history[old].position - back.xyz) / grid.cell;
            confidence = smoothstep(0.45, 0.94, back.w)
                * (1. - smoothstep(0.40, 0.80, length(offset)))
                * smoothstep(0.018, 0.075, v.position.z);
            // Keep the measured contour dominant along the normal. Limit
            // tangential drift when a moving strand acquires another cell.
            let normal_part = dot(offset, v.normal) * v.normal;
            v.position += grid.cell * confidence * (0.36 * offset - 0.34 * normal_part);
        }
    }

    var uv = material_at(v.position, unpack2x16snorm(v.uv));
    if confidence > 0. {
        let last = unpack4x8snorm(history[old].normal).xyz;
        let parallel = smoothstep(0.62, 0.93, dot(last, v.normal));
        let prior = unpack2x16snorm(history[old].uv);
        let drift = 2. * length(uv - prior) / grid.cell;
        let same_chart = 1. - smoothstep(0.5, 1.5, drift);
        v.normal = safe_normal(mix(v.normal, last, 0.62 * confidence * parallel));
        uv = mix(uv, prior, 0.67 * confidence * parallel * same_chart);
    }
    v.uv = pack2x16snorm(uv);
    v.mask |= RESOLVED_UV;
    updated[i] = Track(v.position, v.uv, pack4x8snorm(vec4f(v.normal, 0.)), v.mask, identity);
    vertices[i] = v;
}
