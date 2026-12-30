// Included after reconstruct.wgsl. One signed density, normal, material
// coordinate and time derivative per node at the two bracketing ticks.
struct Key {
    level: f32,
    rate: f32,
    normal: u32,
    uv: u32,
}

@group(0) @binding(7) var<storage, read> flow: array<vec4f>;
@group(0) @binding(8) var<storage, read_write> output_key: array<Key>;
@group(0) @binding(9) var<uniform> time: f32;
@group(0) @binding(10) var<storage, read> first: array<Key>;
@group(0) @binding(11) var<storage, read> last: array<Key>;
@group(0) @binding(12) var<storage, read> cases: array<u32>;

const NO_RATE = 1000.;

@compute @workgroup_size(256)
fn capture_key(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    let p = field[i];
    let coord = (vec3u(i) / strides()) % grid.size;
    let x = grid.origin + vec3f(coord) * grid.cell;
    let rest = x + p.xyz;
    var uv = 0.5 * vec2f(rest.x, rest.y + 0.24 * rest.z);
    var key = Key(p.w - 0.5, NO_RATE, 0u, pack2x16snorm(uv));
    if any(coord == vec3u(0)) || any(coord + vec3u(1) >= grid.size) {
        output_key[i] = key;
        return;
    }
    var grad = vec3f(0);
    for (var a = 0u; a < 3u; a++) {
        let delta = strides()[a];
        grad[a] = 0.5 * (field[i - delta].w - field[i + delta].w);
    }
    if dot(grad, grad) < 1e-12 {
        output_key[i] = key;
        return;
    }
    // The displacement points backward. Use the measured normal speed
    // where neighbouring slots agree and a secant at new interfaces.
    if time > 0. && flow[i].w > 0.55 {
        key.rate = -dot(grad, flow[i].xyz) / (grid.cell * time);
    }
    var n = normalize(grad);
    if x.z > 0.018 && p.w > 0.015 {
        var normals = vec3f(0);
        var material = vec2f(0);
        var total = 0.;
        for (var k = 0u; k < 8u; k++) {
            let v = source[i - dot(shift(k), strides())];
            if (v.mask & RESOLVED_UV) == 0u {
                continue;
            }
            let dx = x - v.position;
            let delta = 0.5 * vec2f(dx.x, dx.y + 0.24 * dx.z);
            let candidate = unpack2x16snorm(v.uv) + delta;
            let chart = 1. - smoothstep(0.5, 1.5, length(candidate - uv) / grid.cell);
            let weight = smoothstep(0.35, 0.96, dot(v.normal, n)) * chart;
            normals += weight * v.normal;
            material += weight * candidate;
            total += weight;
        }
        if total > 0. {
            let blend = smoothstep(0., 2., total);
            n = safe_normal(mix(n, normals / total, blend * 0.68));
            key.uv = pack2x16snorm(mix(uv, material / total, blend * 0.70));
        }
    }
    key.normal = pack4x8snorm(vec4f(n, length(grad)));
    output_key[i] = key;
}

// Constrain both Bezier controls to an ordered interval. A neck can
// disappear once, never ring back into existence inside the same tick.
fn slope(rate: f32, secant: f32) -> f32 {
    if rate == NO_RATE {
        return secant;
    }
    return sign(secant) * clamp(sign(secant) * rate, 0., 1.5 * abs(secant));
}

fn interpolate_key(a: Key, b: Key, t: f32) -> Key {
    let d = b.level - a.level;
    let s = 1. - t;
    let level = mix(a.level, b.level, t * t * (3. - 2. * t))
        + s * t * (s * slope(a.rate, d) - t * slope(b.rate, d));
    // A vacuum sample has no material chart. Transport the populated
    // side to an emerging crossing without averaging in empty space.
    let w = vec2f(s, t) * max(vec2f(0.), vec2f(a.level, b.level) + 0.5);
    let f = w.y / max(w.x + w.y, 1e-9);
    let uv = mix(unpack2x16snorm(a.uv), unpack2x16snorm(b.uv), f);
    let n = mix(unpack4x8snorm(a.normal), unpack4x8snorm(b.normal), t);
    return Key(level, 0., pack4x8snorm(n), pack2x16snorm(uv));
}

@compute @workgroup_size(256)
fn evaluate_time(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&first) {
        return;
    }
    if time == 0. {
        output_key[i] = first[i];
        return;
    }
    output_key[i] = interpolate_key(first[i], last[i], time);
}

fn crossing(i: u32, q: vec3u, edge: u32) -> Corner {
    let u = shift(edge & 7u);
    let v = shift((edge >> 3u) & 7u);
    let a = first[i + dot(u, strides())];
    let b = first[i + dot(v, strides())];
    // A linear edge root cuts corners on thin convex tips. One bounded
    // Newton step on the monotone Hermite edge retains the shared root
    // and the same zero-area limit on either side of a change in sign.
    let na = unpack4x8snorm(a.normal);
    let nb = unpack4x8snorm(b.normal);
    let axis = vec3f(v - u);
    let d = b.level - a.level;
    let left = slope(-na.w * dot(na.xyz, axis), d);
    let right = slope(-nb.w * dot(nb.xyz, axis), d);
    let r = -a.level / d;
    let s = 1. - r;
    let error = s * r * (s * (left - d) - r * (right - d));
    let derivative = left * s * s + 2. * (3. * d - left - right) * s * r + right * r * r;
    let correction = error * sign(d) / max(abs(derivative), 1e-6);
    let t = r - clamp(correction, -0.45 * s, 0.45 * r);
    let p = grid.origin + (vec3f(q + u) + axis * t) * grid.cell;
    let n = mix(na.xyz, nb.xyz, t);
    let support = smoothstep(vec2f(0.), vec2f(0.18), vec2f(a.level, b.level) + 0.5);
    let w = vec2f(1. - t, t) * support;
    let f = w.y / max(w.x + w.y, 1e-9);
    let dx = 0.5 * grid.cell * vec2f(axis.x, axis.y + 0.24 * axis.z);
    let uv = mix(unpack2x16snorm(a.uv), unpack2x16snorm(b.uv), f) + (t - f) * dx;
    return substrate(Corner(p, pack2x16snorm(uv), safe_normal(n), 0u));
}

@compute @workgroup_size(256)
fn polygonize(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&first) {
        return;
    }
    let q = (vec3u(i) / strides()) % grid.size;
    if any(q + vec3u(1) >= grid.size) {
        return;
    }
    var mask = 0u;
    for (var k = 0u; k < 8u; k++) {
        if first[i + dot(shift(k), strides())].level >= 0. {
            mask |= 1u << k;
        }
    }
    if mask == 0u || mask == 255u {
        return;
    }
    let row = mask * 13u;
    for (var j = 1u; j <= cases[row]; j++) {
        let code = cases[row + j];
        let a = crossing(i, q, code);
        let b = crossing(i, q, code >> 6u);
        let c = crossing(i, q, code >> 12u);
        let n = cross(b.position - a.position, c.position - a.position);
        if dot(n, n) == 0. {
            continue;
        }
        let base = 3u * atomicAdd(&count, 1u);
        if base + 2u < arrayLength(&triangles) {
            triangles[base] = a;
            triangles[base + 1u] = b;
            triangles[base + 2u] = c;
        }
    }
}
