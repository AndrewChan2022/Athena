// Surface nets. Each crossed cell owns one shared vertex. Each sign-changing
// edge owns one quad, including the undersides of films and detached pieces.
struct Layout {
    size: vec3u,
    cell: f32,
    origin: vec3f,
    half_width: f32,
}

struct Corner {
    position: vec3f,
    uv: u32,
    normal: vec3f,
    mask: u32,
}

@group(0) @binding(0) var<uniform> grid: Layout;
@group(0) @binding(1) var<storage, read> field: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vertices: array<Corner>;
@group(0) @binding(3) var<storage, read> source: array<Corner>;
@group(0) @binding(4) var<storage, read_write> triangles: array<Corner>;
@group(0) @binding(5) var<storage, read_write> count: atomic<u32>;

fn strides() -> vec3u {
    return vec3u(1, grid.size.x, grid.size.x * grid.size.y);
}

fn safe_normal(n: vec3f) -> vec3f {
    if dot(n, n) < 1e-12 {
        return vec3f(0, 0, 1);
    }
    return normalize(n);
}

fn shift(k: u32) -> vec3u {
    return vec3u(k, k >> 1u, k >> 2u) & vec3u(1);
}

@group(0) @binding(6) var<storage, read_write> filtered: array<vec4f>;

// Smooth the scalar field before classifying sign changes. A surface net
// can then change its neighbours without moving the underlying contour.
// Keep gradients across separated material charts out of the average.
@compute @workgroup_size(256)
fn filter_contour(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    let p = field[i];
    let q = (vec3u(i) / strides()) % grid.size;
    filtered[i] = p;
    if p.w <= 0.01 || any(q == vec3u(0)) || any(q + vec3u(1) >= grid.size) {
        return;
    }
    var sum = vec4f(p.xyz * p.w * 2., 2. * p.w);
    var level = 0.;
    for (var j = 0u; j < 6u; j++) {
        let step = strides()[j / 2u];
        let other = field[select(i - step, i + step, (j & 1u) != 0u)];
        let delta = other.xyz - p.xyz;
        let w = other.w / (1. + dot(delta, delta) / (9. * grid.cell * grid.cell));
        sum += w * vec4f(other.xyz, 1.);
        level += other.w;
    }
    let blend = smoothstep(0.015, 0.08, abs(grid.origin.z + f32(q.z) * grid.cell));
    let density = mix(p.w, level / 6., 0.36 * blend);
    filtered[i] = vec4f(mix(p.xyz, sum.xyz / sum.w, blend), density);
}

// Fit a local mid-surface in lattice units where a stretched sheet has
// fallen below the contour threshold. Keep the original displacement
// chart. A separate input field makes support independent of work order.
@compute @workgroup_size(256)
fn recover_sheet(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    let p = field[i];
    let q = (vec3u(i) / strides()) % grid.size;
    if p.w <= 0.015 || filtered[i].w >= 0.82 || any(q < vec3u(2)) || any(q + vec3u(2) >= grid.size) {
        return;
    }
    var weight = 0.;
    var first = vec3f(0.);
    var second = mat3x3f();
    for (var z = -2; z <= 2; z++) {
        for (var y = -2; y <= 2; y++) {
            for (var x = -2; x <= 2; x++) {
                let offset = vec3i(x, y, z);
                let d = vec3f(offset);
                let spatial = max(0., 1. - dot(d, d) / 8.);
                if spatial == 0. {
                    continue;
                }
                let neighbor = field[dot(vec3u(vec3i(q) + offset), strides())];
                if neighbor.w <= 0.15 {
                    continue;
                }
                let drift = (neighbor.xyz - p.xyz) / grid.cell;
                let same_chart = 1. - smoothstep(4., 25., dot(drift, drift));
                let w = spatial * same_chart * smoothstep(0.15, 0.85, neighbor.w);
                first += w * d;
                second += mat3x3f(d * d.x, d * d.y, d * d.z) * w;
                weight += w;
            }
        }
    }
    if weight < 1.6 {
        return;
    }
    let mean = first / weight;
    let covariance = second * (1. / weight) - mat3x3f(mean * mean.x, mean * mean.y, mean * mean.z);
    // A stable normal estimate from the largest principal minor. Require
    // support in two directions, rejecting single strands and isolated beads.
    let a = cross(covariance[1], covariance[2]);
    let b = cross(covariance[2], covariance[0]);
    let c = cross(covariance[0], covariance[1]);
    var n = a;
    if b.y > a.x {
        n = b;
    }
    if c.z > max(a.x, b.y) {
        n = c;
    }
    if dot(n, n) < 0.0001 {
        return;
    }
    n = normalize(n);
    let thickness = max(0., dot(n, covariance * n));
    let trace = covariance[0].x + covariance[1].y + covariance[2].z;
    let tangent = trace - thickness;
    let area = dot(n, mat3x3f(a, b, c) * n);
    let minor = 0.5 * (tangent - sqrt(max(0., tangent * tangent - 4. * area)));
    let height = dot(n, mean);
    let edge = length(mean - height * n);
    let planar = smoothstep(0.26, 0.56, minor) * (1. - smoothstep(0.30, 0.65, thickness));
    let inside = 1. - smoothstep(0.38, 0.94, edge);
    let confidence = planar * inside * smoothstep(1.6, 4.5, weight);
    // A single-cell half-width is the minimum renderable cross-section.
    // Do not grow the contour outside the tangent disk or reconnect a cut.
    let profile = clamp(0.5 + 0.46 * (0.90 - abs(height)), 0., 0.90);
    let initial = filtered[i].w;
    filtered[i].w = mix(initial, max(initial, profile), confidence);
}

struct Section {
    tip: vec4f,
    root: vec4f,
}

@group(0) @binding(7) var<storage, read> sections: array<Section>;
@group(0) @binding(8) var<storage, read> counts: array<u32>;

// A density kernel wider than a thinning neck fills the gap. Constrain the
// half-density isosurface near the narrow section before tracking and sweep.
// Read only this voxel and use a minimum for overlapping sections.
@compute @workgroup_size(256)
fn thin_contour(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&filtered) || filtered[i].w <= 0.01 {
        return;
    }
    let q = (vec3u(i) / strides()) % grid.size;
    let x = grid.origin + grid.cell * vec3f(q);
    let initial = filtered[i].w;
    var level = initial;
    for (var j = 0u; j < counts[1]; j++) {
        let bridge = sections[j];
        let radius = bridge.tip.w;
        let full = bridge.root.w;
        let span = bridge.root.xyz - bridge.tip.xyz;
        let offset = x - bridge.tip.xyz;
        let t = dot(offset, span) / max(dot(span, span), 1e-12);
        if t <= 0. || t >= 1. {
            continue;
        }
        let radial = length(offset - t * span);
        let axial = 1. - smoothstep(0.08, 0.45, abs(t - 0.5));
        let influence = 1. - smoothstep(full, full + grid.cell, radial);
        let drainage = 1. - smoothstep(0.25, 1., radius / full);
        let profile = max(0., 0.5 + (radius - radial) / (2. * grid.cell));
        level = min(level, mix(initial, profile, axial * influence * drainage));
    }
    filtered[i].w = level;
}

@compute @workgroup_size(256)
fn cells(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    vertices[i].mask = 0u;
    let q = (vec3u(i) / strides()) % grid.size;
    if any(q + vec3u(1) >= grid.size) {
        return;
    }
    var samples: array<vec4f, 8>;
    var inside = 0u;
    for (var k = 0u; k < 8u; k++) {
        samples[k] = field[i + dot(shift(k), strides())];
        if samples[k].w >= 0.5 {
            inside |= 1u << k;
        }
    }
    if inside == 0u || inside == 255u {
        return;
    }

    var sum = vec3f(0);
    var displacement = vec3f(0);
    var normal = vec3f(0);
    var crossings = 0.;
    var faces = 0u;
    for (var a = 0u; a < 3u; a++) {
        let b = (a + 1u) % 3u;
        let c = (a + 2u) % 3u;
        for (var j = 0u; j < 4u; j++) {
            let lo = ((j & 1u) << b) | ((j >> 1u) << c);
            let hi = lo | (1u << a);
            let u = samples[lo];
            let v = samples[hi];
            normal[a] += u.w - v.w;
            if (u.w >= 0.5) == (v.w >= 0.5) {
                continue;
            }
            let t = (0.5 - u.w) / (v.w - u.w);
            sum += mix(vec3f(shift(lo)), vec3f(shift(hi)), t);
            let w = vec2f(1. - t, t) * vec2f(u.w, v.w);
            displacement += (u.xyz * w.x + v.xyz * w.y) / (w.x + w.y);
            crossings += 1.;
            if j == 0u {
                faces |= 64u << a;
            }
            faces |= 1u << (2u * b + (j & 1u));
            faces |= 1u << (2u * c + (j >> 1u));
        }
    }
    let p = grid.origin + (vec3f(q) + sum / crossings) * grid.cell;
    let rest = p + displacement / crossings;
    let uv = vec2f(rest.x, rest.y + 0.24 * rest.z);
    vertices[i] = Corner(p, pack2x16snorm(0.5 * uv), safe_normal(normal), faces);
}

// Use shared surface faces only. Do not smooth across a gap between sheets.
@compute @workgroup_size(256)
fn relax(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) {
        return;
    }
    // The ping-pong destination still contains the last projection.
    // Retire every vacated cell before it can re-enter the next pass.
    vertices[i].mask = 0u;
    if source[i].mask == 0u {
        return;
    }
    var v = source[i];
    var sum = vec3f(0);
    var normals = vec3f(0);
    var tex = vec2f(0);
    var weights = 0.;
    var n = 0.;
    let uv = unpack2x16snorm(v.uv);
    for (var a = 0u; a < 6u; a++) {
        if (v.mask & (1u << a)) == 0u {
            continue;
        }
        let step = strides()[a / 2u];
        let other = source[select(i - step, i + step, (a & 1u) != 0u)];
        sum += other.position;
        normals += other.normal;
        n += 1.;
        let coord = unpack2x16snorm(other.uv);
        let delta = coord - uv;
        let weight = 1. / (1. + 2000. * dot(delta, delta));
        tex += weight * coord;
        weights += weight;
    }
    v.position = mix(v.position, sum / n, 0.32);
    v.normal = safe_normal(mix(v.normal, normals / n, 0.58));
    v.uv = pack2x16snorm(mix(uv, tex / weights, 0.28));
    vertices[i] = v;
}

// Catmull-Rom reconstruction gives a continuous gradient across cell faces.
// Evaluate its value and analytic derivatives at the *relaxed* vertex.
fn cubic_weights(t: f32) -> vec4f {
    return vec4f(0., 1., 0., 0.) + 0.5 * t * (vec4f(-1., 0., 1., 0.)
        + t * (vec4f(2., -5., 4., -1.) + t * vec4f(-1., 3., -3., 1.)));
}

fn cubic_derivative(t: f32) -> vec4f {
    return 0.5 * vec4f(-1., 0., 1., 0.)
        + t * (vec4f(2., -5., 4., -1.) + 1.5 * t * vec4f(-1., 3., -3., 1.));
}

fn contour(q: vec3f) -> vec4f {
    let base = dot(vec3u(floor(q)) - vec3u(1), strides());
    let f = fract(q);
    let wx = cubic_weights(f.x);
    let wy = cubic_weights(f.y);
    let wz = cubic_weights(f.z);
    let dx = cubic_derivative(f.x);
    let dy = cubic_derivative(f.y);
    let dz = cubic_derivative(f.z);
    var result = vec4f(0);
    for (var z = 0u; z < 4u; z++) {
        for (var y = 0u; y < 4u; y++) {
            let i = base + dot(vec3u(0, y, z), strides());
            let row = vec4f(field[i].w, field[i+1u].w, field[i+2u].w, field[i+3u].w);
            let value = dot(row, wx);
            result += vec4f(dot(row, dx) * wy[y] * wz[z], value * dy[y] * wz[z],
                value * wy[y] * dz[z], value * wy[y] * wz[z]);
        }
    }
    return result;
}

// Relaxation shrinks convex tips and pinches narrow bridges. Restore their
// normal position with one bounded Newton step. Keep the relaxed solution
// at saddle points, on the other side of a fold or near the domain halo.
@compute @workgroup_size(256)
fn project_contour(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) {
        return;
    }
    vertices[i].mask = 0u;
    var v = source[i];
    if v.mask == 0u {
        return;
    }
    vertices[i] = v;
    let q = (v.position - grid.origin) / grid.cell;
    if v.position.z <= 0.018 || any(q < vec3f(1)) || any(q >= vec3f(grid.size - vec3u(2))) {
        return;
    }
    let sample = contour(q);
    let slope = length(sample.xyz);
    if slope < 0.035 {
        return;
    }
    let outward = -sample.xyz / slope;
    let confidence = smoothstep(0.35, 0.86, dot(outward, v.normal))
        * smoothstep(0.035, 0.16, slope) * smoothstep(0.018, 0.072, v.position.z);
    let offset = clamp((sample.w - 0.5) / slope, -0.28, 0.28);
    v.position += 0.83 * confidence * grid.cell * offset * outward;
    v.normal = safe_normal(mix(v.normal, outward, 0.36 * confidence));
    // Compare the same material representation during nomination and commit.
    v.uv = pack2x16snorm(material_at(v.position, unpack2x16snorm(v.uv)));
    vertices[i] = v;
}

// Evaluate displacement at the relaxed position, rather than letting the
// choice of crossed cube determine the grain phase. Trilinear sampling is
// continuous across a change of cell ownership.
fn material_at(p: vec3f, fallback: vec2f) -> vec2f {
    let q = clamp((p - grid.origin) / grid.cell, vec3f(0), vec3f(grid.size - vec3u(2)));
    let lower = dot(vec3u(floor(q)), strides());
    let f = fract(q);
    var sum = vec4f(0);
    for (var k = 0u; k < 8u; k++) {
        let delta = shift(k);
        let w = vec3f(1.) - abs(f - vec3f(delta));
        let sample = field[lower + dot(delta, strides())];
        sum += w.x * w.y * w.z * sample.w * vec4f(sample.xyz, 1.);
    }
    let rest = p + sum.xyz / max(sum.w, 1e-8);
    let uv = 0.5 * vec2f(rest.x, rest.y + 0.24 * rest.z);
    return mix(fallback, uv, smoothstep(0.10, 0.44, sum.w));
}

const RESOLVED_UV = 32768u;

fn corner(i: u32) -> Corner {
    var v = source[i];
    let p = v.position;
    // Raised vertices own a single tracked coordinate for every incident
    // triangle. Only untracked regions still need the local lookup.
    if (v.mask & RESOLVED_UV) == 0u {
        v.uv = pack2x16snorm(material_at(p, unpack2x16snorm(v.uv)));
    }
    return substrate(v);
}

fn substrate(input: Corner) -> Corner {
    var v = input;
    let p = v.position;
    // In the emitted vertex the final word stores stationary oak coverage.
    // Zero selects the fully advected material, including detached droplets.
    v.mask = 0u;
    if p.z > -0.12 && p.z < 0.12 {
        let distance = grid.half_width - max(abs(p.x), abs(p.y));
        let w = max(smoothstep(0.10, 0.28, distance), smoothstep(0.055, 0.10, abs(p.z)));
        // A tiny height change on the grazing tabletop moves a grain line
        // several pixels. Match the stationary substrate in geometry as
        // well as material space, preserving the crown and cavity.
        let lift = smoothstep(0.021, 0.115, abs(p.z));
        let impact = 1. - smoothstep(0.15, 0.32, length(p.xy));
        let release = mix(impact, 1., lift);
        let relief = w * mix(0.025, 1., release);
        v.position.z *= relief;
        v.mask = u32(round(65535. * (1. - w * release)));
        v.normal = safe_normal(mix(vec3f(0, 0, 1), v.normal, relief));
    }
    return v;
}

@compute @workgroup_size(256)
fn emit(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&source) || source[i].mask == 0u {
        return;
    }
    let inside = field[i].w >= 0.5;
    for (var a = 0u; a < 3u; a++) {
        if inside == (field[i + strides()[a]].w >= 0.5) {
            continue;
        }
        let base = 6u * atomicAdd(&count, 1u);
        if base + 5u >= arrayLength(&triangles) {
            return;
        }
        let b = strides()[(a + 1u) % 3u];
        let c = strides()[(a + 2u) % 3u];
        let p = corner(i);
        let q = corner(i - select(c, b, inside));
        let r = corner(i - b - c);
        let s = corner(i - select(b, c, inside));
        if (source[i].mask & (512u << a)) != 0u {
            triangles[base] = p;
            triangles[base + 1u] = q;
            triangles[base + 2u] = s;
            triangles[base + 3u] = q;
            triangles[base + 4u] = r;
            triangles[base + 5u] = s;
            continue;
        }
        triangles[base] = p;
        triangles[base + 1u] = q;
        triangles[base + 2u] = r;
        triangles[base + 3u] = p;
        triangles[base + 4u] = r;
        triangles[base + 5u] = s;
    }
}
