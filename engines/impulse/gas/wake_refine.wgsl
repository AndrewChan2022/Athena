// One dynamically allocated 2:1 MAC level over the Impulse wake.
// Slots store 4^3 parent cells, each with eight contiguous child rows.
struct Geometry {
    step: vec4f,
    tip: vec4f,
    size: vec4u,
    criteria: vec4f,
}
@group(0) @binding(0) var<uniform> grid: Geometry;
@group(0) @binding(1) var<storage, read> wake: array<vec4f>;
@group(0) @binding(2) var<storage, read> density: array<u32>;
@group(0) @binding(3) var<storage, read> old_map: array<u32>;
@group(0) @binding(4) var<storage, read_write> ranks: array<vec2u>;
@group(0) @binding(5) var<storage, read_write> counts: array<vec4u>;
@group(0) @binding(6) var<storage, read_write> mapping: array<u32>;
@group(0) @binding(7) var<storage, read_write> tiles: array<u32>;
@group(0) @binding(8) var<storage, read> faces: array<vec4f>;
@group(0) @binding(9) var<storage, read> history: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(11) var<storage, read> predicted: array<vec4f>;

const X = vec3i(1,0,0);
const Y = vec3i(0,1,0);
const Z = vec3i(0,0,1);

fn cell(p: vec3i) -> u32 {
    let q = clamp(p, vec3i(0), vec3i(255,79,i32(grid.size.x)-1));
    return u32(q.x + 256 * (q.y + 80 * q.z));
}

fn tile_origin(i: u32) -> vec3i {
    return 4 * vec3i(vec3u(i % 64u, (i / 64u) % 20u, i / 1280u));
}

fn block(p: vec3i) -> u32 {
    return u32(p.x / 4 + 64 * (p.y / 4 + 20 * (p.z / 4)));
}

fn local(i: u32) -> vec3i {
    return vec3i(vec3u(i, i >> 2u, i >> 4u)) & vec3i(3);
}

fn base(p: vec3i, slot: u32) -> u32 {
    let a = p & vec3i(3);
    return (slot - 1u) * 512u + 8u * u32(a.x + 4 * a.y + 16 * a.z);
}

fn bits(i: u32) -> vec3i {
    return vec3i(vec3u(i, i >> 1u, i >> 2u)) & vec3i(1);
}

fn valid(p: vec3i) -> bool {
    return all(p >= vec3i(0)) && all(p < vec3i(256,80,i32(grid.size.x)));
}

fn slot_at(p: vec3i) -> u32 {
    if !valid(p) {
        return 0u;
    }
    return mapping[block(p)];
}

// One lane per block. Four priority classes in descending order:
// wick, strong aerosol gradient, weaker interface, high spin.
fn priority(i: u32) -> u32 {
    let origin = tile_origin(i);
    let distance = max(abs(vec3f(origin) + 1.5 - grid.tip.xyz) - 2., vec3f(0.));
    if length(distance * grid.step.xyz) <= grid.tip.w {
        return 0u;
    }
    let keep = select(1., 0.65, old_map[i] != 0u);
    var peak = 0.;
    var spin = 0.;
    for (var j = 0u; j < 64u; j++) {
        let p = origin + local(j);
        if !valid(p) {
            continue;
        }
        let c = density[cell(p)];
        let hi = vec3u(density[cell(p+X)], density[cell(p+Y)], density[cell(p+Z)]);
        let lo = vec3u(density[cell(p-X)], density[cell(p-Y)], density[cell(p-Z)]);
        let diff = vec3f(max(max(hi,lo),vec3u(c)) - min(min(hi,lo),vec3u(c)));
        peak = max(peak, max(diff.x, max(diff.y, diff.z)));
        // Peak squared spin from forward differences on staggered faces.
        let u = wake[cell(p)].xyz;
        let dx = (wake[cell(p+X)].xyz - u) / grid.step.x;
        let dy = (wake[cell(p+Y)].xyz - u) / grid.step.y;
        let dz = (wake[cell(p+Z)].xyz - u) / grid.step.z;
        let curl = vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
        spin = max(spin, dot(curl, curl));
    }
    if peak >= 4. * grid.criteria.x * keep {
        return 1u;
    }
    if peak >= grid.criteria.x * keep {
        return 2u;
    }
    if spin >= grid.criteria.y * grid.criteria.y * keep * keep {
        return 3u;
    }
    return 4u;
}

var<workgroup> prefix: array<vec4u, 256>;
@compute @workgroup_size(256)
fn mark(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    let level = priority(i);
    prefix[lane] = select(vec4u(0), vec4u(1), vec4u(0,1,2,3) == vec4u(level));
    workgroupBarrier();
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        var prev = vec4u(0);
        if lane >= stride {
            prev = prefix[lane - stride];
        }
        workgroupBarrier();
        prefix[lane] += prev;
        workgroupBarrier();
    }
    ranks[i] = vec2u(level, prefix[lane][min(level,3u)]);
    if lane == 255u {
        counts[i / 256u] = prefix[lane];
    }
}

var<workgroup> starts: vec4u;
@compute @workgroup_size(256)
fn assign_tiles(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = id.x;
    if lane == 0u {
        var total = vec4u(0);
        var before = vec4u(0);
        for (var j = 0u; j < grid.size.y / 256u; j++) {
            let value = counts[j];
            if j < i / 256u {
                before += value;
            }
            total += value;
        }
        starts = before + vec4u(0u, total.x, total.x + total.y, total.x + total.y + total.z);
    }
    workgroupBarrier();
    let r = ranks[i];
    let slot = starts[min(r.x,3u)] + r.y;
    if r.x >= 4u || slot > grid.size.z {
        mapping[i] = 0u;
        return;
    }
    mapping[i] = slot;
    tiles[slot - 1u] = i + 1u;
}

fn aperture(p: vec3i) -> vec3f {
    return faces[min(cell(p),arrayLength(&faces)-1u)].xyz;
}

fn full(p: vec3i) -> bool {
    if any(p < vec3i(1)) || any(p >= vec3i(255,79,i32(grid.size.x)-1)) {
        return false;
    }
    return all(aperture(p) == vec3f(1.)) && aperture(p-X).x == 1.
        && aperture(p-Y).y == 1. && aperture(p-Z).z == 1.;
}

// Limited quarter-cell reconstruction. Transverse offsets sum to zero.
fn slope(p: vec3i, axis: vec3i) -> vec4f {
    let c = wake[cell(p)];
    let left = c - wake[cell(p-axis)];
    let right = wake[cell(p+axis)] - c;
    return select(vec4f(0.), sign(left) * min(abs(left),abs(right)), left * right > vec4f(0.));
}

// Backtrace each staggered component through the previous sparse atlas.
// Use prolongation when the trajectory leaves the old fine coverage.
fn transported(q: vec3f, fallback: vec4f) -> vec4f {
    let low = vec3i(floor(q));
    let f = fract(q);
    var sample = vec4f(0.);
    for (var i = 0u; i < 8u; i++) {
        let o = bits(i);
        let r = low + o;
        if any(r < vec3i(0)) || !valid(r / 2) {
            return fallback;
        }
        let p = r / 2;
        let slot = old_map[block(p)];
        if slot == 0u {
            return fallback;
        }
        let a = r & vec3i(1);
        let j = base(p,slot) + u32(a.x + 2 * a.y + 4 * a.z);
        let w = select(1. - f, f, o != vec3i(0));
        if history[j].w < 0. {
            return fallback;
        }
        sample += w.x * w.y * w.z * history[j];
    }
    return sample;
}

@compute @workgroup_size(256)
fn predict_children(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let entry = tiles[i / 512u];
    if entry == 0u {
        return;
    }
    let p = tile_origin(entry - 1u) + local(i / 8u);
    let c = wake[cell(p)];
    if !full(p) {
        output[i] = vec4f(c.xyz, -1.);
        return;
    }
    let o = bits(i);
    let offset = (vec3f(o) - 0.5) * 0.5;
    let low = vec3f(wake[cell(p-X)].x, wake[cell(p-Y)].y, wake[cell(p-Z)].z);
    let center = 0.5 * (low + c.xyz);
    let dx = offset.x * slope(p,X);
    let dy = offset.y * slope(p,Y);
    let dz = offset.z * slope(p,Z);
    let split = vec3f(dy.x + dz.x, dx.y + dz.y, dx.z + dy.z);
    let connected = vec3<bool>(
        slot_at(p+X) != 0u && full(p+X),
        slot_at(p+Y) != 0u && full(p+Y),
        slot_at(p+Z) != 0u && full(p+Z)
    );
    var outer = c.xyz + select(vec3f(0.), split, connected);
    let seed = vec4f(center + split, c.w + dx.w + dy.w + dz.w);
    let departure = vec3f(2 * p + o) - 2. * grid.step.w * center / grid.step.xyz;
    var fallback = seed;
    if grid.criteria.w > 0. {
        fallback = vec4f(select(seed.xyz, outer, o != vec3i(0)), seed.w);
    }
    let carried = transported(departure, fallback);
    let memory = exp(-grid.criteria.z * grid.step.w);
    let bound = 0.35 * grid.step.xyz / max(grid.step.w, 1e-6);
    if grid.criteria.w > 0. {
        // Carry more face history in shear layers, with a bounded
        // displacement. Uniform faces retain the external forcing.
        let shear = length(split / grid.step.xyz) * grid.step.w;
        let blend = memory * mix(0.12, 0.55, smoothstep(0.01, 0.10, shear));
        let change = clamp(carried.xyz - outer, -bound, bound);
        outer += select(vec3f(0.), blend * change, connected);
    }
    let speed = seed.xyz + memory * clamp(carried.xyz - seed.xyz, -bound, bound);
    let heat = max(0., mix(seed.w, carried.w, memory));
    output[i] = vec4f(select(speed, outer, o != vec3i(0)), heat);
}

// A missing neighboring block has one coarse flux across the shared face.
fn negative_face(p: vec3i, k: u32, axis: u32) -> f32 {
    let slot = slot_at(p);
    if slot == 0u {
        return wake[cell(p)][axis];
    }
    return predicted[base(p,slot) + k][axis];
}

fn parity(k: u32, mode: u32) -> f32 {
    return select(1., -1., (countOneBits(k & mode) & 1u) != 0u);
}

// Solve each eight-cell Neumann problem in its seven nonconstant Walsh
// modes. Boundary fluxes are fixed. The constant divergence is inherited.
@compute @workgroup_size(256)
fn balance_children(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= grid.size.z * 64u {
        return;
    }
    let entry = tiles[id.x / 64u];
    if entry == 0u {
        return;
    }
    let p = tile_origin(entry - 1u) + local(id.x);
    let first = 8u * id.x;
    if !full(p) {
        for (var k = 0u; k < 8u; k++) {
            output[first+k] = predicted[first+k];
        }
        return;
    }
    let inv = 2. / grid.step.xyz;
    var rows: array<vec4f,8>;
    var divergence: array<f32,8>;
    var heat = 0.;
    for (var k = 0u; k < 8u; k++) {
        let high = predicted[first+k];
        rows[k] = high;
        heat += high.w;
        var low: vec3f;
        if (k & 1u) == 0u {
            low.x = negative_face(p-X,k+1u,0u);
        } else {
            low.x = rows[k-1u].x;
        }
        if (k & 2u) == 0u {
            low.y = negative_face(p-Y,k+2u,1u);
        } else {
            low.y = rows[k-2u].y;
        }
        if (k & 4u) == 0u {
            low.z = negative_face(p-Z,k+4u,2u);
        } else {
            low.z = rows[k-4u].z;
        }
        divergence[k] = dot(high.xyz - low, inv);
    }
    var coef: array<f32,8>;
    for (var mode = 1u; mode < 8u; mode++) {
        var sum = 0.;
        for (var j = 0u; j < 8u; j++) {
            sum += divergence[j] * parity(j,mode);
        }
        coef[mode] = sum / (8. * dot(vec3f(bits(mode)), inv * inv));
    }
    let parent_heat = wake[cell(p)].w;
    for (var k = 0u; k < 8u; k++) {
        var correction = vec3f(0.);
        for (var mode = 1u; mode < 8u; mode++) {
            correction += vec3f(bits(mode)) * (parity(k,mode) * coef[mode]);
        }
        let delta = select(correction * inv, vec3f(0.), bits(k) != vec3i(0));
        let scalar = select(parent_heat, rows[k].w * (8. * parent_heat / max(heat,1e-12)), heat > 1e-12);
        output[first+k] = vec4f(rows[k].xyz - delta, scalar);
    }
}
