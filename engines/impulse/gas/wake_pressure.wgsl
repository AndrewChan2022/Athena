// Weighted graph Laplacian on the active pressure subspace.
@group(0) @binding(0) var<uniform> size: vec4u;
@group(0) @binding(1) var<storage, read> edges: array<vec4f>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@group(0) @binding(4) var<storage, read> rhs: array<f32>;

fn cell(i: u32, shape: vec3u) -> vec3u {
    return vec3u(i % shape.x, (i / shape.x) % shape.y, i / (shape.x * shape.y));
}

fn address(q: vec3u, shape: vec3u) -> u32 {
    return q.x + shape.x * (q.y + shape.y * q.z);
}

fn stencil(i: u32) -> vec2f {
    let q = cell(i, size.xyz);
    let stride = vec3u(1u, size.x, size.x * size.y);
    let lo = select(vec3u(i) - stride, vec3u(i), q == vec3u(0u));
    let hi = min(vec3u(i) + stride, vec3u(size.w - 1u));
    let minus = select(vec3f(edges[lo.x].x, edges[lo.y].y, edges[lo.z].z),
                       vec3f(0.), q == vec3u(0u));
    let plus = edges[i];
    let center = src[i];
    let a = center - vec3f(src[lo.x], src[lo.y], src[lo.z]);
    let b = center - vec3f(src[hi.x], src[hi.y], src[hi.z]);
    let diagonal = plus.w + dot(minus + plus.xyz, vec3f(1.));
    return vec2f(plus.w * center + dot(a, minus) + dot(b, plus.xyz), diagonal);
}

@compute @workgroup_size(256)
fn multiply(@builtin(global_invocation_id) id: vec3u) {
    if id.x < size.w {
        dst[id.x] = stencil(id.x).x;
    }
}

@compute @workgroup_size(256)
fn smooth_step(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= size.w {
        return;
    }
    let row = stencil(i);
    if row.y > 0. {
        dst[i] = src[i] + 0.72 * (rhs[i] - row.x) / row.y;
    } else {
        dst[i] = 0.;
    }
}

@compute @workgroup_size(256)
fn residual(@builtin(global_invocation_id) id: vec3u) {
    if id.x < size.w {
        dst[id.x] = rhs[id.x] - stencil(id.x).x;
    }
}

@compute @workgroup_size(256)
fn restrict_sum(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&dst) {
        return;
    }
    let first = 2u * cell(id.x, (size.xyz + 1u) / 2u);
    var sum = 0.;
    for (var k = 0u; k < 8u; k++) {
        let q = first + (vec3u(k, k >> 1u, k >> 2u) & vec3u(1u));
        if all(q < size.xyz) {
            sum += src[address(q, size.xyz)];
        }
    }
    dst[id.x] = sum;
}

@compute @workgroup_size(256)
fn prolong(@builtin(global_invocation_id) id: vec3u) {
    if id.x < size.w {
        let coarse = cell(id.x, size.xyz) / 2u;
        dst[id.x] += src[address(coarse, (size.xyz + 1u) / 2u)];
    }
}
