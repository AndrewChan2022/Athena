@group(0) @binding(0) var<storage,read> pairs: array<vec2u>;
@group(0) @binding(1) var<storage,read_write> flags: array<u32>;
@group(0) @binding(2) var<uniform> mask: u32;
@group(0) @binding(3) var<storage,read> offsets: array<u32>;
@group(0) @binding(4) var<storage,read_write> sorted: array<vec2u>;
@group(0) @binding(5) var<storage,read> particles: array<vec4f>;
@group(0) @binding(6) var<storage,read> draw: array<u32>;
@group(0) @binding(7) var<uniform> grid: vec4f;

@compute @workgroup_size(256)
fn mark(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i < arrayLength(&pairs) {
        flags[i] = select(0u,1u,(pairs[i].x & mask)==0u);
    }
}

@compute @workgroup_size(256)
fn scatter_bit(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let last = arrayLength(&pairs)-1u;
    if i <= last {
        let zeros = offsets[last]+flags[last];
        var dst = offsets[i];
        if flags[i]==0u {
            dst = zeros+i-dst;
        }
        sorted[dst] = pairs[i];
    }
}

@compute @workgroup_size(256)
fn morton(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&sorted) {
        return;
    }
    var key = 0xffffffffu;
    if i < draw[1] {
        let xyz = floor((particles[2u*i].xyz-grid.xyz)/grid.w);
        let q = vec3u(clamp(xyz,vec3f(0.0),vec3f(1023.0)));
        key = morton_key(q);
    }
    sorted[i] = vec2u(key,i);
}
