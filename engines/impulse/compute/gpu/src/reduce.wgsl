@group(0) @binding(0) var<storage,read> a: array<f32>;
@group(0) @binding(1) var<storage,read> b: array<f32>;
@group(0) @binding(2) var<storage,read_write> sums: array<f32>;
var<workgroup> scratch: array<f32,256>;

fn reduce(i: u32, lane: u32, value: f32) {
    scratch[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if lane < stride {
            scratch[lane] += scratch[lane+stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        sums[i/256u] = scratch[0];
    }
}

@compute @workgroup_size(256)
fn products(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    var value = 0.0;
    if gid.x < arrayLength(&a) {
        value = a[gid.x] * b[gid.x];
    }
    reduce(gid.x,lane,value);
}

@compute @workgroup_size(256)
fn sum_blocks(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    var value = 0.0;
    if gid.x < arrayLength(&a) {
        value = a[gid.x];
    }
    reduce(gid.x,lane,value);
}
