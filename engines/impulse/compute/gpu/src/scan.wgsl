@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read_write> prefix: array<u32>;
@group(0) @binding(2) var<storage, read_write> sums: array<u32>;
var<workgroup> scratch: array<u32,256>;

@compute @workgroup_size(256)
fn scan(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x;
    var value = 0u;
    if i < arrayLength(&data) {
        value = data[i];
    }
    scratch[lane] = value;
    workgroupBarrier();
    for (var stride = 1u; stride < 256u; stride *= 2u) {
        var other = 0u;
        if lane >= stride {
            other = scratch[lane-stride];
        }
        workgroupBarrier();
        scratch[lane] += other;
        workgroupBarrier();
    }
    if i < arrayLength(&data) {
        prefix[i] = scratch[lane] - value;
    }
    if lane == 255u {
        sums[i/256u] = scratch[lane];
    }
}

@compute @workgroup_size(256)
fn add_offsets(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x < arrayLength(&prefix) {
        prefix[gid.x] += data[gid.x/256u];
    }
}
