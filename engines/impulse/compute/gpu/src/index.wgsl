@group(0) @binding(5) var<storage,read_write> counters: array<atomic<u32>>;
@group(0) @binding(6) var<storage,read_write> output_ids: array<u32>;

@compute @workgroup_size(256)
fn histogram(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i < draw[1] {
        atomicAdd(&counters[linear_bin(bin_at(points[i].pos.xyz))],1u);
    }
}

@compute @workgroup_size(256)
fn scatter_ids(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i < draw[1] {
        let bin = linear_bin(bin_at(points[i].pos.xyz));
        let slot = offsets[bin]+atomicAdd(&counters[bin],1u);
        output_ids[slot] = i;
    }
}
