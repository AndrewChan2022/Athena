struct Record {
    transform: array<vec4f, 3>,
    index_mask: u32,
    flags: u32,
    address: vec2u,
}

struct Instance {
    normal: array<vec4f, 3>,
    material: vec4u,
    params: vec4u,
}

struct Slot {
    sphere: vec4f,
    metadata: vec4u,
}

@group(0) @binding(0) var<storage, read_write> records: array<Record>;
@group(0) @binding(1) var<storage, read> instances: array<Instance>;
@group(0) @binding(2) var<storage, read> attributes: array<Slot>;

@compute @workgroup_size(128)
fn pack(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if (i >= arrayLength(&records)) {
        return;
    }
    let offset = bitcast<u32>(instances[i].normal[1].w);
    if (offset == 0u) {
        return;
    }
    let sphere = attributes[offset - 1u].sphere;
    let valid = all(abs(sphere) < vec4f(1e12)) && sphere.w >= 1e-12;
    if (!valid) {
        // Keep the original invertible transform and mask empty slots.
        records[i].index_mask &= 0xffffffu;
        return;
    }
    var transformed: array<vec4f, 3>;
    for (var k = 0u; k < 3u; k += 1u) {
        let row = records[i].transform[k];
        transformed[k] = vec4f(row.xyz * sphere.w, dot(row.xyz, sphere.xyz) + row.w);
        if (!all(abs(transformed[k]) < vec4f(3.4e38))) {
            records[i].index_mask &= 0xffffffu;
            return;
        }
    }
    let basis = mat3x3f(transformed[0].xyz, transformed[1].xyz, transformed[2].xyz);
    if (!(abs(determinant(basis)) > 0.0)) {
        records[i].index_mask &= 0xffffffu;
        return;
    }
    records[i].transform = transformed;
}
