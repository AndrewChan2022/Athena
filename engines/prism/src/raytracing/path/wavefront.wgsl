struct Rays {
    count: atomic<u32>,
    groups: atomic<u32>,
    items: array<RayState>,
}

@group(0) @binding(11) var<storage, read_write> active_rays: Rays;
@group(0) @binding(12) var<storage, read_write> pending_rays: Rays;
@group(0) @binding(13) var<uniform> tile: vec4u;

@compute @workgroup_size(64)
fn generate(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= tile.w) {
        return;
    }
    if (id.x == 0u) {
        atomicStore(&active_rays.count, tile.w);
    }
    let index = tile.z + id.x;
    let xy = vec2u(index % tile.x, index / tile.x);
    var rng = hash(index ^ hash(frame.seed + u32(sums[index].w)));
    let camera = camera_coordinates(xy, tile.xy, index, u32(sums[index].w), &rng);
    var state = camera_ray(camera);
    state.pixel = index;
    state.ordinal = u32(sums[index].w);
    state.seed = rng;
    active_rays.items[id.x] = state;
}

// One path per pixel per launch. Only terminal paths write the film.
@compute @workgroup_size(64)
fn advance(@builtin(global_invocation_id) id: vec3u) {
    if (id.x >= atomicLoad(&active_rays.count)) {
        return;
    }
    var state = active_rays.items[id.x];
    var aux: Auxiliary;
    var rng = state.seed;
    if (bounce(&state, &aux, &rng)) {
        state.depth += 1u;
        state.seed = rng;
        let slot = atomicAdd(&pending_rays.count, 1u);
        pending_rays.items[slot] = state;
        if (slot % 64u == 0u) {
            atomicMax(&pending_rays.groups, slot / 64u + 1u);
        }
    } else {
        sums[state.pixel] += vec4f(state.radiance, 1.0);
    }
}

@compute @workgroup_size(8, 8)
fn develop(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if (all(id.xy < size)) {
        let value = sums[id.y * size.x + id.x];
        textureStore(output, id.xy, vec4f(display(value.rgb / value.w), 1.0));
    }
}
