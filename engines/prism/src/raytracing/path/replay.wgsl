// Reference experiment. Replay whole paths, scoring indirect radiance alone
// or the entire estimator. Cost is intentionally explicit (2-4 paths per pixel).
@compute @workgroup_size(8, 8)
fn replay_paths(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if (any(id.xy >= size)) {
        return;
    }
    let index = id.y * size.x + id.x;
    var rng = hash(index ^ hash(frame.seed + frame.start));
    var r: Reservoir;
    var selected = vec3f(0.0);
    var base = vec3f(0.0);
    for (var i = 0u; i < 4u; i += 1u) {
        rng += 0x9e3779b9u;
        var seed = hash(rng);
        var factor = 1.0;
        var count = 1.0;
        if (i >= 2u) {
            let old = previous(index, i == 3u);
            if (old.z == 0.0) {
                continue;
            }
            seed = stored_seed(old);
            factor = old.y * old.z;
            count = old.z;
        }
        var replay = seed;
        let camera = camera_coordinates(id.xy, size, index, frame.start, &replay);
        let sample = path(camera, index, frame.start, &replay);
        var value = sample.beauty;
        if (frame.options == 2u) {
            let primary = sample.visible + sample.direct;
            if (i < 2u) {
                base += 0.5 * primary;
            }
            value -= primary;
        }
        if (record(&r, seed, priority(value), factor, count, &rng)) {
            selected = value;
        }
        if (i == 1u) {
            save_fresh(index, r);
        }
    }
    let sum = sums[index].rgb + base + selected * normalization(r);
    let n = f32(frame.start + 1u);
    sums[index] = vec4f(sum, n);
    textureStore(output, id.xy, vec4f(display(sum / n), 1.0));
}
