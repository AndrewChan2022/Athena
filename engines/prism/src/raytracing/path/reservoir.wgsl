// Experimental resampling in random-number space. Each fresh reservoir stores
// a seed, its normalized estimator weight and the number of proposals.
// Replay at the receiving pixel recomputes geometry, PDFs and visibility.
// Only fresh candidates enter history, bounding reuse to one previous sample.
struct Reservoir {
    seed: u32,
    mass: f32,
    score: f32,
    count: f32,
}

fn record(r: ptr<function, Reservoir>, seed: u32, score: f32, factor: f32,
          count: f32, rng: ptr<function, u32>) -> bool {
    let mass = score * factor;
    (*r).count += count;
    (*r).mass += mass;
    if (random(rng) * (*r).mass < mass) {
        (*r).seed = seed;
        (*r).score = score;
        return true;
    }
    return false;
}

fn normalization(r: Reservoir) -> f32 {
    return r.mass / max(1e-30, r.count * r.score);
}

fn priority(rgb: vec3f) -> f32 {
    // Full support even when the source was facing away or occluded.
    return 0.02 + dot(max(rgb, vec3f(0.0)), vec3f(0.2126, 0.7152, 0.0722));
}

fn bank(step: u32) -> u32 {
    return (1u + (step & 1u)) * (arrayLength(&sums) / 3u);
}

fn save_fresh(index: u32, r: Reservoir) {
    // Store exact 16-bit halves, avoiding NaN payloads and denormals.
    sums[bank(frame.start) + index] = vec4f(f32(r.seed & 65535u), normalization(r), r.count, f32(r.seed >> 16u));
}

fn stored_seed(old: vec4f) -> u32 {
    return u32(old.x) | (u32(old.w) << 16u);
}

fn spatial_neighbor(index: u32) -> u32 {
    let x = index % frame.width;
    let right = ((x + frame.start) & 1u) == 0u;
    if ((right && x + 1u == frame.width) || (!right && x == 0u)) {
        return index;
    }
    return select(index - 1u, index + 1u, right);
}

fn previous(index: u32, neighbor: bool) -> vec4f {
    if (frame.start == 0u) {
        return vec4f(0.0);
    }
    var src = index;
    if (neighbor) {
        src = spatial_neighbor(index);
        if src == index {
            return vec4f(0.);
        }
    }
    return sums[bank(frame.start - 1u) + src];
}
