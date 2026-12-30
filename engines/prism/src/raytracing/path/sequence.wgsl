// One prime per dimension. Keys follow paths through wavefront compaction.
// A nonzero multiplier permutes each digit modulo its prime. A separate
// uniform torus shift randomizes even the zero point of each pixel.
struct SampleKey {
    pixel: u32,
    ordinal: u32,
    depth: u32,
}

fn replicated_halton() -> bool {
    return frame.use_pattern == 2u && frame.adaptive.y > 0.;
}

fn halton(key: SampleKey, prime: u32) -> f32 {
    var ordinal = key.ordinal;
    var seed = frame.seed;
    if replicated_halton() {
        // Interleave eight independent digit permutations and shifts.
        // Keep the original path ordinal for the pseudorandom tail.
        seed ^= hash(ordinal & 7u);
        ordinal >>= 3u;
    }
    let salt = hash(key.pixel ^ hash(seed ^ 0x82df512bu));
    let dim = hash(salt + prime);
    let shift = (f32(hash(dim ^ 0xd2653fedu) >> 9u) + 0.5) / 8388608.;
    var u = 0.;
    if prime == 2u {
        u = f32(reverseBits(ordinal)) * (1. / 4294967296.);
    } else {
        let multiplier = 1u + dim % (prime - 1u);
        let inv = 1. / f32(prime);
        var scale = inv;
        var n = ordinal;
        while n > 0u {
            let digit = ((n % prime) * multiplier) % prime;
            u += scale * f32(digit);
            n /= prime;
            scale *= inv;
        }
    }
    return clamp(fract(u + shift), 0.000000059604645, 0.99999994);
}

// The stream remains available for unbounded events (e.g. null collisions).
// Fixed coordinates never depend on how far such events advance it.
fn use_halton(key: SampleKey) -> bool {
    return frame.use_pattern == 2u && key.depth < 2u;
}

fn lobe_choice(key: SampleKey, rng: ptr<function, u32>) -> f32 {
    if use_halton(key) {
        return halton(key, select(43u, 17u, key.depth == 0u));
    }
    return random(rng);
}

fn direction_pair(key: SampleKey, rng: ptr<function, u32>) -> vec2f {
    if use_halton(key) {
        if key.depth == 0u {
            return vec2f(halton(key, 7u), halton(key, 11u));
        }
        return vec2f(halton(key, 37u), halton(key, 41u));
    }
    return pair(rng);
}
