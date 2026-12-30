// Randomly shifted four-dimensional additive sequence. Use unsigned
// fixed point for the recurrence so long captures retain their low bits.
// The increments are odd approximations to 2^32 / g^k, g^5 = g + 1.
fn camera_pattern(pixel: u32, sequence: u32, seed: u32) -> vec4f {
    let step = vec4u(3679390609u, 3152041523u, 2700274807u, 2313257605u);
    let key = hash(pixel ^ hash(seed ^ 0xb33d9c17u));
    let shift = vec4u(hash(key), hash(key + 1u), hash(key + 2u), hash(key + 3u));
    let bits = (shift + sequence * step) >> vec4u(9);
    let u = (vec4f(bits) + 0.5) * (1. / 8388608.);
    // Invert a separable tent on the image plane, before lens sampling
    // and visibility. Adjacent pixels integrate overlapping footprints.
    let t = 2. * u.xy - 1.;
    let offset = sign(t) * (1. - sqrt(1. - abs(t)));
    return vec4f(0.5 + 1.2 * offset, u.zw);
}
