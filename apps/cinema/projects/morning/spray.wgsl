struct Particle {
    pos: vec4f,
    vel: vec4f,
}

@group(0) @binding(0) var<storage, read> markers: array<Particle>;
@group(0) @binding(1) var<storage, read_write> winners: array<atomic<u32>, 20>;
@group(0) @binding(2) var<storage, read_write> samples: array<Particle, 20>;

// Keep the existing quantization for smaller pools. Break quantized-height ties
// by particle id so the winner is independent of thread scheduling.
@compute @workgroup_size(256)
fn candidates(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&markers) {
        return;
    }
    let p = markers[i];
    if p.pos.w < 0. {
        return;
    }
    let x = p.pos.xyz;
    let bits = select(19u, 20u, arrayLength(&markers) > 524288u);
    let levels = f32(1u << (32u - bits));
    let key = (u32(clamp((x.z + 0.5) * (0.5 * levels), 1., levels - 1.)) << bits) | i;
    if dot(x.xy, x.xy) < 0.0049 {
        atomicMax(&winners[19], key);
    }
    if x.z >= 0.064 && p.vel.z >= 0.8 {
        let angle = atan2(x.y, x.x) / 6.2831853 + 0.5;
        let sector = u32(angle * 19.) % 19u;
        atomicMax(&winners[sector], key);
    }
}

@compute @workgroup_size(256)
fn collect(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= 20u {
        return;
    }
    let key = atomicLoad(&winners[i]);
    let index = key & select(524287u, 1048575u, arrayLength(&markers) > 524288u);
    let p = markers[index];
    samples[i] = Particle(vec4f(p.pos.xyz, f32(index)), vec4f(p.vel.xyz, select(0., 1., key != 0u)));
}
