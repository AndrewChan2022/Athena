// Auxiliary output is opt-in. With no film a single unused record is bound.
struct Guides {
    uv: vec2f,
    triangle: u32,
    object: u32,
    albedo: vec3f,
    depth: f32,
    normal: vec3f,
    roughness: f32,
    visible: vec3f,
    mean: f32,
    direct: vec3f,
    m2: f32,
    volume: vec3f,
    // Bit zero is reactive, bit 31 marks grazing AA. Bits 1..30 count
    // primary rays hitting streamed geometry across the whole exposure.
    visibility: u32,
    diffuse: vec3f,
    material: u32,
    transmission: vec3f,
    reserved: u32,
}

@group(0) @binding(10) var<storage, read_write> guides: array<Guides>;

struct Transport {
    beauty: vec3f,
    streamed: u32,
    visible: vec3f,
    direct: vec3f,
    volume: vec3f,
    diffuse: vec3f,
    transmission: vec3f,
}

// Stable pinhole guides at pixel centres. Beauty retains jitter and aperture.
fn first_hit(uv: vec2f) -> Guides {
    var result: Guides;
    let o = unproject(uv, 0.0);
    let ray = unproject(uv, 1.0) - o;
    let d = normalize(ray);
    let panel = nearest_panel(o, d, length(ray));
    let hit = trace(o, d, panel.distance, 0u);
    if (hit.t < 0.0) {
        return result;
    }
    let s = mapped_surface(hit, o, d);
    let node = instances[hit.index].node;
    result.object = node + 1u;
    let instance = instances[hit.index];
    var material = hash(pack4x8unorm(vec4f(instance.color, instance.metallic)));
    material = hash(material ^ bitcast<u32>(instance.roughness) ^ instance.unlit);
    // Sparse override uploads can grow across a shot. An explicit default
    // entry and an implicit default must produce the same material ID.
    if (node < arrayLength(&optics) && any(optics[node].model != vec4f(0.0, 1.5, 0.0, 0.0))) {
        for (var i = 0u; i < 4u; i += 1u) {
            material = hash(material ^ bitcast<u32>(optics[node].model[i]));
            material = hash(material ^ bitcast<u32>(optics[node].absorption[i]));
        }
    }
    if (node < frame.texture_nodes) {
        let info = atlas_word(node);
        if (info.x != 0u) {
            material = hash(material ^ info.y);
        }
    }
    result.material = max(1u, material);
    result.uv = hit.uv;
    result.triangle = hit.triangle;
    result.reserved = result.object;
    let prior = bitcast<u32>(instance.rows[0].w);
    let slot = bitcast<u32>(instance.rows[1].w);
    if (slot != 0u) {
        result.object = vertices[slot - 1u].pad;
        if (prior != 0xffffffffu) {
            let old = vertices[prior];
            let point = old.position + local_point(hit) * bitcast<f32>(old.color);
            result.uv = point.xy;
            result.triangle = bitcast<u32>(point.z);
        }
    } else if (prior != 0u) {
        let label = vertices[instance.first + 3u * hit.triangle].pad;
        // Transported oak uses the last vertex word for the continuous
        // substrate weight. Treating it as an ID breaks the denoiser's
        // neighbourhood each time the leading triangle corner changes.
        let oak = node < arrayLength(&optics) && optics[node].model.x == 4.
            && optics[node].model.w == 3.;
        if (label != 0u && !oak) {
            result.object = label;
        }
        // For a streamed mesh pass the previous local point in the three
        // existing correspondence words. No extra film storage or readback.
        if (prior != 0xffffffffu) {
            let base = prior + 3u * hit.triangle;
            let a = vertices[base].position;
            let b = vertices[base + 1u].position;
            let c = vertices[base + 2u].position;
            let point = a + hit.uv.x * (b - a) + hit.uv.y * (c - a);
            result.uv = point.xy;
            result.triangle = bitcast<u32>(point.z);
        }
    }
    result.normal = s.n;
    result.albedo = s.base;
    result.roughness = s.rough;
    result.depth = 3.6 * frame.radius - dot(s.p, frame.axis.xyz);
    if (node < arrayLength(&optics)) {
        let m = optics[node].model;
        if (m.x == 4.0) {
            result.albedo = wood_albedo(hit, s, m.zw);
        }
        if (m.x == 2.0 || m.x == 3.0 || m.x == 5.0) {
            result.visibility = 1u;
        }
    }
    if (tracking_rate() > 0.0) {
        let segment = volume_interval(o, d, hit.t);
        if (segment.y > segment.x) {
            result.visibility = 1u;
        }
    }
    return result;
}

fn converged(g: Guides, n: f32) -> bool {
    if (frame.adaptive.y <= 0.0 || n < frame.adaptive.x) {
        return false;
    }
    if replicated_halton() && n < 32. {
        return false;
    }
    let limit = frame.adaptive.z + frame.adaptive.y * g.mean;
    return g.m2 <= limit * limit * n * (n - 1.0);
}
