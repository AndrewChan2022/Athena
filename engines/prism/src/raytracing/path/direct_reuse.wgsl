// Direct illumination in random-number space. Only the four fresh proposals
// enter the next iteration. No recursively accumulated path weights.
const NO_MESH = 0xffffffffu;
const DI_FRESH = 4u;

struct SelectedLight {
    proposal: MeshProposal,
    scale: f32,
}

// Banks 0..4 hold radiance and ping-pong proposals/guides. Banks 5..7
// hold immutable previous-exposure proposals, guides and a motion diagnostic.
fn di_bank(step: u32) -> u32 {
    return (1u + (step & 1u)) * (arrayLength(&sums) / 8u);
}

fn di_guide(step: u32) -> u32 {
    return di_bank(step) + 2u * (arrayLength(&sums) / 8u);
}

fn di_previous(index: u32, slot: u32, node: u32, guide: vec4f) -> vec4f {
    if frame.start == 0u || (frame.di.z > 0u && frame.start % max(frame.di.z, 1u) == 0u) {
        return vec4f(0.);
    }
    var src = index;
    if slot > 0u {
        // Alternate axial and diagonal neighbours. A small, varying radius
        // avoids locking the estimator to a row or a checkerboard.
        let h = hash(index ^ hash(frame.start ^ frame.seed));
        let radius = 1 + i32(h % 3u);
        var offset = vec2i(radius, 0);
        if (h & 8u) != 0u {
            offset.y = radius;
        }
        if slot > 2u {
            offset = vec2i(-offset.y, offset.x);
        }
        if (slot & 1u) == 0u {
            offset = -offset;
        }
        let xy = vec2i(vec2u(index % frame.width, index / frame.width)) + offset;
        let height = (arrayLength(&sums) / 8u) / frame.width;
        if any(xy < vec2i(0)) || xy.x >= i32(frame.width) || xy.y >= i32(height) {
            return vec4f(0.);
        }
        src = u32(xy.y) * frame.width + u32(xy.x);
    }
    let old = sums[di_bank(frame.start - 1u) + src];
    if old.z == 0. || old.w != f32(node) {
        return vec4f(0.);
    }
    let other = sums[di_guide(frame.start - 1u) + src];
    if dot(guide.xyz, other.xyz) < 0.94 || abs(guide.w - other.w) > 0.02 * max(guide.w, 1e-5) {
        return vec4f(0.);
    }
    return old;
}

fn di_propose(o: vec3f, seed: u32, mixed: bool) -> MeshProposal {
    var replay = seed;
    var mesh = sources() == 0u;
    if mixed {
        mesh = random(&replay) < 0.5;
    }
    if mesh {
        return propose_mesh(o, &replay);
    }
    return MeshProposal(sample_light(o, &replay), NO_MESH);
}

fn reuse_light(index: u32, hit: Hit, s: Surface, model: vec2f, eye: vec3f, o: vec3f,
               rng: ptr<function, u32>) -> SelectedLight {
    let node = instances[hit.index].node;
    let guide = vec4f(s.n, 3.6 * frame.radius - dot(s.p, frame.axis.xyz));
    let mixed = sources() != 0u && frame.meshes != 0u;
    // The old estimator sums two conditional MIS terms. Choose one with
    // probability 1/2 in mixed scenes. Keep the matching conditional PDFs
    // for BSDF-hit MIS and compensate the domain choice separately.
    let inverse_probability = select(1., 2., mixed);
    var r: Reservoir;
    var fresh: Reservoir;
    var selected: MeshProposal;
    var flags = 1u;
    var reused = false;
    var temporal = false;
    let from_frame = frame.start == 0u && frame.di.y != 0u;
    let slots = select(5u, 6u, from_frame);
    for (var i = 0u; i < DI_FRESH + slots; i += 1u) {
        var seed: u32;
        var factor = 1.;
        var count = 1.;
        if i < DI_FRESH {
            *rng += 0x9e3779b9u;
            seed = hash(*rng);
        } else {
            let slot = i - DI_FRESH;
            var old: vec4f;
            if slot == 5u {
                old = di_reproject(index, hit, s);
            } else {
                old = di_previous(index, slot, node, guide);
            }
            if old.z == 0. {
                continue;
            }
            if slot < 5u {
                flags |= 2u << slot;
            }
            seed = u32(old.x) | ((u32(old.z) >> 8u) << 16u);
            count = f32(DI_FRESH);
            factor = old.y * count;
        }
        let proposal = di_propose(o, seed, mixed);
        let light = proposal.light;
        var estimate = vec3f(0.);
        if light.pdf > 0. {
            let f = evaluate(s, model, eye, light.dir);
            let weight = power_weight(light.pdf, continuation_pdf(o, model, light.dir, f.pdf));
            estimate = f.value * light.emission * (inverse_probability * weight / light.pdf);
        }
        // A positive score preserves support even for a cone miss or a
        // back-facing direction. Only the final winner traces visibility.
        if record(&r, seed, priority(estimate), factor, count, rng) {
            selected = proposal;
            reused = i >= DI_FRESH;
            temporal = i == DI_FRESH + 5u;
        }
        if i + 1u == DI_FRESH {
            fresh = r;
        }
    }
    if temporal {
        sums[7u * frame.width * frame.di.x + index].w = 1.;
    }
    flags |= select(0u, 64u, selected.object != NO_MESH);
    flags |= select(0u, 128u, reused);
    // Store integers as exact numeric floats. Avoid NaN payloads and
    // subnormal flushing when round-tripping the random seed.
    let packed = ((fresh.seed >> 16u) << 8u) | flags;
    sums[di_bank(frame.start) + index] = vec4f(f32(fresh.seed & 65535u), normalization(fresh), f32(packed), f32(node));
    sums[di_guide(frame.start) + index] = guide;
    return SelectedLight(selected, inverse_probability * normalization(r));
}

// A seed is a sample in the unit cube. Replay always traverses the current
// light tree, including after light motion, removal or a domain change.
fn di_reproject(index: u32, hit: Hit, s: Surface) -> vec4f {
    let instance = instances[hit.index];
    let nodes = 2u * frame.meshes - min(1u, frame.meshes);
    let transform = panels[frame.panels + nodes + instance.node];
    if transform.emission.w == 0. {
        return vec4f(0.);
    }
    let world = mat4x4f(vec4f(transform.center, transform.area), transform.u, transform.v, transform.emission);
    let prior = bitcast<u32>(instance.rows[0].w);
    let slot = bitcast<u32>(instance.rows[1].w);
    var point = local_point(hit);
    if prior == 0xffffffffu {
        return vec4f(0.);
    }
    if slot != 0u {
        let prev = vertices[prior];
        point = prev.position + point * bitcast<f32>(prev.color);
    } else if prior != 0u {
        let base = prior + 3u * hit.triangle;
        let a = vertices[base].position;
        let b = vertices[base + 1u].position;
        let c = vertices[base + 2u].position;
        point = a + hit.uv.x * (b - a) + hit.uv.y * (c - a);
    }
    let prev = world * vec4f(point, 1.);
    let clip = frame.previous_clip * prev;
    if clip.w <= 0. || clip.z < 0. || clip.z > clip.w {
        return vec4f(0.);
    }
    let size = vec2u(frame.width, frame.di.x);
    let pixel = (clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5) * vec2f(size);
    if any(pixel < vec2f(0.)) || any(pixel >= vec2f(size)) {
        return vec4f(0.);
    }
    let stride = size.x * size.y;
    let src = u32(pixel.y) * size.x + u32(pixel.x);
    let old = sums[5u * stride + src];
    let g = sums[6u * stride + src];
    let depth = frame.previous_axis.w - dot(prev.xyz, frame.previous_axis.xyz);
    if old.z == 0. || old.w != f32(instance.node) || dot(g.xyz, s.n) < 0.94
        || abs(g.w - depth) > 0.012 * depth {
        return vec4f(0.);
    }
    let current = frame.current_clip * vec4f(s.p, 1.);
    let center = (current.xy / current.w * vec2f(0.5, -0.5) + 0.5) * vec2f(size);
    sums[7u * stride + index] = vec4f(pixel - center, 1., 0.);
    return old;
}
