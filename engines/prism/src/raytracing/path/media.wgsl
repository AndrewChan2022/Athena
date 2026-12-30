// Ordered by priority, then entry time. The last member owns the segment.
// Preserve the 224-byte wavefront ray layout. Zero denotes air in owner tokens.
struct Media {
    nodes: array<u32, 32>,
    depth: u32,
}

fn transmittance(sigma: vec3f, distance: f32) -> vec3f {
    return exp(-sigma * distance);
}

fn medium_at(stack: ptr<function, Media>, level: u32) -> Optics {
    if (level == 0u) {
        return Optics(vec4f(2.0, 1.0, 0.0, 0.0), vec4f(0.0));
    }
    return optics[(*stack).nodes[level - 1u]];
}

fn owner(stack: ptr<function, Media>) -> u32 {
    if (*stack).depth == 0u {
        return 0u;
    }
    return (*stack).nodes[(*stack).depth - 1u] + 1u;
}

// Called only at a visible transition. Exiting the current winner reveals
// the highest-priority member still present, which may have entered later.
fn ratio_at(stack: ptr<function, Media>, node: u32, entering: bool) -> f32 {
    let depth = (*stack).depth;
    let current = medium_at(stack, depth).model.y;
    if (entering) {
        return current / optics[node].model.y;
    }
    if (depth == 0u) {
        return optics[node].model.y;
    }
    return current / medium_at(stack, depth - 1u).model.y;
}

fn cross_interface(stack: ptr<function, Media>, node: u32, entering: bool) {
    let depth = (*stack).depth;
    if entering {
        if depth >= 32u {
            return;
        }
        var index = depth;
        let rank = optics[node].absorption.w;
        while index > 0u {
            let previous = (*stack).nodes[index - 1u];
            if optics[previous].absorption.w <= rank {
                break;
            }
            (*stack).nodes[index] = previous;
            index -= 1u;
        }
        (*stack).nodes[index] = node;
        (*stack).depth += 1u;
        return;
    }
    var end = depth;
    while end > 0u {
        end -= 1u;
        if (*stack).nodes[end] == node {
            for (var i = end + 1u; i < depth; i++) {
                (*stack).nodes[i - 1u] = (*stack).nodes[i];
            }
            (*stack).depth -= 1u;
            return;
        }
    }
}

// A buried boundary only changes membership. Preserve ray parameterization,
// MIS history, attenuation, random dimensions and the physical bounce budget.
// Shadow segments use only the owner token. They never leave this medium
// without meeting a real interface, so they need no membership changes.
fn optical_hit(o: vec3f, d: vec3f, limit: f32, current: u32,
               stack: ptr<function, Media>, record: bool, flags: u32) -> Hit {
    if current == 0u {
        return trace(o, d, limit, flags);
    }
    let priority = optics[current - 1u].absorption.w;
    var start = 0.;
    while start < limit {
        let h = trace_range(o, d, start, limit, 0u);
        if h.t < 0. {
            return h;
        }
        let node = instances[h.index].node;
        if node + 1u == current || node >= arrayLength(&optics) || optics[node].model.x != 2. {
            return h;
        }
        let entering = surface(h, o, d).entering;
        if entering && optics[node].absorption.w >= priority {
            return h;
        }
        if record {
            cross_interface(stack, node, entering);
        }
        // One representable step past the hit avoids repeated triangle hits
        // without introducing a bias-sized gap into thin overlap regions.
        start = bitcast<f32>(bitcast<u32>(max(h.t, start)) + 1u);
    }
    return Hit(-1., 0u, 0u, vec2f(0.));
}

fn shadow_hit(o: vec3f, d: vec3f, limit: f32, current: u32, flags: u32) -> Hit {
    var unused: Media;
    return optical_hit(o, d, limit, current, &unused, false, flags);
}
