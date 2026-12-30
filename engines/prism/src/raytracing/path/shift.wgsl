// Spatial shifts of a replayed seed. Re-evaluate the entire suffix at the
// new receiver. Never transfer radiance or visibility from a neighbouring ray.
struct ShiftVertex {
    s: Surface,
    model: vec2f,
    eye: vec3f,
    origin: vec3f,
    throughput: vec3f,
    dir: vec3f,
    pdf: f32,
    depth: u32,
    valid: bool,
}

struct Link {
    dir: vec3f,
    // Solid angle at the destination per solid angle at the source.
    jacobian: f32,
}

fn map_link(a: ShiftVertex, b: ShiftVertex, glossy: bool) -> Link {
    let none = Link(vec3f(0.), 0.);
    if a.pdf <= 0. {
        return none;
    }
    let d = normalize(a.dir);
    var link: Link;
    if glossy {
        // Rotation of the local microfacet normal preserves dOmega_h.
        // Reflection maps it to 4 |eye.h| dOmega_h at each endpoint.
        let h = normalize(a.eye + d);
        let rotated = basis(b.s.n) * (transpose(basis(a.s.n)) * h);
        let u = dot(a.eye, h);
        let v = dot(b.eye, rotated);
        if min(u, v) <= 1e-5 {
            return none;
        }
        link = Link(normalize(reflect(-b.eye, rotated)), v / u);
    } else {
        // Reconnect to the same non-emissive triangle. Test both segments,
        // including analytic lights. Keep direct illumination out of GI.
        let light = nearest_panel(a.origin, d, FAR);
        let hit = trace(a.origin, d, light.distance, 0u);
        if hit.t <= 0. {
            return none;
        }
        let y = surface(hit, a.origin, d);
        let node = instances[hit.index].node;
        if y.unlit || (node < arrayLength(&optics) && optics[node].model.x == 5.) {
            return none;
        }
        let delta = y.p - b.origin;
        let dist = length(delta);
        if dist <= 0. {
            return none;
        }
        let next = delta / dist;
        let u = abs(dot(y.face, d));
        let v = abs(dot(y.face, next));
        if min(u, v) <= 1e-5 {
            return none;
        }
        let limit = nearest_panel(b.origin, next, FAR).distance;
        let other = trace(b.origin, next, limit, 0u);
        if other.t < 0. || other.index != hit.index || other.triangle != hit.triangle
            || abs(other.t - dist) > 0.0001 * dist {
            return none;
        }
        link = Link(next, (v * hit.t * hit.t) / (u * dist * dist));
    }
    // Symmetric support cut, never clamp a density.
    if link.jacobian < 0.01 || link.jacobian > 100. {
        return none;
    }
    return link;
}

struct Estimate {
    beauty: vec3f,
    primary: vec3f,
    flags: u32,
}

fn shift_estimate(index: u32, seed: u32, spatial: bool) -> Estimate {
    var result: Estimate;
    var receiver: ShiftVertex;
    var continuation: RayState;
    let size = textureDimensions(output);
    let probe = spatial && tracking_rate() == 0. && frame.targets[0].w <= 0. && frame.caustic_limit <= 0.;
    // One transport call site for ordinary replay, donor prefix and
    // reconnected suffix. Both proposal densities condition on the prefixes.
    for (var stage = 0u; stage < 3u; stage += 1u) {
        var rng = seed;
        var aux: Auxiliary;
        var state: RayState;
        var first = 0u;
        if stage == 2u {
            state = continuation;
            first = receiver.depth + 1u;
            rng = hash(seed ^ 0x37b131b5u);
        } else {
            var pixel = index;
            if stage == 1u {
                pixel = spatial_neighbor(index);
            }
            let xy = vec2u(pixel % size.x, pixel / size.x);
            state = camera_ray(camera_coordinates(xy, size, pixel, frame.start, &rng));
            state.pixel = pixel;
            state.ordinal = frame.start;
            aux.probe = probe;
        }
        for (var depth = first; depth <= frame.bounces; depth += 1u) {
            state.depth = depth;
            let alive = bounce(&state, &aux, &rng);
            if aux.probe && aux.vertex.valid {
                if stage == 1u {
                    break;
                }
                receiver = aux.vertex;
                continuation = state;
                aux.probe = false;
            }
            if !alive || (stage == 1u && (depth >= receiver.depth || state.previous_pdf > 0.)) {
                break;
            }
        }
        if stage == 0u {
            result.beauty = state.radiance;
            result.primary = aux.output_path.visible + aux.output_path.direct;
            if !receiver.valid {
                break;
            }
        } else if stage == 1u {
            let donor = aux.vertex;
            if !donor.valid || donor.depth != receiver.depth {
                break;
            }
            let glossy = frame.options == 5u &&
                ((receiver.model.x != 1. && receiver.s.rough < 0.4) ||
                 (donor.model.x != 1. && donor.s.rough < 0.4));
            result.flags = 1u;
            // Balance MIS between canonical and shifted continuations.
            // The camera prefix and its next-event estimate are paid once.
            let reverse = map_link(receiver, donor, glossy);
            if reverse.jacobian > 0. {
                let other = evaluate(donor.s, donor.model, donor.eye, reverse.dir);
                let pdf = other.pdf * reverse.jacobian;
                let w = receiver.pdf / (receiver.pdf + pdf);
                let prefix = continuation.radiance;
                result.beauty = prefix + (result.beauty - prefix) * w;
            }
            let forward = map_link(donor, receiver, glossy);
            if forward.jacobian <= 0. {
                break;
            }
            let f = evaluate(receiver.s, receiver.model, receiver.eye, forward.dir);
            if f.pdf <= 0. {
                break;
            }
            result.flags |= select(2u, 4u, glossy);
            if receiver.depth > 0u {
                result.flags |= 8u;
            }
            continuation.origin = receiver.origin;
            continuation.limit = FAR;
            continuation.dir = forward.dir;
            continuation.radiance = vec3f(0.);
            continuation.throughput = receiver.throughput * f.value / (f.pdf + donor.pdf / forward.jacobian);
            // Light-hit MIS competes with the original BSDF technique.
            continuation.previous_pdf = f.pdf;
        } else {
            result.beauty += state.radiance;
        }
    }
    return result;
}

@compute @workgroup_size(8, 8)
fn shift_paths(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if (any(id.xy >= size)) {
        return;
    }
    let index = id.y * size.x + id.x;
    var rng = hash(index ^ hash(frame.seed + frame.start));
    var r: Reservoir;
    var flags = 0u;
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
        let sample = shift_estimate(index, seed, i == 3u);
        flags |= sample.flags;
        var value = sample.beauty;
        if (frame.options == 4u) {
            let primary = sample.primary;
            if (i < 2u) {
                base += 0.5 * primary;
            }
            value -= primary;
        }
        if (record(&r, seed, priority(value), factor, count, &rng)) {
            selected = value;
        }
        if i == 1u {
            save_fresh(index, r);
        }
    }
    sums[bank(frame.start) + index].w += f32(flags << 16u);
    let sum = sums[index].rgb + base + selected * normalization(r);
    let n = f32(frame.start + 1u);
    sums[index] = vec4f(sum, n);
    textureStore(output, id.xy, vec4f(display(sum / n), 1.0));
}
