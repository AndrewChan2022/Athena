// A connection replaces a fraction of the camera estimate at an
// adjacent opaque pair along a panel path. The same bounded
// area-density heuristic is evaluated in both directions. Short segments and
// narrow lobes favour camera continuation. This partition does not depend on
// which light sample won, and multiplies BOTH terms of the camera MIS pair.
fn connection_share(a: ShiftVertex, b: Surface, model: vec2f, pdf: f32) -> f32 {
    let delta = a.s.p - b.p;
    let d2 = dot(delta, delta);
    if d2 <= 1e-12 * frame.radius * frame.radius {
        return 0.;
    }
    let density = pdf * abs(dot(b.face, delta)) * inverseSqrt(d2) / d2;
    let width = select(min(1., 4. * b.rough * b.rough), 1., model.x == 1.);
    return 0.5 * width / (1. + density * frame.radius * frame.radius);
}

struct Contribution {
    rgb: vec3f,
    diffuse: vec3f,
}

// Connect each eligible eye vertex to an independently emitted subpath.
// The endpoint is sampled geometrically among non-delta light vertices.
// A light path terminating at vertex k carries the 2^-k strategy share
// through its selection probability, independently of specular path length.
fn connect_paths(a: ShiftVertex, rng: ptr<function, u32>) -> Contribution {
    let n = arrayLength(&photons.slots);
    let j = min(u32(random(rng) * f32(n)), n - 1u);
    let events = photons.slots[j].events;
    if photons.slots[j].panel == 0u || a.depth + 2u + events > frame.bounces {
        return Contribution();
    }
    let b = photons.slots[j].p;
    let incoming = photons.slots[j].incoming;
    let delta = b - a.s.p;
    let d2 = dot(delta, delta);
    let bias = frame.radius * 0.000008;
    if d2 < 16. * bias * bias {
        return Contribution();
    }
    let d = delta * inverseSqrt(d2);
    let normal = photons.slots[j].normal;
    let projected = dot(normal, -d);
    if projected <= 0. || dot(a.s.face, d) <= 0. {
        return Contribution();
    }
    let f = evaluate(a.s, a.model, a.eye, d);
    if f.pdf <= 0. {
        return Contribution();
    }
    let shadow = b + bias * normal - a.origin;
    let length_to_b = length(shadow);
    let direction = shadow / length_to_b;
    let limit = length_to_b - bias * 0.5;
    if nearest_panel(a.origin, direction, limit).distance < limit ||
        trace(a.origin, direction, limit, 4u).t >= 0. {
        return Contribution();
    }
    let hit = Hit(0., photons.slots[j].inst, photons.slots[j].triangle, photons.slots[j].uv);
    let node = instances[hit.index].node;
    var s = mapped_hit(hit, b, d, 0.);
    var model = vec2f(0., 1.5);
    if node < arrayLength(&optics) {
        model = optics[node].model.xy;
        if model.x == 4. {
            s.base = wood_albedo(hit, s, optics[node].model.zw);
        }
    }
    let density = continuation_pdf(a.origin, a.model, d, f.pdf);
    let weight = connection_share(a, s, model, density);
    let reverse = evaluate(s, model, -d, incoming);
    let incident = dot(normal, incoming);
    if incident <= 0. || reverse.pdf <= 0. {
        return Contribution();
    }
    // Flux already carries the incidence cosine at B. Undo it before
    // multiplying by the projected BSDF and the connection geometry.
    let scale = weight * projected / (d2 * incident);
    let value = a.throughput * photons.slots[j].flux * reverse.value * scale;
    atomicAdd(&photons.connections, 1u);
    if photons.slots[j].panel > 1u {
        atomicAdd(&photons.linked_multi, 1u);
    }
    return Contribution(value * f.value, value * f.diffuse);
}

// Radius never exceeds the initial radius. A diameter-sized grid therefore
// requires only two cells per axis. Exact cell checks prevent double counting
// when several queried cells collide in the hash table.
fn gather(a: ShiftVertex, owner: u32, index: u32, stride: u32) -> Contribution {
    var state = sums[stride + index];
    if frame.start == 0u || (frame.di.z != 0u && frame.start % max(frame.di.z, 1u) == 0u) {
        state = vec4f(frame.transport.z * frame.transport.z, 0., 0., 0.);
    }
    let r2 = state.x;
    let r = sqrt(r2);
    let first = photon_cell(a.s.p - vec3f(r));
    var hits = 0u;
    var flux = vec3f(0.);
    var diffuse = vec3f(0.);
    for (var k = 0u; k < 8u; k += 1u) {
        let cell = first + vec3i(vec3u(k, k >> 1u, k >> 2u) & vec3u(1u));
        var link = atomicLoad(&photons.slots[bucket(cell)].head);
        while link != 0u {
            let j = link - 1u;
            link = photons.slots[j].next;
            if a.depth + 1u + photons.slots[j].events > frame.bounces {
                continue;
            }
            let p = photons.slots[j].p;
            let offset = p - a.s.p;
            if dot(offset, offset) > r2 || any(photon_cell(p) != cell) {
                continue;
            }
            let alignment = dot(photons.slots[j].normal, a.s.face);
            let height = abs(dot(offset, a.s.face));
            if alignment < 0.9 || height > 0.15 * r {
                continue;
            }
            // A painted stripe can be a separate, almost coplanar decal.
            // Gather incident flux across such seams before applying the
            // receiver BSDF. Keep tilted or separated layers independent.
            if instances[photons.slots[j].inst].node != owner &&
                (alignment < 0.99999 || height > min(0.05 * r, 0.00035 * frame.radius)) {
                continue;
            }
            let incoming = photons.slots[j].incoming;
            let projected = dot(photons.slots[j].normal, incoming);
            if projected <= 0. {
                continue;
            }
            let f = evaluate(a.s, a.model, a.eye, incoming);
            // In combined mode, half the panel paths continue past the
            // first diffuse hit. Only the stopped half populate the map.
            let compensate = select(1., 2., connecting() && photons.slots[j].panel == 1u);
            // Normalized Epanechnikov disk. Counts for radius reduction
            // remain geometric, independently of this flux weight.
            let kernel = 2. * max(0., 1. - dot(offset, offset) / r2);
            let energy = photons.slots[j].flux * (kernel * compensate / projected);
            flux += f.value * energy;
            diffuse += f.diffuse * energy;
            hits += 1u;
        }
    }
    if hits > 0u {
        atomicAdd(&photons.merges, hits);
        if (u32(frame.transport.x) & 2u) != 0u {
            let next = state.y + (2. / 3.) * f32(hits);
            state.x *= next / (state.y + f32(hits));
            state.y = next;
        }
        state.z += f32(hits);
    }
    sums[stride + index] = state;
    // SPPM tau' = (tau + Phi) R'^2/R^2. Store tau / R^2 in the
    // beauty sum instead. Its exact increment is Phi / R^2 (old radius).
    let scale = 1. / (PI * r2 * frame.transport.y);
    return Contribution(a.throughput * flux * scale, a.throughput * diffuse * scale);
}

@compute @workgroup_size(8, 8)
fn trace_connections(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if any(id.xy >= size) {
        return;
    }
    let index = id.y * size.x + id.x;
    let ordinal = frame.start;
    var rng = hash(index ^ hash(frame.seed + ordinal));
    var links = hash(rng ^ 0x91a85a7bu);
    let camera = camera_coordinates(id.xy, size, index, ordinal, &rng);
    var ray = camera_ray(camera);
    ray.pixel = index;
    ray.ordinal = ordinal;
    var aux: Auxiliary;
    aux.observe = true;
    var extra = vec3f(0.);
    var primary_diffuse = vec3f(0.);
    if frame.start == 0u || (frame.di.z != 0u && frame.start % max(frame.di.z, 1u) == 0u) {
        sums[size.x * size.y + index] = vec4f(frame.transport.z * frame.transport.z, 0., 0., 0.);
    }
    for (var depth = 0u; depth <= frame.bounces; depth += 1u) {
        ray.depth = depth;
        let alive = bounce(&ray, &aux, &rng);
        if aux.vertex.valid && aux.vertex.depth == depth && depth < frame.bounces {
            if aux.merge_depth != 0u {
                let term = gather(aux.vertex, aux.owner, index, size.x * size.y);
                if depth == 0u {
                    extra += term.rgb;
                    primary_diffuse += term.diffuse;
                } else {
                    ray.radiance += term.rgb;
                }
            }
            if connecting() {
                let term = connect_paths(aux.vertex, &links);
                if depth == 0u {
                    extra += term.rgb;
                    primary_diffuse += term.diffuse;
                } else {
                    ray.radiance += term.rgb;
                }
            }
        }
        if !alive {
            break;
        }
    }
    let beauty = ray.radiance + extra;
    let n = f32(ordinal + 1u);
    let total = sums[index].rgb + beauty;
    sums[index] = vec4f(total, n);
    if frame.adaptive.w > 0. {
        var g: Guides;
        if ordinal == 0u {
            g = first_hit((vec2f(id.xy) + 0.5) / vec2f(size));
        } else {
            g = guides[index];
        }
        let residual = ray.radiance - aux.output_path.visible - aux.primary_lighting;
        g.visibility += aux.output_path.streamed << 1u;
        g.visible += aux.output_path.visible;
        g.direct += aux.output_path.direct;
        g.diffuse += aux.output_path.diffuse + primary_diffuse + aux.diffuse_fraction * residual;
        if aux.through_sheet {
            g.transmission += residual;
        }
        let y = dot(beauty, vec3f(0.2126, 0.7152, 0.0722));
        let delta = y - g.mean;
        g.mean += delta / n;
        g.m2 += delta * (y - g.mean);
        guides[index] = g;
    }
    textureStore(output, id.xy, vec4f(display(total / n), 1.));
}
