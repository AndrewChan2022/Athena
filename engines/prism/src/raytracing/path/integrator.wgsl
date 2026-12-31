// A single transport step is shared by the reference and compacted queues.
// The storage stride is 224 bytes including the ordered medium set.
struct RayState {
    origin: vec3f,
    limit: f32,
    dir: vec3f,
    previous_pdf: f32,
    throughput: vec3f,
    depth: u32,
    radiance: vec3f,
    pixel: u32,
    media: Media,
    seed: u32,
    flags: u32,
    ordinal: u32,
    // Uses the padding before cone. Zero means no conditional sample.
    sheet_residual: f32,
    // Fills the remaining alignment gap before cone.
    volume_pdf: f32,
    cone: vec2f,
}

struct Auxiliary {
    observe: bool,
    merge_depth: u32,
    split: f32,
    owner: u32,
    probe: bool,
    vertex: ShiftVertex,
    output_path: Transport,
    scattered: bool,
    primary_lighting: vec3f,
    diffuse_fraction: vec3f,
    through_sheet: bool,
}

// Advance the path RNG by the same number of dimensions in all modes.
// A change in film sampling should not reshuffle the lighting sequence.
fn camera_coordinates(xy: vec2u, size: vec2u, index: u32, ordinal: u32, rng: ptr<function, u32>) -> vec4f {
    let jitter = pair(rng);
    var aperture = vec2f(0.);
    if frame.lens.w > 0. {
        aperture = pair(rng);
    }
    var film = vec4f(jitter, aperture);
    let film_aa = frame.use_pattern == 2u && (frame.di.w & 32u) != 0u && !replicated_halton();
    if frame.use_pattern == 1u || film_aa {
        film = camera_pattern(index, ordinal, frame.seed);
    } else if frame.use_pattern == 2u {
        let key = SampleKey(index, ordinal, 0u);
        film = vec4f(halton(key, 2u), halton(key, 3u), 0., 0.);
        if frame.lens.w > 0. {
            film = vec4f(film.xy, halton(key, 53u), halton(key, 59u));
        }
    }
    return vec4f((vec2f(xy) + film.xy) / vec2f(size), film.zw);
}

fn camera_ray(camera: vec4f) -> RayState {
    let uv = camera.xy;
    var origin = unproject(uv, 0.0);
    let ray = unproject(uv, 1.0) - origin;
    var dir = normalize(ray);
    var limit = length(ray);
    if (frame.lens.w > 0.0) {
        let forward = -frame.lens.xyz;
        let eye = -forward * (3.6 * frame.radius);
        let focus = eye + dir * (frame.focus.x / dot(dir, forward));
        let aperture = disk(camera.zw) * frame.lens.w;
        let start = eye + basis(forward) * vec3f(aperture, 0.0);
        dir = normalize(focus - start);
        let scale = frame.radius / dot(dir, forward);
        origin = start + dir * (0.05 * scale);
        limit = 11.95 * scale;
    }
    var state: RayState;
    state.origin = origin;
    state.dir = dir;
    state.limit = limit;
    state.throughput = vec3f(1.0);
    let pixel = 2.0 * length(frame.inverse[0].xyz) / f32(frame.width);
    state.cone = select(vec2f(pixel, 0.0), vec2f(0.0, pixel), abs(frame.inverse[2].w) > 1e-6);
    return state;
}

fn bounce(ray: ptr<function, RayState>, aux: ptr<function, Auxiliary>, rng: ptr<function, u32>) -> bool {
    // Carried across compaction for exactly one continuation. Mesh and
    // volume emitter PDFs keep their own sampling counts.
    let light_trials = select(1., f32(sources()), ((*ray).flags & ALL_LIGHTS) != 0u);
    (*ray).flags &= ~ALL_LIGHTS;
    let bias = frame.radius * 0.000008;
    let depth = (*ray).depth;
    var light = nearest_panel((*ray).origin, (*ray).dir, (*ray).limit);
    var media = (*ray).media;
    let current = owner(&media);
    let hit = optical_hit((*ray).origin, (*ray).dir, light.distance, current, &media, true, 0u);
    let medium = medium_at(&media, media.depth);
    let sigma = medium.absorption.xyz;
    let rate = medium.model.w;
    let stop = select(hit.t, light.distance, hit.t < 0.0);
    if (tracking_rate() > 0.0 || rate > 0.0) {
        // Race homogeneous scattering against heterogeneous volume events.
        // Absorption is analytic. Scattering survival is sampled exactly once.
        var walk = FAR;
        if (rate > 0.0) {
            walk = -log(random(rng)) / rate;
        }
        var event = Flight(-1.0, vec3f(0.0));
        if (tracking_rate() > 0.0) {
            if thermal_grid() {
                var first = random(rng);
                if depth == 0u && frame.use_pattern == 2u {
                    let shift = hash((*ray).pixel ^ hash(frame.seed ^ 0x482ba6d9u));
                    let bits = (*ray).ordinal * 0x9e3779b9u + shift;
                    first = (f32(bits >> 9u) + 0.5) / 8388608.;
                }
                let resolve = depth == 0u && frame.use_pattern == 2u;
                var conditioned = false;
                var trace = true;
                if resolve && media.depth == 0u && !(*aux).observe && !(*aux).probe {
                    // For a receiver beyond the thermal grid, sample which
                    // branch to continue before drawing the event location.
                    let span = volume_interval((*ray).origin, (*ray).dir, stop);
                    if span.y > span.x && span.y < stop {
                        let survival = smoke_transmission((*ray).origin, (*ray).dir, stop);
                        if survival >= 0. {
                            let opacity = 1. - survival;
                            // A primary miss has a known unscattered endpoint.
                            // Integrate that branch exactly, then spend the same
                            // path on a collision conditional on extinction.
                            if hit.t < 0. && opacity > 0. {
                                var endpoint = light.emission;
                                if light.distance == (*ray).limit {
                                    endpoint = background((*ray).dir).emission;
                                }
                                let ballistic = (*ray).throughput * survival * endpoint;
                                (*ray).radiance += ballistic;
                                (*aux).output_path.visible += ballistic;
                                (*ray).throughput *= opacity;
                                first = max(1e-30, 1. - first * opacity);
                                conditioned = true;
                            } else {
                                // Surface radiance is unknown. Sample a mixture
                                // and preserve both branch probabilities.
                                let chance = min(1. - 0.5 * survival, 12. * opacity);
                                if first < chance {
                                    let weight = opacity / chance;
                                    first = max(1e-30, 1. - first * weight);
                                    (*ray).throughput *= weight;
                                    conditioned = true;
                                } else {
                                    (*ray).throughput *= survival / (1. - chance);
                                    trace = false;
                                }
                            }
                        }
                    }
                }
                if trace {
                    event = luminous_flight((*ray).origin, (*ray).dir, min(stop, walk), sigma,
                        first, resolve, conditioned, rng);
                    if conditioned && event.distance < 0. {
                        return false;
                    }
                }
                if (*ray).volume_pdf > 0. {
                    event.emission *= power_weight((*ray).previous_pdf, (*ray).volume_pdf);
                }
            } else {
                event = flight((*ray).origin, (*ray).dir, min(stop, walk), sigma, rng);
            }
        }
        var albedo = frame.grid_albedo.xyz;
        var g = frame.grid_albedo.w;
        if thermal_grid() && event.distance >= 0. {
            let optical = local_optics((*ray).origin + (*ray).dir * event.distance);
            albedo = optical.xyz;
            g = optical.w;
        }
        if (event.distance < 0.0 && walk < stop) {
            event.distance = walk;
            albedo = vec3f(1.0);
            g = 0.;
        }
        (*ray).radiance += (*ray).throughput * event.emission;
        if (!(*aux).scattered) {
            (*aux).output_path.volume += (*ray).throughput * event.emission;
        }
        if (event.distance >= 0.0) {
            if (depth == frame.bounces || all(albedo == vec3f(0.0))) {
                return false;
            }
            // The sampled free flight stops before the surface. Commit only
            // the buried crossings on that shorter segment.
            if current != 0u {
                var prefix = (*ray).media;
                _ = optical_hit((*ray).origin, (*ray).dir, event.distance, current, &prefix, true, 0u);
                (*ray).media = prefix;
            }
            (*aux).scattered = true;
            (*ray).throughput *= transmittance(sigma, event.distance) * albedo;
            (*ray).cone.x += event.distance * (*ray).cone.y;
            (*ray).cone.y = max((*ray).cone.y, 0.2);
            let extinction = sigma + vec3f(rate);
            (*ray).origin += (*ray).dir * event.distance;
            let scatter_key = SampleKey((*ray).pixel, (*ray).ordinal, select(2u, depth, thermal_grid()));
            if (frame.mis != 0u && sources() > 0u) {
                (*ray).radiance += (*ray).throughput * direct_scatter(
                    (*ray).origin, (*ray).dir, g, extinction, current, rng, scatter_key);
            }
            if (frame.mis != 0u && frame.meshes != 0u) {
                let mesh = sample_mesh((*ray).origin, extinction, current, rng);
                let pdf = phase_pdf((*ray).dir, mesh.dir, g);
                let weight = power_weight(mesh.pdf, pdf);
                (*ray).radiance += (*ray).throughput * mesh.emission * (weight * pdf / mesh.pdf);
            }
            // Inside a dielectric the useful light path usually exits
            // through refraction. Keep its full continuation weight.
            var cone = vec4f(0.);
            if current == 0u {
                cone = emission_cone((*ray).origin);
            }
            if cone.w > 0. {
                let d = sample_cone_light(cone, rng);
                let pdf = 1. / (TAU * cone.w);
                let phase = phase_pdf((*ray).dir, d, g);
                let light_path = flame_connection((*ray).origin, d, extinction, current, rng);
                (*ray).radiance += (*ray).throughput * light_path * (phase * power_weight(pdf, phase) / pdf);
            }
            let direction = scatter_direction((*ray).dir, g, direction_pair(scatter_key, rng));
            (*ray).volume_pdf = competing_volume_pdf(cone, direction);
            if thermal_grid() && use_halton(scatter_key) && depth == 0u && sources() <= 16u {
                (*ray).flags |= ALL_LIGHTS;
            }
            (*ray).previous_pdf = phase_pdf((*ray).dir, direction, g);
            (*ray).dir = direction;
            (*ray).limit = FAR;
            return true;
        }
    }
    if (hit.t < 0.0) {
        let panel_hit = light.distance < (*ray).limit;
        if (light.distance == (*ray).limit) {
            light = background((*ray).dir);
            // Keep the first reflected image and all straight-through
            // transmission sharp. Only the opt-in studio has a second level.
            let cells = frame.env_size.x * frame.env_size.y;
            if (*ray).flags == 8u && (frame.di.w & 2u) != 0u {
                light.emission = sky_level((*ray).dir, vec2u(64u, 32u), cells);
            }
        }
        var weight = 1.0;
        // The light sampler owns panel connections through straight sheets.
        // Camera paths, reflections and subsequent diffuse hits stay active.
        if panel_hit && (*ray).previous_pdf < 0. {
            return false;
        }
        if (frame.mis != 0u && (*ray).previous_pdf > 0.0) {
            weight = power_weight((*ray).previous_pdf, light_trials * light.pdf);
        }
        if (*aux).observe && media.depth == 0u && !(*aux).scattered {
            // The eye prefix may itself traverse glass. Only a smooth
            // suffix after the first exterior receiver is replaced.
            if (*aux).merge_depth > 0u && depth > (*aux).merge_depth
                && (panel_hit || frame.emission_bound.w > 0.) {
                weight = 0.;
            } else if panel_hit {
                weight *= 1. - (*aux).split;
            }
        }
        var contribution = (*ray).throughput * transmittance(sigma, light.distance) * light.emission * weight;
        // A bright panel seen via glass after a diffuse/glossy receiver
        // can dominate a whole pixel. Preserve visible and primary glass.
        if frame.caustic_limit > 0. && (*ray).flags == 3u {
            let peak = max(contribution.x, max(contribution.y, contribution.z));
            contribution *= frame.caustic_limit / max(peak, frame.caustic_limit);
        }
        (*ray).radiance += contribution;
        if (!(*aux).scattered && depth == 0u) {
            (*aux).output_path.visible += contribution;
        } else if (!(*aux).scattered && depth == 1u) {
            (*aux).output_path.direct += contribution;
        }
        return false;
    }
    // Hidden crossings persist even if the next visible boundary reflects.
    (*ray).media = media;
    (*ray).throughput *= transmittance(sigma, hit.t);
    (*ray).cone.x += hit.t * (*ray).cone.y;
    let node = instances[hit.index].node;
    // Direct and continuation estimators must evaluate the same emitter mip.
    let emitter_hit = node < arrayLength(&optics) && optics[node].model.x == 5.0;
    let diameter = select((*ray).cone.x, 0.0, depth == 0u || emitter_hit);
    var s = mapped_hit(hit, (*ray).origin, (*ray).dir, diameter);
    if depth == 0u && bitcast<u32>(instances[hit.index].rows[0].w) != 0u {
        (*aux).output_path.streamed = 1u;
    }
    if (emitter_hit) {
        s.unlit = true;
        s.base = emitter_radiance(node, s);
        if (frame.mis != 0u && (*ray).previous_pdf > 0.0 && frame.meshes != 0u) {
            s.base *= power_weight((*ray).previous_pdf, mesh_pdf((*ray).origin, node + 1u));
        }
    }
    if (s.unlit) {
        (*ray).radiance += (*ray).throughput * s.base;
        if (!(*aux).scattered && depth == 0u) {
            (*aux).output_path.visible += (*ray).throughput * s.base;
        } else if (!(*aux).scattered && depth == 1u) {
            (*aux).output_path.direct += (*ray).throughput * s.base;
        }
        return false;
    }
    if (depth == frame.bounces) {
        return false;
    }
    var model = vec2f(0.0, 1.5);
    if (node < arrayLength(&optics)) {
        model = optics[node].model.xy;
        if model.x == 7. {
            s.base *= 1. - optics[node].model.z;
        }
        if (model.x == 4.0) {
            s.base = wood_albedo(hit, s, optics[node].model.zw);
        }
    }
    let key = SampleKey((*ray).pixel, (*ray).ordinal, depth);
    let eye = -(*ray).dir;
    (*ray).origin = s.p + s.face * bias;
    if (*aux).observe {
        let opaque = model.x != 2. && model.x != 3.;
        let eligible = opaque && media.depth == 0u && !(*aux).scattered;
        if opaque || !delta_boundary(node, model) {
            (*aux).merge_depth = 0u;
            if merging() && eligible && ((*ray).flags & 3u) == 0u {
                (*aux).merge_depth = depth + 1u;
            }
            // Sum the light-side proposal shares in reverse order.
            // Each additional opaque vertex halves all older shares.
            if connecting() && eligible {
                (*aux).split *= 0.5;
                if (*aux).vertex.valid {
                    let previous = (*aux).vertex;
                    (*aux).split += 0.5 * connection_share(previous, s, model, (*ray).previous_pdf);
                }
            } else {
                (*aux).split = 0.;
            }
        }
        (*aux).vertex.valid = false;
        if eligible {
            (*aux).vertex = ShiftVertex(s, model, eye, (*ray).origin, (*ray).throughput,
                vec3f(0.), 0., depth, true);
            (*aux).owner = node;
        }
    }
    let combine_mesh = frame.options == 1u && depth == 0u && frame.meshes > 0u;
    if (frame.mis != 0u && (sources() > 0u || combine_mesh) && model.x != 2.0 && model.x != 3.0) {
        var diffuse = vec3f(0.0);
        var light_key = key;
        // The first diffuse receiver may be behind several sheets.
        // Use the reserved second-event dimensions for its panel sample.
        if panel_film_shadows() && depth >= 2u && ((*ray).flags & 3u) == 0u {
            light_key.depth = 1u;
        }
        let connection = (*ray).throughput * direct(s, model, eye, (*ray).origin, sigma + vec3f(rate), current, rng, &diffuse, light_key, hit, (*aux).split);
        (*ray).radiance += connection;
        if (depth == 0u) {
            (*aux).output_path.direct += connection;
            (*aux).output_path.diffuse += (*ray).throughput * diffuse;
        }
    }
    if (frame.mis != 0u && frame.meshes != 0u && !combine_mesh && model.x != 2.0 && model.x != 3.0) {
        let mesh = sample_mesh((*ray).origin, sigma + vec3f(rate), current, rng);
        let bsdf = evaluate(s, model, eye, mesh.dir);
        let density = continuation_pdf((*ray).origin, model, mesh.dir, bsdf.pdf);
        let weight = power_weight(mesh.pdf, density);
        let add = (*ray).throughput * bsdf.value * mesh.emission * (weight / mesh.pdf);
        (*ray).radiance += add;
        if (depth == 0u) {
            (*aux).output_path.direct += add;
            (*aux).output_path.diffuse += (*ray).throughput * bsdf.diffuse * mesh.emission * (weight / mesh.pdf);
        }
    }
    var flame_cone = vec4f(0.);
    if model.x != 2. && model.x != 3. {
        flame_cone = emission_cone((*ray).origin);
        if flame_cone.w > 0. {
            let d = sample_cone_light(flame_cone, rng);
            let bsdf = evaluate(s, model, eye, d);
            if model.x == 7. && dot(s.face, d) < 0. {
                let chord = diffusion_exit(s, hit, d, FAR);
                if chord.w > 0. {
                    let start = s.p - s.face * bias + d * chord.w;
                    let light_path = flame_connection(start, d, sigma + vec3f(rate), current, rng);
                    let transmitted = (*ray).throughput * chord.rgb * light_path * (TAU * flame_cone.w);
                    (*ray).radiance += transmitted;
                    if depth == 0u {
                        (*aux).output_path.direct += transmitted;
                        (*aux).output_path.diffuse += transmitted;
                    }
                }
            } else if any(bsdf.value > vec3f(0.)) {
                let pdf = 1. / (TAU * flame_cone.w);
                let density = continuation_pdf((*ray).origin, model, d, bsdf.pdf);
                let radiance = flame_connection((*ray).origin, d, sigma + vec3f(rate), current, rng);
                let weighted = (*ray).throughput * radiance * (power_weight(pdf, density) / pdf);
                (*ray).radiance += weighted * bsdf.value;
                if depth == 0u {
                    (*aux).output_path.direct += weighted * bsdf.value;
                    (*aux).output_path.diffuse += weighted * bsdf.diffuse;
                }
            }
        }
    }
    var eta = 1.0;
    if (model.x == 2.0) {
        eta = ratio_at(&media, node, s.entering);
    }
    // For the studio, keep the stratified path through overlapping films.
    // A fourth sheet is common at a contact. Early roulette discards many
    // of the dim secondary reflections which light the overlap.
    let layered = model.x == 3. && optics[node].model.z < 0. && (frame.di.w & 4u) != 0u
        && frame.use_pattern == 2u && depth < 8u;
    var sample: Scatter;
    if (model.x == 3.0) {
        var choice = lobe_choice(key, rng);
        let paired = frame.use_pattern == 2u && optics[node].model.z < 0.;
        if paired && depth == 0u {
            // The primary delta hit has no continuous direct light sample.
            choice = halton(key, 5u);
        } else if paired && depth > 0u && (depth <= 4u || layered) && (*ray).sheet_residual > 0. {
            choice = (*ray).sheet_residual;
        }
        var residual: f32;
        sample = film_sample(s, eye, local_point(hit), optics[node], choice, &residual);
        // Continue the stratified conditional sample through successive
        // sheets. Low bits of flags belong to caustic path classification.
        if paired {
            (*ray).sheet_residual = clamp(residual, 0.000000059604645, 0.99999994);
        }
        if optics[node].model.z < 0. && dot(sample.dir, s.face) > 0. && (*ray).flags < 8u {
            (*ray).flags += 4u;
        }
    } else if (model.x == 2.0 && optics[node].model.z > 0.0) {
        if (frame.mis != 0u && eta != 1.0) {
            var other_stack = media;
            cross_interface(&other_stack, node, s.entering);
            let other = medium_at(&other_stack, other_stack.depth);
            let incoming = sigma + vec3f(rate);
            let outgoing = other.absorption.xyz + vec3f(other.model.w);
            let term = (*ray).throughput * direct_interface(s, eye, eta, incoming, outgoing, vec2u(current, owner(&other_stack)), rng, key);
            (*ray).radiance += term;
            if (depth == 0u) {
                (*aux).output_path.direct += term;
            }
        }
        sample = rough_interface(s, eye, eta, rng, key);
    } else {
        sample = guided_scatter((*ray).origin, s, model, eye, eta, rng, key);
    }
    // Capture the actual continuation, including a rejected lobe. The
    // eligibility decision is independent of that random direction.
    if (*aux).probe && !(*aux).vertex.valid && depth < 3u && !(*aux).scattered
        && (depth == 0u || (frame.options == 5u && (*ray).previous_pdf == 0.))
        && model.x != 2. && model.x != 3. && media.depth == 0u {
        (*aux).vertex = ShiftVertex(s, model, eye, (*ray).origin, (*ray).throughput,
            sample.dir, sample.pdf, depth, true);
    }
    if (depth == 0u && frame.adaptive.w > 0.0) {
        (*aux).primary_lighting = (*aux).output_path.direct;
        if (model.x == 2.0 || model.x == 3.0) {
            (*aux).through_sheet = dot(sample.dir, s.face) < 0.0;
        } else {
            let first = evaluate(s, model, eye, sample.dir);
            (*aux).diffuse_fraction = first.diffuse / max(first.value, vec3f(1e-30));
        }
    }
    if model.x != 3. {
        (*ray).flags &= 3u;
        (*ray).sheet_residual = 0.;
    }
    if model.x == 2. {
        if (*ray).flags == 1u {
            (*ray).flags = 3u;
        }
    } else if model.x != 3. {
        (*ray).flags = 1u;
    }
    if (sample.transmitted) {
        cross_interface(&media, node, s.entering);
        (*ray).media = media;
    }
    (*ray).throughput *= sample.weight;
    let peak = max((*ray).throughput.x, max((*ray).throughput.y, (*ray).throughput.z));
    if (peak <= 0.0 && !(*aux).probe) {
        return false;
    }
    if (depth >= 3u && !layered) {
        let survival = clamp(peak, 0.05, 0.95);
        if (random(rng) >= survival) {
            return false;
        }
        (*ray).throughput /= survival;
    }
    if (depth == 0u) {
        let scale = select(1.0, max(0.0, 3.6 * frame.radius - dot(s.p, frame.axis.xyz)), abs(frame.inverse[2].w) > 1e-6);
        (*ray).cone.x = 2.0 * scale * length(frame.inverse[0].xyz) / f32(frame.width);
    }
    if (sample.transmitted) {
        (*ray).cone.y *= eta;
    }
    if (model.x != 3.0 && (model.x != 2.0 || optics[node].model.z > 0.0)) {
        (*ray).cone.y = max((*ray).cone.y, 0.25 * s.rough * s.rough);
    }
    (*ray).dir = normalize(sample.dir);
    if (dot((*ray).dir, s.face) < 0.0) {
        (*ray).origin = s.p - s.face * bias;
    }
    let straight = model.x == 3. && optics[node].model.z < 0. && dot(sample.dir, s.face) < 0.;
    let sampled_panel = panel_film_shadows() && straight && (*ray).previous_pdf != 0.;
    (*ray).previous_pdf = select(sample.pdf, -1., sampled_panel);
    (*ray).volume_pdf = competing_volume_pdf(flame_cone, (*ray).dir);
    (*ray).limit = FAR;
    return peak > 0.;
}

fn path(camera: vec4f, index: u32, ordinal: u32, rng: ptr<function, u32>) -> Transport {
    var state = camera_ray(camera);
    state.pixel = index;
    state.ordinal = ordinal;
    var aux: Auxiliary;
    for (var i = 0u; i <= frame.bounces; i += 1u) {
        state.depth = i;
        if (!bounce(&state, &aux, rng)) {
            break;
        }
    }
    let radiance = state.radiance;
    aux.output_path.beauty = radiance;
    if (aux.scattered) {
        aux.output_path.volume = radiance - aux.output_path.visible - aux.output_path.direct;
    }
    let residual = radiance - aux.output_path.visible - aux.output_path.volume - aux.primary_lighting;
    aux.output_path.diffuse += aux.diffuse_fraction * residual;
    if (aux.through_sheet) {
        aux.output_path.transmission = residual;
    }
    return aux.output_path;
}

// Choose effort from pinhole geometry alone, never from a noisy light
// sample. Keep the centre ray deterministic for all batches in a stratum.
fn footprint_paths(g: Guides, xy: vec2u, size: vec2u) -> u32 {
    if (frame.di.w & 32u) == 0u || frame.use_pattern != 2u || frame.adaptive.w == 0.
        || replicated_halton() || frame.options != 0u || frame.transport.x != 0.
        || (g.visibility & 1u) == 0u || g.reserved == 0u {
        return 1u;
    }
    let node = g.reserved - 1u;
    if node >= arrayLength(&optics) || optics[node].model.x != 3. {
        return 1u;
    }
    let uv = (vec2f(xy) + 0.5) / vec2f(size);
    let eye = normalize(unproject(uv, 0.) - unproject(uv, 1.));
    return select(1u, 4u, abs(dot(eye, g.normal)) < 0.41);
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if (any(id.xy >= size)) {
        return;
    }
    let index = id.y * size.x + id.x;
    // A zero-count dispatch refreshes only geometry at the shutter midpoint.
    // Exposure sums, moments and the sample sequence remain untouched.
    if (frame.count == 0u) {
        let hit = first_hit((vec2f(id.xy) + 0.5) / vec2f(size));
        guides[index].uv = hit.uv;
        guides[index].triangle = hit.triangle;
        guides[index].object = hit.object;
        guides[index].reserved = hit.reserved;
        guides[index].albedo = hit.albedo;
        guides[index].depth = hit.depth;
        guides[index].normal = hit.normal;
        guides[index].roughness = hit.roughness;
        guides[index].material = hit.material;
        guides[index].visibility = (guides[index].visibility & ~1u) | hit.visibility;
        return;
    }
    if (frame.options == 1u) {
        sums[di_bank(frame.start) + index] = vec4f(0.0);
    }
    var sum = vec3f(0.0);
    var n = 0.0;
    var g: Guides;
    if (frame.start != 0u) {
        sum = sums[index].rgb;
        n = sums[index].w;
        if (frame.adaptive.w > 0.0) {
            g = guides[index];
        }
    } else if (frame.adaptive.w > 0.0) {
        g = first_hit((vec2f(id.xy) + 0.5) / vec2f(size));
    }
    let replicated = replicated_halton();
    let stride = size.x * size.y;
    var means: array<vec4f, 2>;
    if replicated && frame.start != 0u {
        means[0] = sums[index + stride];
        means[1] = sums[index + 2u * stride];
    }
    // Freeze the per-pixel budget for the entire exposure. Midpoint
    // guide refreshes keep bit 31, so all shutter strata weigh equally.
    if frame.start == 0u && footprint_paths(g, id.xy, size) == 4u {
        g.visibility |= 0x80000000u;
    }
    let budget = select(1u, 4u, (g.visibility & 0x80000000u) != 0u);
    for (var i = 0u; i < frame.count * budget; i += 1u) {
        if (converged(g, n) && (u32(n) % 8u == 0u)) {
            break;
        }
        let sequence = frame.start + i / budget + (i % budget) * 1000003u;
        var rng = hash(index ^ hash(frame.seed + sequence));
        let camera = camera_coordinates(id.xy, size, index, sequence, &rng);
        let sample = path(camera, index, sequence, &rng);
        sum += sample.beauty;
        n += 1.0;
        if (frame.adaptive.w > 0.0) {
            g.visibility += sample.streamed << 1u;
            g.visible += sample.visible;
            g.direct += sample.direct;
            g.volume += sample.volume;
            g.diffuse += sample.diffuse;
            g.transmission += sample.transmission;
            let y = dot(sample.beauty, vec3f(0.2126, 0.7152, 0.0722));
            let delta = y - g.mean;
            g.mean += delta / n;
            if replicated {
                let ordinal = u32(n) - 1u;
                let row = (ordinal >> 2u) & 1u;
                let lane = ordinal & 3u;
                let old = means[row][lane];
                means[row][lane] = old + (y - old) / f32(1u + (ordinal >> 3u));
            }
            if !replicated || n < 8. {
                g.m2 += delta * (y - g.mean);
            } else if (u32(n) % 8u == 0u || i + 1u == frame.count) {
                // At balanced checkpoints Var(mean) = sum((m_j - mean)^2) / 56.
                // Store it in the existing n*(n-1) units for film and convergence.
                // At partial readbacks the unequal-length estimate is approximate.
                if u32(n) % 8u == 0u {
                    g.mean = dot(means[0] + means[1], vec4f(0.125));
                }
                let a = means[0] - vec4f(g.mean);
                let b = means[1] - vec4f(g.mean);
                g.m2 = (dot(a, a) + dot(b, b)) * (n * (n - 1.) / 56.);
            }
        }
    }
    if (frame.adaptive.w > 0.0) {
        guides[index] = g;
    }
    if replicated {
        sums[index + stride] = means[0];
        sums[index + 2u * stride] = means[1];
    }
    sums[index] = vec4f(sum, n);
    textureStore(output, id.xy, vec4f(display(sum / n), 1.0));
}
