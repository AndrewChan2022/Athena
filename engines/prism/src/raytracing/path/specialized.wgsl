// Opaque paths have no medium stack or sheet history. A path owns a fixed
// slot for the sample. Queues move indices only, never the entire record.
struct OpaqueRay {
    origin: vec3f,
    limit: f32,
    dir: vec3f,
    previous_pdf: f32,
    throughput: vec3f,
    depth: u32,
    radiance: vec3f,
    pixel: u32,
    cone: vec2f,
    seed: u32,
    ordinal: u32,
}

// The two payload words hold a hit until shading and a light connection
// afterwards. The last four scalars are independent, dense work lists.
struct WorkSlot {
    ray: OpaqueRay,
    payload: vec4u,
    extra: vec4u,
    diffuse: u32,
    glossy: u32,
    shadow: u32,
    next: u32,
}

struct Dispatch {
    groups: atomic<u32>,
    y: atomic<u32>,
    z: atomic<u32>,
    count: atomic<u32>,
}

struct WaveJobs {
    counts: array<Dispatch, 6>,
    slots: array<WorkSlot>,
}

@group(0) @binding(16) var<storage, read_write> jobs: WaveJobs;

fn reserve_job(list: u32) -> u32 {
    let i = atomicAdd(&jobs.counts[list].count, 1u);
    if i % 64u == 0u {
        atomicAdd(&jobs.counts[list].groups, 1u);
    }
    if i == 0u {
        atomicStore(&jobs.counts[list].y, 1u);
        atomicStore(&jobs.counts[list].z, 1u);
    }
    return i;
}

fn finish_opaque(ray: OpaqueRay) {
    sums[ray.pixel] += vec4f(ray.radiance, 1.);
}

// Misses, visible panels and the final depth require no material dispatch.
fn classify(slot: u32, input_ray: OpaqueRay) {
    var ray = input_ray;
    var light = nearest_panel(ray.origin, ray.dir, ray.limit);
    let hit = trace(ray.origin, ray.dir, light.distance, 0u);
    // Each active slot has exactly one destination. The glass and volume
    // lists grow backwards into unused diffuse and glossy index storage.
    if frame.grid_size.x != 0u {
        let stop = select(hit.t, light.distance, hit.t < 0.);
        let interval = volume_interval(ray.origin, ray.dir, stop);
        if interval.x < interval.y {
            jobs.slots[slot].ray = ray;
            let index = reserve_job(3u);
            jobs.slots[arrayLength(&jobs.slots) - 1u - index].glossy = slot;
            return;
        }
    }
    if hit.t < 0. {
        if light.distance == ray.limit {
            light = background(ray.dir);
        }
        var weight = 1.;
        if frame.mis != 0u && ray.previous_pdf > 0. {
            weight = power_weight(ray.previous_pdf, light.pdf);
        }
        ray.radiance += ray.throughput * light.emission * weight;
        finish_opaque(ray);
        return;
    }
    let instance = instances[hit.index];
    if instance.unlit != 0u || ray.depth == frame.bounces {
        if instance.unlit != 0u {
            let diameter = select(ray.cone.x + hit.t * ray.cone.y, 0., ray.depth == 0u);
            let s = mapped_hit(hit, ray.origin, ray.dir, diameter);
            ray.radiance += ray.throughput * s.base;
        }
        finish_opaque(ray);
        return;
    }
    jobs.slots[slot].ray = ray;
    if instance.node < arrayLength(&optics) {
        let model = optics[instance.node].model;
        if model.x == 2. && model.w > 0. {
            let index = reserve_job(3u);
            jobs.slots[arrayLength(&jobs.slots) - 1u - index].glossy = slot;
            return;
        }
        if model.x == 2. || model.x == 3. {
            let index = reserve_job(2u);
            jobs.slots[arrayLength(&jobs.slots) - 1u - index].diffuse = slot;
            return;
        }
    }
    jobs.slots[slot].payload = vec4u(bitcast<u32>(hit.t), hit.index, hit.triangle, 0u);
    jobs.slots[slot].extra = vec4u(bitcast<vec2u>(hit.uv), 0u, 0u);
    if instance.node < arrayLength(&optics) && optics[instance.node].model.x == 1. {
        let index = reserve_job(0u);
        jobs.slots[index].diffuse = slot;
    } else {
        let index = reserve_job(1u);
        jobs.slots[index].glossy = slot;
    }
}

@compute @workgroup_size(64)
fn opaque_primary(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= tile.w {
        return;
    }
    let pixel = tile.z + id.x;
    let ordinal = u32(sums[pixel].w);
    let xy = vec2u(pixel % tile.x, pixel / tile.x);
    var rng = hash(pixel ^ hash(frame.seed + ordinal));
    let camera = camera_coordinates(xy, tile.xy, pixel, ordinal, &rng);
    let ray = camera_ray(camera);
    classify(id.x, OpaqueRay(ray.origin, ray.limit, ray.dir, 0., vec3f(1.), 0u,
        vec3f(0.), pixel, ray.cone, rng, ordinal));
}

@compute @workgroup_size(64)
fn path_hit(@builtin(global_invocation_id) id: vec3u) {
    if id.x < atomicLoad(&jobs.counts[5].count) {
        let slot = jobs.slots[id.x].next;
        classify(slot, jobs.slots[slot].ray);
    }
}

// Opaque fixed-sample transport uses the same light, BSDF, texture, MIS and
// random dimensions as bounce(). Defer just the binary visibility query.
fn shade_opaque(slot: u32, lambert: bool) {
    var ray = jobs.slots[slot].ray;
    let data = jobs.slots[slot].payload;
    let hit = Hit(bitcast<f32>(data.x), data.y, data.z, bitcast<vec2f>(jobs.slots[slot].extra.xy));
    let node = instances[hit.index].node;
    ray.cone.x += hit.t * ray.cone.y;
    var s = mapped_hit(hit, ray.origin, ray.dir, select(ray.cone.x, 0., ray.depth == 0u));
    var model = vec2f(1., 1.);
    if !lambert {
        model = vec2f(0., 1.5);
        if node < arrayLength(&optics) {
            model = optics[node].model.xy;
            if model.x == 4. {
                s.base = wood_albedo(hit, s, optics[node].model.zw);
            }
        }
    }
    let eye = -ray.dir;
    let key = SampleKey(ray.pixel, ray.ordinal, ray.depth);
    ray.origin = s.p + s.face * (frame.radius * 0.000008);
    var rng = ray.seed;
    var shadow = false;
    var value = vec3f(0.);
    if frame.mis != 0u && sources() > 0u {
        let light = ordinary_light(ray.origin, &rng, key);
        let bsdf = evaluate(s, model, eye, light.dir);
        let limit = light.distance * 0.99998;
        if light.pdf > 0. && bsdf.pdf > 0. && nearest_panel(ray.origin, light.dir, limit).distance >= limit {
            let competing = continuation_pdf(ray.origin, model, light.dir, bsdf.pdf);
            let weight = power_weight(light.pdf, competing);
            // A stochastic visibility test must consume its random samples
            // before continuation. Only binary visibility can be deferred.
            if frame.grid_size.x != 0u {
                if trace(ray.origin, light.dir, limit, 4u).t < 0. {
                    let attenuation = visibility(ray.origin, light.dir, limit, &rng);
                    ray.radiance += ray.throughput * (bsdf.value * light.emission * (weight * attenuation / light.pdf));
                }
            } else {
                value = ray.throughput * (bsdf.value * light.emission * (weight / light.pdf));
                jobs.slots[slot].payload = bitcast<vec4u>(vec4f(light.dir, limit));
                shadow = true;
            }
        }
    }
    let sample = guided_scatter(ray.origin, s, model, eye, 1., &rng, key);
    ray.throughput *= sample.weight;
    let peak = max(ray.throughput.x, max(ray.throughput.y, ray.throughput.z));
    var live = peak > 0.;
    if live && ray.depth >= 3u {
        let survival = clamp(peak, 0.05, 0.95);
        live = random(&rng) < survival;
        ray.throughput /= survival;
    }
    if live {
        if ray.depth == 0u {
            let scale = select(1., max(0., 3.6 * frame.radius - dot(s.p, frame.axis.xyz)), abs(frame.inverse[2].w) > 1e-6);
            ray.cone.x = 2. * scale * length(frame.inverse[0].xyz) / f32(frame.width);
        }
        ray.cone.y = max(ray.cone.y, 0.25 * s.rough * s.rough);
        ray.dir = normalize(sample.dir);
        ray.previous_pdf = sample.pdf;
        ray.depth += 1u;
        ray.seed = rng;
        ray.limit = FAR;
        let index = reserve_job(5u);
        jobs.slots[index].next = slot;
    }
    if shadow {
        jobs.slots[slot].extra = vec4u(bitcast<vec3u>(value), u32(live));
        let index = reserve_job(4u);
        jobs.slots[index].shadow = slot;
    } else if !live {
        finish_opaque(ray);
        return;
    }
    jobs.slots[slot].ray = ray;
}

@compute @workgroup_size(64)
fn shade_diffuse(@builtin(global_invocation_id) id: vec3u) {
    if id.x < atomicLoad(&jobs.counts[0].count) {
        shade_opaque(jobs.slots[id.x].diffuse, true);
    }
}

@compute @workgroup_size(64)
fn shade_glossy(@builtin(global_invocation_id) id: vec3u) {
    if id.x < atomicLoad(&jobs.counts[1].count) {
        shade_opaque(jobs.slots[id.x].glossy, false);
    }
}

@compute @workgroup_size(64)
fn shadow_visibility(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= atomicLoad(&jobs.counts[4].count) {
        return;
    }
    let slot = jobs.slots[id.x].shadow;
    let connection = bitcast<vec4f>(jobs.slots[slot].payload);
    let extra = jobs.slots[slot].extra;
    var ray = jobs.slots[slot].ray;
    if trace(ray.origin, connection.xyz, connection.w, 4u).t < 0. {
        ray.radiance += bitcast<vec3f>(extra.xyz);
    }
    if extra.w == 0u {
        finish_opaque(ray);
    } else {
        jobs.slots[slot].ray.radiance = ray.radiance;
    }
}

// Start the shared transport loop at the first non-opaque event. The
// original hit is retraced so the full medium state remains invocation-local.
// No later dielectric or volume event needs to serialize a 32-entry stack.
@group(0) @binding(17) var<uniform> special_list: vec4u;

@compute @workgroup_size(64)
fn optical_suffix(@builtin(global_invocation_id) id: vec3u) {
    let list = special_list.x;
    if id.x >= atomicLoad(&jobs.counts[list].count) {
        return;
    }
    let index = arrayLength(&jobs.slots) - id.x - 1u;
    let slot = select(jobs.slots[index].diffuse, jobs.slots[index].glossy, list == 3u);
    let source = jobs.slots[slot].ray;
    var ray: RayState;
    ray.origin = source.origin;
    ray.dir = source.dir;
    ray.limit = source.limit;
    ray.previous_pdf = source.previous_pdf;
    ray.throughput = source.throughput;
    ray.radiance = source.radiance;
    ray.pixel = source.pixel;
    ray.ordinal = source.ordinal;
    ray.cone = source.cone;
    ray.flags = select(0u, 1u, source.depth > 0u);
    var aux: Auxiliary;
    var rng = source.seed;
    for (var depth = source.depth; depth <= frame.bounces; depth++) {
        ray.depth = depth;
        if !bounce(&ray, &aux, &rng) {
            break;
        }
    }
    sums[ray.pixel] += vec4f(ray.radiance, 1.);
}
