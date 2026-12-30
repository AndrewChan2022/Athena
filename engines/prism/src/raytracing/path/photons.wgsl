// A path writes its own slot. Bucket heads are independent atomic words
// interleaved with the slots. Zero terminates a chain, slot IDs start at 1.
struct LightVertex {
    p: vec3f,
    head: atomic<u32>,
    flux: vec3f,
    next: u32,
    incoming: vec3f,
    inst: u32,
    normal: vec3f,
    events: u32,
    uv: vec2f,
    triangle: u32,
    panel: u32,
}
struct LightMap {
    emitted: atomic<u32>,
    deposited: atomic<u32>,
    specular: atomic<u32>,
    merges: atomic<u32>,
    connections: atomic<u32>,
    reflections: atomic<u32>,
    transmissions: atomic<u32>,
    deepest: atomic<u32>,
    multi: atomic<u32>,
    linked_multi: atomic<u32>,
    sky: atomic<u32>,
    film: atomic<u32>,
    slots: array<LightVertex>,
}
@group(0) @binding(15) var<storage, read_write> photons: LightMap;

fn merging() -> bool {
    return (u32(frame.transport.x) & 3u) != 0u;
}

fn connecting() -> bool {
    return (u32(frame.transport.x) & 4u) != 0u && frame.panels > 0u;
}

fn delta_boundary(node: u32, model: vec2f) -> bool {
    if model.x == 3. {
        return true;
    }
    return model.x == 2. && all(optics[node].model.zw == vec2f(0.));
}

fn photon_cell(p: vec3f) -> vec3i {
    return vec3i(floor(p / (2. * frame.transport.z)));
}

fn bucket(cell: vec3i) -> u32 {
    let v = bitcast<vec3u>(cell);
    return hash(v.x * 73856093u ^ v.y * 19349663u ^ v.z * 83492791u) % arrayLength(&photons.slots);
}

struct EmissionRay {
    origin: vec3f,
    dir: vec3f,
    flux: vec3f,
    panel: u32,
}

// The environment is a directional source projected on a disk enclosing
// every eligible specular boundary. Launch upstream of all blockers.
fn launch_light(rng: ptr<function, u32>) -> EmissionRay {
    let bound = frame.emission_bound;
    var env = 0.;
    if frame.env_size.x > 0u && bound.w > 0. && merging() {
        env = select(0.35, 1., frame.panels == 0u);
    }
    if random(rng) < env {
        let choice = random(rng);
        let sky = sample_environment(choice, pair(rng));
        let offset = basis(sky.dir) * vec3f(disk(pair(rng)) * bound.w, 0.);
        let o = bound.xyz + offset + frame.transport.w * sky.dir;
        let density = sky.pdf * f32(sources()) * env;
        let flux = sky.emission * (PI * bound.w * bound.w / max(density, 1e-30));
        return EmissionRay(o, -sky.dir, flux, 0u);
    }
    if frame.panels == 0u {
        return EmissionRay();
    }
    let index = min(u32(random(rng) * f32(frame.panels)), frame.panels - 1u);
    let light = panels[index];
    let uv = pair(rng) - 0.5;
    let o = light.center + uv.x * light.u.xyz + uv.y * light.v.xyz;
    let n = normalize(cross(light.u.xyz, light.v.xyz));
    let cone = guide_axis(o, bound);
    var chance = 0.;
    if cone.w > 0. && dot(n, cone.xyz) > 0. {
        chance = select(0.9, 0.5, connecting());
    }
    let u = pair(rng);
    var d: vec3f;
    if random(rng) < chance {
        let z = 1. - u.x * cone.w;
        let r = sqrt(max(0., 1. - z * z));
        d = basis(cone.xyz) * vec3f(r * cos(TAU * u.y), r * sin(TAU * u.y), z);
    } else {
        d = basis(n) * vec3f(disk(u), sqrt(1. - u.x));
    }
    let cosine = max(0., dot(n, d));
    var pdf = (1. - chance) * cosine / PI;
    if chance > 0. && dot(d, cone.xyz) >= 1. - cone.w {
        pdf += chance / (TAU * cone.w);
    }
    let power = light.area * f32(frame.panels) * cosine / max((1. - env) * pdf, 1e-30);
    return EmissionRay(o + n * (frame.radius * 0.000008), d, light.emission.xyz * power, 1u);
}

// Trace a light prefix through smooth reflection, refraction and thin films.
// Flux transport has no radiance eta^2 factor. Discrete branch probabilities
// cancel the Fresnel factors. Absorption acts over each actual interior segment.
@compute @workgroup_size(64)
fn emit_paths(@builtin(global_invocation_id) id: vec3u) {
    let slot = id.x;
    if slot >= arrayLength(&photons.slots) {
        return;
    }
    atomicAdd(&photons.emitted, 1u);
    var rng = hash(slot ^ hash(frame.seed + frame.start) ^ 0x28a176d9u);
    var ray: EmissionRay;
    if focused() {
        ray = focused_launch(slot);
    } else {
        ray = launch_light(&rng);
    }
    if all(ray.flux <= vec3f(0.)) {
        return;
    }
    var media: Media;
    var opaque_count = 0u;
    for (var i = 0u; i < frame.bounces; i += 1u) {
        let limit = nearest_panel(ray.origin, ray.dir, FAR).distance;
        let current = owner(&media);
        let hit = optical_hit(ray.origin, ray.dir, limit, current, &media, true, 0u);
        if hit.t < 0. {
            return;
        }
        let medium = medium_at(&media, media.depth);
        ray.flux *= transmittance(medium.absorption.xyz, hit.t);
        let node = instances[hit.index].node;
        var model = vec2f(0., 1.5);
        if node < arrayLength(&optics) {
            model = optics[node].model.xy;
        }
        let s = mapped_hit(hit, ray.origin, ray.dir, 0.);
        if s.unlit || model.x == 5. {
            return;
        }
        if model.x != 2. && model.x != 3. {
            if media.depth != 0u || (i == 0u && !connecting()) {
                return;
            }
            // Randomly choose a connection vertex along the light subpath.
            // At the k-th opaque vertex the endpoint probability is 2^-k.
            // Its reciprocal cancels the matching strategy share on the
            // camera side. Trace intervening specular chains without a split.
            if connecting() && ray.panel != 0u && random(&rng) < 0.5 {
                var material = s;
                if model.x == 4. {
                    material.base = wood_albedo(hit, s, optics[node].model.zw);
                }
                let eye = -ray.dir;
                let step = scatter(material, model, eye, 1., &rng, SampleKey(slot, frame.start, 2u));
                let projected = dot(s.n, step.dir) * dot(s.face, eye);
                if step.pdf <= 0. || projected <= 0. {
                    return;
                }
                // Convert the radiance-mode shading-normal convention to
                // importance transport, with geometric area at both ends.
                let correction = dot(s.n, eye) * dot(s.face, step.dir) / projected;
                ray.flux *= step.weight * correction;
                ray.dir = normalize(step.dir);
                ray.origin = s.p + s.face * (frame.radius * 0.000008);
                opaque_count += 1u;
                continue;
            }
            photons.slots[slot].p = s.p;
            photons.slots[slot].flux = ray.flux;
            photons.slots[slot].incoming = -ray.dir;
            photons.slots[slot].inst = hit.index;
            photons.slots[slot].normal = s.face;
            photons.slots[slot].uv = hit.uv;
            photons.slots[slot].triangle = hit.triangle;
            photons.slots[slot].events = i;
            photons.slots[slot].panel = ray.panel + 2u * opaque_count;
            atomicAdd(&photons.deposited, 1u);
            if opaque_count > 0u {
                atomicAdd(&photons.multi, 1u);
            }
            if i > 0u && opaque_count == 0u {
                if ray.panel == 0u {
                    atomicAdd(&photons.sky, 1u);
                }
                atomicAdd(&photons.specular, 1u);
                atomicMax(&photons.deepest, i);
                if merging() {
                    let key = bucket(photon_cell(s.p));
                    let prev = atomicExchange(&photons.slots[key].head, slot + 1u);
                    photons.slots[slot].next = prev;
                }
            }
            return;
        }
        if !delta_boundary(node, model) {
            return;
        }
        var branch: Scatter;
        let eye = -ray.dir;
        if model.x == 3. {
            atomicAdd(&photons.film, 1u);
            var residual: f32;
            branch = film_sample(s, eye, local_point(hit), optics[node], random(&rng), &residual);
            ray.flux *= branch.weight;
        } else {
            let eta = ratio_at(&media, node, s.entering);
            // Force independent light dimensions, even with a Halton camera.
            branch = scatter(s, model, eye, eta, &rng, SampleKey(slot, frame.start, 2u));
            if branch.transmitted {
                cross_interface(&media, node, s.entering);
            }
        }
        let outward = dot(branch.dir, s.face) > 0.;
        if outward {
            atomicAdd(&photons.reflections, 1u);
        } else {
            atomicAdd(&photons.transmissions, 1u);
        }
        let sign = select(-1., 1., outward);
        ray.origin = s.p + sign * (frame.radius * 0.000008) * s.face;
        ray.dir = normalize(branch.dir);
    }
}
