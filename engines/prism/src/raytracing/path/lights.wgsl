struct LightSample {
    dir: vec3f,
    distance: f32,
    emission: vec3f,
    pdf: f32,
}

fn sources() -> u32 {
    return frame.panels + select(0u, 1u, frame.env_size.x > 0u);
}

// Filter only the radiance. Direct lighting, photon launches and misses
// all use the same per-cell density and the same interpolated values.
fn sky_level(dir: vec3f, size: vec2u, base: u32) -> vec3f {
    let uv = vec2f(fract(atan2(dir.y, dir.x) / TAU), acos(clamp(dir.z, -1., 1.)) / PI);
    let cell = uv * vec2f(size) - 0.5;
    let x = u32(i32(floor(cell.x)) + i32(size.x)) % size.x;
    let y = clamp(cell.y, 0., f32(size.y - 1u));
    let next = (x + 1u) % size.x;
    let a = base + u32(y) * size.x;
    let b = base + min(u32(y) + 1u, size.y - 1u) * size.x;
    let lo = mix(environment[a + x].rgb, environment[a + next].rgb, fract(cell.x));
    let hi = mix(environment[b + x].rgb, environment[b + next].rgb, fract(cell.x));
    return mix(lo, hi, fract(y));
}

fn env_texel(index: u32, dir: vec3f) -> LightSample {
    let cell = environment[index];
    let size = vec2f(frame.env_size);
    let y = f32(index / frame.env_size.x);
    let area = (TAU / size.x) * (cos(PI * y / size.y) - cos(PI * (y + 1.0) / size.y));
    var mass = cell.w;
    if (index > 0u) {
        mass -= environment[index - 1u].w;
    }
    let pdf = mass / (max(1e-20, area) * f32(sources()));
    if (frame.di.w & 1u) != 0u {
        return LightSample(dir, FAR, sky_level(dir, frame.env_size, 0u), pdf);
    }
    return LightSample(dir, FAR, cell.rgb, pdf);
}

fn background(dir: vec3f) -> LightSample {
    if (frame.env_size.x == 0u) {
        return LightSample(dir, FAR, vec3f(0.0), 0.0);
    }
    let phi = atan2(dir.y, dir.x) / TAU;
    let uv = vec2f(fract(phi), acos(clamp(dir.z, -1.0, 1.0)) / PI);
    let pixel = min(vec2u(uv * vec2f(frame.env_size)), frame.env_size - 1u);
    return env_texel(pixel.y * frame.env_size.x + pixel.x, dir);
}

fn sample_environment(r: f32, uv: vec2f) -> LightSample {
    var lo = 0u;
    var hi = frame.env_size.x * frame.env_size.y - 1u;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (environment[mid].w <= r) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    let size = vec2f(frame.env_size);
    let row = f32(lo / frame.env_size.x);
    let phi = TAU * (f32(lo % frame.env_size.x) + uv.x) / size.x;
    // Uniform solid angle inside the cell, including the polar rows.
    let z = mix(cos(PI * row / size.y), cos(PI * (row + 1.0) / size.y), uv.y);
    let xy = sqrt(max(0.0, 1.0 - z * z)) * vec2f(cos(phi), sin(phi));
    return env_texel(lo, vec3f(xy, z));
}

fn panel_sample(p: Panel, d: vec3f, distance: f32) -> LightSample {
    let cosine = -dot(d, normalize(cross(p.u.xyz, p.v.xyz)));
    if (cosine <= 0.0) {
        return LightSample(d, distance, vec3f(0.0), 0.0);
    }
    var pdf = distance * distance / (p.area * cosine * f32(sources()));
    if power_weighted_panels() {
        pdf *= p.emission.w * f32(frame.panels);
    }
    return LightSample(d, distance, p.emission.xyz, pdf);
}

fn sample_light(o: vec3f, rng: ptr<function, u32>) -> LightSample {
    let index = pick_source(random(rng));
    return sample_source(o, index, rng);
}

fn sample_source(o: vec3f, index: u32, rng: ptr<function, u32>) -> LightSample {
    let uv = pair(rng);
    if (index == frame.panels) {
        return sample_environment(random(rng), uv);
    }
    return sample_panel(o, index, uv);
}

fn surface_light(o: vec3f, rng: ptr<function, u32>, key: SampleKey) -> LightSample {
    if !use_halton(key) {
        return sample_light(o, rng);
    }
    let first = key.depth == 0u;
    let pick = halton(key, select(47u, 13u, first));
    let source = pick_source(pick);
    let uv = vec2f(halton(key, select(29u, 5u, first)), halton(key, select(31u, 19u, first)));
    if source == frame.panels {
        return sample_environment(halton(key, select(61u, 23u, first)), uv);
    }
    return sample_panel(o, source, uv);
}

// Project the window from the receiver onto the emitting plane. The
// resulting rectangle is in panel UV, including clipping to the light.
fn portal_bounds(p: Panel, o: vec3f) -> vec4f {
    let full = vec4f(0., 0., 1., 1.);
    if (frame.di.w & 16u) == 0u || frame.options != 0u || frame.transport.x != 0. {
        return full;
    }
    let opening = panels[arrayLength(&panels) - 1u];
    let n = normalize(cross(p.u.xyz, p.v.xyz));
    let receiver = dot(o - p.center, n);
    let separation = dot(opening.center - p.center, n);
    if separation <= 0. || receiver <= separation + 0.0001 {
        return full;
    }
    let u = p.u.xyz / dot(p.u.xyz, p.u.xyz);
    let v = p.v.xyz / dot(p.v.xyz, p.v.xyz);
    let extent = abs(vec2f(dot(opening.u.xyz, u), dot(opening.v.xyz, v)));
    if extent.x * extent.y * p.area < 0.99999 * opening.area {
        return full;
    }
    let scale = receiver / (receiver - separation);
    let relative = o - p.center + scale * (opening.center - o);
    let center = vec2f(dot(relative, u), dot(relative, v)) + 0.5;
    let radius = extent * (0.5 * scale);
    let bounds = saturate(vec4f(center - radius, center + radius));
    if any(bounds.zw - bounds.xy < vec2f(0.0001)) {
        return full;
    }
    return bounds;
}

// Retain uniform support for paths through a second opening. Use the
// mixture density for both the light and BSDF sides of MIS.
const PORTAL_SHARE: f32 = 0.9375;

fn portal_density(bounds: vec4f, uv: vec2f) -> f32 {
    let span = bounds.zw - bounds.xy;
    if all(span == vec2f(1.)) {
        return 1.;
    }
    let inside = all(uv >= bounds.xy) && all(uv <= bounds.zw);
    return (1. - PORTAL_SHARE) + select(0., PORTAL_SHARE / (span.x * span.y), inside);
}

fn portal_sample(bounds: vec4f, uv: vec2f) -> vec2f {
    if all(bounds.zw - bounds.xy == vec2f(1.)) {
        return uv;
    }
    if uv.x < PORTAL_SHARE {
        return mix(bounds.xy, bounds.zw, vec2f(uv.x / PORTAL_SHARE, uv.y));
    }
    return vec2f((uv.x - PORTAL_SHARE) / (1. - PORTAL_SHARE), uv.y);
}

fn sample_panel(o: vec3f, index: u32, uv: vec2f) -> LightSample {
    let p = panels[index];
    let bounds = portal_bounds(p, o);
    let point = portal_sample(bounds, uv);
    let delta = p.center + p.u.xyz * (point.x - 0.5) + p.v.xyz * (point.y - 0.5) - o;
    let distance = max(length(delta), 1e-12);
    var light = panel_sample(p, delta / distance, distance);
    light.pdf *= portal_density(bounds, point);
    return light;
}

// A rectangle also acts as visible geometry for camera, BSDF and visibility rays.
fn nearest_panel(o: vec3f, d: vec3f, limit: f32) -> LightSample {
    var result = LightSample(d, limit, vec3f(0.0), 0.0);
    for (var i = 0u; i < frame.panels; i += 1u) {
        let p = panels[i];
        let n = normalize(cross(p.u.xyz, p.v.xyz));
        let denom = dot(n, d);
        if (abs(denom) < 1e-8) {
            continue;
        }
        let t = dot(n, p.center - o) / denom;
        if (t <= 0.0 || t >= result.distance) {
            continue;
        }
        let delta = o + t * d - p.center;
        if (abs(dot(delta, p.u.xyz)) <= 0.5 * dot(p.u.xyz, p.u.xyz)
            && abs(dot(delta, p.v.xyz)) <= 0.5 * dot(p.v.xyz, p.v.xyz)) {
            result = panel_sample(p, d, t);
            if (frame.di.w & 16u) != 0u {
                let uv = vec2f(dot(delta, p.u.xyz) / dot(p.u.xyz, p.u.xyz),
                    dot(delta, p.v.xyz) / dot(p.v.xyz, p.v.xyz)) + 0.5;
                result.pdf *= portal_density(portal_bounds(p, o), uv);
            }
        }
    }
    return result;
}

fn power_weight(pdf: f32, other: f32) -> f32 {
    let ratio = other / max(pdf, 1e-30);
    return 1.0 / (1.0 + ratio * ratio);
}

fn panel_film_shadows() -> bool {
    return (frame.di.w & 8u) != 0u && frame.mis != 0u && frame.options == 0u
        && frame.transport.x == 0. && frame.grid_min.w == 0.;
}

// A spectral sheet refracts back into the incident medium with no net
// change of direction. Integrate its straight branch on the shadow ray.
// Alpha is one only for an unobstructed segment with no sheet crossings.
fn panel_visibility(o: vec3f, d: vec3f, limit: f32, current: u32) -> vec4f {
    var origin = o;
    var remaining = limit;
    var throughput = vec3f(1.);
    let epsilon = frame.radius * 0.000008;
    for (var i = 0u; i <= frame.bounces; i++) {
        let h = shadow_hit(origin, d, remaining, current, 0u);
        if h.t < 0. {
            return vec4f(throughput, select(0., 1., i == 0u));
        }
        let node = instances[h.index].node;
        if node >= arrayLength(&optics) {
            return vec4f(0.);
        }
        let film = optics[node];
        if film.model.x != 3. || film.model.z >= 0. {
            return vec4f(0.);
        }
        let mu = saturate(-dot(surface(h, origin, d).n, d));
        let nm = film_thickness(film, local_point(h));
        let rgb = spectral_reflectance(mu, film.model.y, nm, u32(film.absorption.z));
        throughput *= 1. - rgb;
        origin += d * (h.t + epsilon);
        remaining -= h.t + epsilon;
        if remaining <= 0. {
            return vec4f(throughput, 0.);
        }
    }
    return vec4f(0.);
}

fn ordinary_light(o: vec3f, rng: ptr<function, u32>, key: SampleKey) -> LightSample {
    let index = key.pixel;
    let ordinal = key.ordinal;
    let depth = key.depth;
    if !power_weighted_panels() && frame.use_pattern == 1u && frame.options == 0u && depth == 0u {
        // A small bright source can dominate a moving outline. Visit each
        // source once per group in a randomly rotated order, even across
        // shutter or accumulation batches. Keep the uniform selection PDF.
        let n = sources();
        var rotation_key = hash(index ^ hash(frame.seed) ^ hash(ordinal / n + 0xd1b54a35u));
        let rotation = min(u32(random(&rotation_key) * f32(n)), n - 1u);
        let source = (ordinal % n + rotation) % n;
        _ = random(rng);
        return sample_source(o, source, rng);
    }
    return surface_light(o, rng, key);
}

// Probe the actual chord through a closed object. Refuse to transmit
// across a foreign object, a missing exit or an intervening boundary.
fn diffusion_exit(s: Surface, hit: Hit, d: vec3f, limit: f32) -> vec4f {
    let cosine = -dot(s.n, d);
    if cosine <= 0. {
        return vec4f(0.);
    }
    let bias = frame.radius * 0.000008;
    let exit = trace(s.p - bias * s.face, d, limit, 0u);
    if exit.t <= 0. || exit.index != hit.index {
        return vec4f(0.);
    }
    let material = optics[instances[hit.index].node];
    let diffusion = exp(-material.absorption.xyz * exit.t);
    let weight = cosine * material.model.z / PI;
    return vec4f(weight * diffusion, exit.t + bias);
}

fn direct(s: Surface, model: vec2f, eye: vec3f, o: vec3f, sigma: vec3f, current: u32, rng: ptr<function, u32>, diffuse: ptr<function, vec3f>, key: SampleKey, hit: Hit, split: f32) -> vec3f {
    let index = key.pixel;
    let depth = key.depth;
    var light: LightSample;
    var scale = 1.0;
    if (frame.options == 1u && depth == 0u) {
        let chosen = reuse_light(index, hit, s, model, eye, o, rng);
        light = chosen.proposal.light;
        scale = chosen.scale;
        if chosen.proposal.object != NO_MESH {
            let mesh = resolve_mesh(chosen.proposal, o, sigma, sigma, vec3f(0.), vec2u(current), rng);
            let bsdf = evaluate(s, model, eye, mesh.dir);
            let density = continuation_pdf(o, model, mesh.dir, bsdf.pdf);
            let weighted = mesh.emission * (scale * power_weight(mesh.pdf, density) / mesh.pdf);
            *diffuse = bsdf.diffuse * weighted;
            return bsdf.value * weighted;
        }
    } else {
        light = ordinary_light(o, rng, key);
    }
    if light.distance < FAR {
        scale *= 1. - split;
    }
    if (light.pdf <= 0.0) {
        return vec3f(0.0);
    }
    if model.x == 7. && dot(s.face, light.dir) < 0. {
        let limit = light.distance * 0.99998;
        let chord = diffusion_exit(s, hit, light.dir, limit);
        if chord.w <= 0. || chord.w >= limit {
            return vec3f(0.);
        }
        let start = s.p - s.face * (frame.radius * 0.000008) + light.dir * chord.w;
        if nearest_panel(o, light.dir, limit).distance < limit
            || shadow_hit(start, light.dir, limit - chord.w, current, 4u).t >= 0. {
            return vec3f(0.);
        }
        let weight = scale * visibility(start, light.dir, limit - chord.w, rng) / light.pdf;
        *diffuse = chord.rgb * light.emission * transmittance(sigma, light.distance) * weight;
        return *diffuse;
    }
    let bsdf = evaluate(s, model, eye, light.dir);
    if (bsdf.pdf <= 0.0) {
        return vec3f(0.0);
    }
    let limit = light.distance * 0.99998;
    if (nearest_panel(o, light.dir, limit).distance < limit) {
        return vec3f(0.0);
    }
    var competing = continuation_pdf(o, model, light.dir, bsdf.pdf);
    if panel_film_shadows() && light.distance < FAR {
        let sheets = panel_visibility(o, light.dir, limit, current);
        light.emission *= sheets.rgb;
        competing *= sheets.a;
    } else if shadow_hit(o, light.dir, limit, current, 4u).t >= 0.0 {
        return vec3f(0.0);
    }
    let weight = scale * power_weight(light.pdf, competing) * visibility(o, light.dir, limit, rng);
    *diffuse = bsdf.diffuse * light.emission * transmittance(sigma, light.distance) * (weight / light.pdf);
    return bsdf.value * light.emission * transmittance(sigma, light.distance) * (weight / light.pdf);
}
