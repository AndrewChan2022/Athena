// Each dimension uses a different, deterministic rotation of a 2D sequence.
fn rotation(id: vec2u, salt: u32) -> vec2f {
    var h = (id.x * 1597334677u) ^ (id.y * 3812015801u) ^ salt;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h ^= h >> 16u;
    return vec2f(f32(h & 65535u), f32(h >> 16u)) / 65536.0;
}

fn local(n: vec3f, xy: vec2f, z: f32) -> vec3f {
    let axis = select(vec3f(0, 0, 1), vec3f(1, 0, 0), abs(n.z) > 0.95);
    let tangent = normalize(cross(axis, n));
    return tangent * xy.x + cross(n, tangent) * xy.y + n * z;
}

fn disk(u: vec2f) -> vec2f {
    let angle = 6.2831853 * u.y;
    return sqrt(u.x) * vec2f(cos(angle), sin(angle));
}

fn offset(s: Surface) -> vec3f {
    return s.p + s.face * (frame.radius * 0.000012);
}

fn accessibility(s: Surface, u: vec2f) -> f32 {
    let dir = local(s.n, disk(u), sqrt(1.0 - u.x));
    if (dot(dir, s.face) <= 0.0) {
        return 0.0;
    }
    let reach = frame.reach * frame.radius;
    let blocker = trace(offset(s), dir, reach, 0u);
    if (blocker.t < 0.0) {
        return 1.0;
    }
    return smoothstep(0.0, reach, blocker.t);
}

fn visibility(s: Surface, light: vec3f) -> f32 {
    if (dot(s.face, light) <= 0.0) {
        return 0.0;
    }
    // Terminate on the first opaque blocker.
    let h = trace(offset(s), light, 1e30, 4u);
    return select(0.0, 1.0, h.t < 0.0);
}

fn studio(d: vec3f) -> vec3f {
    let sky = mix(vec3f(0.025, 0.038, 0.07), vec3f(0.69, 0.82, 1.05), smoothstep(-0.4, 1.0, d.z));
    let panel = smoothstep(0.86, 0.94, dot(d, normalize(vec3f(-0.8, 0.0, 0.6))));
    let strip = smoothstep(0.96, 0.995, dot(d, normalize(vec3f(0.45, 0.8, 0.3))));
    // Long overhead softbox and a dark flag give polished surfaces a
    // continuous highlight as the camera moves across the studio.
    let across = dot(d, normalize(vec3f(0.82, -0.1, 0.56)));
    let overhead = smoothstep(0.3, 0.65, d.y) * smoothstep(0.1, 0.45, d.z);
    let window = 1.0 - smoothstep(0.018, 0.11, abs(across - 0.045));
    let flag = 1.0 - smoothstep(0.04, 0.14, abs(across + 0.12));
    let ceiling = sky * (1.0 - 0.86 * overhead * flag) + vec3f(1.55 * overhead * window);
    return ceiling + panel * vec3f(3.6, 3.2, 2.9) + strip * vec3f(5.0, 6.0, 7.0);
}

fn fresnel(s: Surface, cosine: f32) -> vec3f {
    let f0 = mix(vec3f(0.04), s.base, s.metal);
    return mix(f0, vec3f(1.0), pow(1.0 - saturate(cosine), 5.0));
}

fn shade(s: Surface, v: vec3f, l: vec3f, ao: f32, shadow: f32, reflection: vec3f) -> vec3f {
    if (s.unlit) {
        return s.base;
    }
    let nv = max(dot(s.n, v), 0.0001);
    let nl = saturate(dot(s.n, l));
    let h = (v + l) / max(length(v + l), 0.0001);
    let nh = saturate(dot(s.n, h));
    let f = fresnel(s, dot(h, v));
    let a2 = pow(s.rough, 4.0);
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let distribution = a2 / (denom * denom);
    let k = 0.5 * s.rough * s.rough;
    let mask = 0.25 / (mix(nl, 1.0, k) * mix(nv, 1.0, k));
    let diffuse = s.base * (1.0 - s.metal);
    let direct = ((1.0 - f) * diffuse + f * distribution * mask) * nl * shadow;
    let fill = mix(vec3f(0.09, 0.10, 0.13), vec3f(0.34, 0.4, 0.51), s.n.z * 0.5 + 0.5);
    let bounce = reflection * fresnel(s, nv) * (1.0 - 0.65 * s.rough);
    return direct * vec3f(1.32, 1.23, 1.12) + diffuse * fill * ao + bounce;
}

// Single glossy bounce. Secondary hits see the key and an analytic studio environment.
fn reflected(s: Surface, d: vec3f, light: vec3f, u: vec2f) -> vec3f {
    let mirror = reflect(d, s.n);
    let slope = s.rough * s.rough;
    let dir = normalize(local(mirror, disk(u) * slope, 1.0));
    if (dot(s.face, dir) <= 0.0) {
        return vec3f(0.0);
    }
    let start = offset(s);
    let h = trace(start, dir, 1e30, 0u);
    if (h.t < 0.0) {
        return studio(dir);
    }
    let other = surface(h, start, dir);
    var shadow = 1.0;
    if (frame.flags.y != 0u) {
        shadow = visibility(other, light);
    }
    return shade(other, -dir, light, 1.0, shadow, studio(reflect(dir, other.n)));
}

fn sample_scene(uv: vec2f, a: vec2f, b: vec2f, c: vec2f) -> vec3f {
    let o = unproject(uv, 0.0);
    let ray = unproject(uv, 1.0) - o;
    let d = normalize(ray);
    let h = trace(o, d, length(ray), 0u);
    if (h.t < 0.0) {
        return vec3f(-1.0);
    }
    let s = surface(h, o, d);
    if (frame.mode == 1u) {
        return s.n * 0.5 + 0.5;
    }
    if (frame.mode == 2u) {
        return vec3f(accessibility(s, a));
    }
    let light = normalize(local(frame.key, disk(b) * tan(frame.sun), 1.0));
    if (frame.mode == 3u) {
        return vec3f(visibility(s, light));
    }
    if (frame.mode == 4u) {
        return reflected(s, d, light, c);
    }
    var ao = 1.0;
    var shadow = 1.0;
    var reflection = studio(reflect(d, s.n));
    if (frame.flags.x != 0u) {
        ao = accessibility(s, a);
    }
    if (frame.flags.y != 0u) {
        shadow = visibility(s, light);
    }
    if (frame.flags.z != 0u) {
        reflection = reflected(s, d, light, c);
    }
    return shade(s, -d, light, ao, shadow, reflection);
}

@compute @workgroup_size(8, 8)
fn render(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(output);
    if (any(id.xy >= size)) {
        return;
    }
    let lens = rotation(id.xy, 0x7a2381afu);
    let ao = rotation(id.xy, 0x69bea70du);
    let sun = rotation(id.xy, 0xb6750d11u);
    let gloss = rotation(id.xy, 0x421fa81du);
    var sum = vec3f(0.0);
    var hits = 0u;
    for (var i = 0u; i < frame.samples; i += 1u) {
        let t = f32(i);
        let jitter = select(fract(lens + vec2f(0.75487767, 0.56984029) * t),
            vec2f(0.5), frame.samples == 1u);
        let uv = (vec2f(id.xy) + jitter) / vec2f(size);
        let radiance = sample_scene(uv, fract(ao + vec2f(0.618034, 0.414214) * t),
            fract(sun + vec2f(0.414214, 0.732051) * t), fract(gloss + vec2f(0.324718, 0.754878) * t));
        if (radiance.x >= 0.0) {
            sum += radiance;
            hits += 1u;
        }
    }
    var color = sum / f32(max(hits, 1u));
    if (frame.mode == 0u || frame.mode == 4u) {
        color = display(color);
    }
    let rgb = mix(frame.background, color, f32(hits) / f32(frame.samples));
    textureStore(output, id.xy, vec4f(rgb, 1.0));
}
