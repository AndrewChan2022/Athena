struct Evaluation {
    // BSDF times the projected solid-angle factor.
    value: vec3f,
    diffuse: vec3f,
    pdf: f32,
}

struct Scatter {
    dir: vec3f,
    weight: vec3f,
    pdf: f32,
    transmitted: bool,
}

fn basis(n: vec3f) -> mat3x3f {
    let axis = select(vec3f(0, 0, 1), vec3f(1, 0, 0), abs(n.z) > 0.95);
    let t = normalize(cross(axis, n));
    return mat3x3f(t, cross(n, t), n);
}

fn disk(r: vec2f) -> vec2f {
    return sqrt(r.x) * vec2f(cos(TAU * r.y), sin(TAU * r.y));
}

fn smith(cosine: f32, a2: f32) -> f32 {
    return 2.0 * cosine / (cosine + sqrt(a2 + (1.0 - a2) * cosine * cosine));
}

fn fresnel(cos_i: f32, ratio: f32) -> f32 {
    if (ratio == 1.0) {
        return 0.0;
    }
    let sin2_t = ratio * ratio * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) {
        return 1.0;
    }
    let cos_t = sqrt(1.0 - sin2_t);
    let a = (ratio * cos_i - cos_t) / (ratio * cos_i + cos_t);
    let b = (cos_i - ratio * cos_t) / (cos_i + ratio * cos_t);
    return 0.5 * (a * a + b * b);
}

fn spec_probability(s: Surface, model: vec2f) -> f32 {
    if (model.x == 1.0) {
        return 0.0;
    }
    return mix(0.35, 1.0, s.metal);
}

fn evaluate(s: Surface, model: vec2f, v: vec3f, l: vec3f) -> Evaluation {
    let nl = dot(s.n, l);
    let nv = dot(s.n, v);
    if (nl <= 0.0 || nv <= 0.0 || dot(s.face, l) <= 0.0) {
        return Evaluation(vec3f(0.0), vec3f(0.0), 0.0);
    }
    if (model.x == 1.0) {
        return Evaluation(s.base * (nl / PI), s.base * (nl / PI), nl / PI);
    }
    if (model.x == 6.0) {
        return layer_evaluation(s, model.y, v, l);
    }
    let h = normalize(l + v);
    let nh = saturate(dot(s.n, h));
    let vh = saturate(dot(v, h));
    let a2 = pow(s.rough, 4.0);
    let denominator = (1.0 - nh * nh) + nh * nh * a2;
    let distribution = a2 / (PI * denominator * denominator);
    let geometry_v = smith(nv, a2);
    let pdf_spec = distribution * geometry_v / (4.0 * nv);
    let metal_f = mix(s.base, vec3f(1.0), pow(1.0 - vh, 5.0));
    let f = mix(vec3f(fresnel(vh, 1.0 / model.y)), metal_f, s.metal);
    let specular = f * pdf_spec * smith(nl, a2);
    let coat = (1.0 - fresnel(nv, 1.0 / model.y)) * (1.0 - fresnel(nl, 1.0 / model.y));
    let diffuse = (1.0 - s.metal) * coat * s.base * (nl / PI);
    let pdf = mix(nl / PI, pdf_spec, spec_probability(s, model));
    return Evaluation(diffuse + specular, diffuse, pdf);
}

// Isotropic GGX visible normals. Stretch into the hemisphere, sample the
// projected disk visible to the view, then undo the stretch.
fn visible_normal(v: vec3f, alpha: f32, u: vec2f) -> vec3f {
    let eye = normalize(vec3f(v.xy * alpha, v.z));
    let plane = dot(eye.xy, eye.xy);
    var t1 = vec3f(1.0, 0.0, 0.0);
    if (plane > 0.0) {
        t1 = vec3f(-eye.y, eye.x, 0.0) * inverseSqrt(plane);
    }
    let axes = mat3x3f(t1, cross(eye, t1), eye);
    var t = disk(u);
    let blend = 0.5 * (1.0 + eye.z);
    t.y = mix(sqrt(max(0.0, 1.0 - t.x * t.x)), t.y, blend);
    let h = axes * vec3f(t, sqrt(max(0.0, 1.0 - dot(t, t))));
    return normalize(vec3f(h.xy * alpha, max(h.z, 0.0)));
}

fn scatter(s: Surface, model: vec2f, v: vec3f, eta: f32, state: ptr<function, u32>, key: SampleKey) -> Scatter {
    let choice = lobe_choice(key, state);
    if (model.x == 2.0) {
        let f = fresnel(saturate(dot(s.n, v)), eta);
        if (choice < f) {
            var reflected = reflect(-v, s.n);
            if (dot(reflected, s.face) <= 0.0) {
                reflected = reflect(-v, s.face);
            }
            return Scatter(reflected, vec3f(1.0), 0.0, false);
        }
        var transmitted = refract(-v, s.n, eta);
        if (dot(transmitted, s.face) >= 0.0) {
            transmitted = refract(-v, s.face, eta);
            if (dot(transmitted, transmitted) < 0.5) {
                return Scatter(reflect(-v, s.face), vec3f(1.0), 0.0, false);
            }
        }
        return Scatter(transmitted, vec3f(eta * eta), 0.0, true);
    }
    let u = direction_pair(key, state);
    let axes = basis(s.n);
    var l = axes * vec3f(disk(u), sqrt(1.0 - u.x));
    if (model.x == 6.0) {
        l = layer_direction(s, v, choice, u);
    } else if (choice < spec_probability(s, model)) {
        let h = visible_normal(transpose(axes) * v, s.rough * s.rough, u);
        l = reflect(-v, axes * h);
    }
    let bsdf = evaluate(s, model, v, l);
    return Scatter(l, bsdf.value / max(bsdf.pdf, 1e-30), bsdf.pdf, false);
}
