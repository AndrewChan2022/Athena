// Uniform solid angle within each sphere cone. A width of zero means
// there is no usable direction from this receiver (including interior points).
fn guide_axis(o: vec3f, sphere: vec4f) -> vec4f {
    let delta = sphere.xyz - o;
    let d2 = dot(delta, delta);
    let r = sphere.w;
    if d2 <= r * r {
        return vec4f(0.);
    }
    let x = min(1., r * r / d2);
    let width = x / (1. + sqrt(1. - x));
    if width < 1e-6 {
        return vec4f(0.);
    }
    return vec4f(normalize(delta), width);
}

fn guide_probability(model: vec2f) -> f32 {
    return select(0.25, 0.5, model.x == 1.);
}

// Each cone is chosen in proportion to its solid angle. The mixture
// density therefore counts every covering cone, including overlaps.
// The same density competes with NEE and weights BSDF-hit emitters.
fn continuation_pdf(o: vec3f, model: vec2f, dir: vec3f, pdf: f32) -> f32 {
    if frame.targets[0].w <= 0. || model.x == 2. || model.x == 3. {
        return pdf;
    }
    var total = 0.;
    var covering = 0.;
    for (var i = 0u; i < 8u; i += 1u) {
        let sphere = frame.targets[i];
        if sphere.w <= 0. {
            break;
        }
        let axis = guide_axis(o, sphere);
        total += axis.w;
        if axis.w > 0. && dot(axis.xyz, dir) >= 1. - axis.w {
            covering += 1.;
        }
    }
    if total <= 0. {
        return pdf;
    }
    return mix(pdf, covering / (TAU * total), guide_probability(model));
}

fn choose_axis(o: vec3f, rng: ptr<function, u32>) -> vec4f {
    var chosen = vec4f(0.);
    var total = 0.;
    // Weighted reservoir selection avoids a per-ray array of cones.
    for (var i = 0u; i < 8u; i += 1u) {
        let sphere = frame.targets[i];
        if sphere.w <= 0. {
            break;
        }
        let axis = guide_axis(o, sphere);
        if axis.w > 0. {
            total += axis.w;
            if chosen.w == 0. {
                chosen = axis;
            } else if random(rng) * total < axis.w {
                chosen = axis;
            }
        }
    }
    return chosen;
}

fn guided_scatter(o: vec3f, s: Surface, model: vec2f, eye: vec3f, eta: f32,
                  rng: ptr<function, u32>, key: SampleKey) -> Scatter {
    var axis = vec4f(0.);
    if frame.targets[0].w > 0. && model.x != 2. && model.x != 3. {
        axis = choose_axis(o, rng);
    }
    if axis.w == 0. {
        return scatter(s, model, eye, eta, rng, key);
    }
    var dir: vec3f;
    if random(rng) < guide_probability(model) {
        let uv = direction_pair(key, rng);
        let z = 1. - uv.x * axis.w;
        let r = sqrt(max(0., 1. - z * z));
        dir = basis(axis.xyz) * vec3f(r * cos(TAU * uv.y), r * sin(TAU * uv.y), z);
    } else {
        dir = scatter(s, model, eye, eta, rng, key).dir;
    }
    let f = evaluate(s, model, eye, dir);
    let pdf = continuation_pdf(o, model, dir, f.pdf);
    return Scatter(dir, f.value / max(pdf, 1e-30), pdf, false);
}
