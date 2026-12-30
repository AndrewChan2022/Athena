// Density of the escaping single-scatter lobe. eta = incident / outgoing.
// Both Fresnel branch selection and the Smith escape test are stochastic.
fn interface_pdf(s: Surface, v: vec3f, l: vec3f, eta: f32) -> f32 {
    let trans = dot(s.face, l) < 0.0;
    let nv = dot(s.n, v);
    let nl = dot(s.n, l);
    if (eta == 1.0 || nv <= 0.0 || select(nl, -nl, trans) <= 0.0) {
        return 0.0;
    }
    let sum = select(v + l, eta * v + l, trans);
    if (dot(sum, sum) < 1e-18) {
        return 0.0;
    }
    let h = normalize(sum) * select(-1.0, 1.0, dot(s.n, sum) > 0.0);
    let vh = dot(v, h);
    let lh = dot(l, h);
    if (vh <= 0.0 || select(lh, -lh, trans) <= 0.0) {
        return 0.0;
    }
    let a2 = pow(s.rough, 4.0);
    let n2 = saturate(dot(s.n, h) * dot(s.n, h));
    let d = (1.0 - n2) + n2 * a2;
    let projected = a2 * smith(nv, a2) * smith(abs(nl), a2) / (PI * d * d * nv);
    let f = fresnel(saturate(vh), eta);
    if (trans) {
        let denom = eta * vh + lh;
        return projected * (1.0 - f) * vh * abs(lh) / max(denom * denom, 1e-24);
    }
    return projected * 0.25 * f;
}

fn rough_interface(s: Surface, v: vec3f, eta: f32, state: ptr<function, u32>, key: SampleKey) -> Scatter {
    if (eta == 1.0) {
        return Scatter(-v, vec3f(1.0), 0.0, true);
    }
    let alpha = s.rough * s.rough;
    let axes = basis(s.n);
    let h = axes * visible_normal(transpose(axes) * v, alpha, direction_pair(key, state));
    let transmit = lobe_choice(key, state) >= fresnel(saturate(dot(h, v)), eta);
    var dir = reflect(-v, h);
    if (transmit) {
        dir = refract(-v, h, eta);
    }
    let side = select(1.0, -1.0, transmit);
    let cosine = side * dot(s.n, dir);
    if (cosine > 0.0 && side * dot(s.face, dir) > 0.0 && random(state) < smith(cosine, alpha * alpha)) {
        let pdf = interface_pdf(s, v, dir, eta);
        return Scatter(dir, vec3f(select(1.0, eta * eta, transmit)), pdf, transmit);
    }
    // Approximate unresolved multiple scattering by returning the masked
    // fraction to the incident hemisphere. Sample this residual only by
    // continuation, so it never competes with the single-scatter NEE term.
    let u = pair(state);
    let residual = basis(s.face) * vec3f(disk(u), sqrt(1.0 - u.x));
    return Scatter(residual, vec3f(1.0), 0.0, false);
}

fn connect_interface(s: Surface, eye: vec3f, eta: f32, light: LightSample) -> vec3f {
    if (light.pdf <= 0.0) {
        return vec3f(0.0);
    }
    let pdf = interface_pdf(s, eye, light.dir, eta);
    let factor = select(1.0, eta * eta, dot(s.face, light.dir) < 0.0);
    return light.emission * (factor * pdf * power_weight(light.pdf, pdf) / light.pdf);
}

// Sample the light on either side of a rough boundary. The opposite
// medium is queried on a copy and only the sampled path alters the stack.
fn direct_interface(s: Surface, eye: vec3f, eta: f32, incident: vec3f, opposite: vec3f,
                    owners: vec2u, rng: ptr<function, u32>, key: SampleKey) -> vec3f {
    let bias = frame.radius * 0.000008;
    var sum = vec3f(0.0);
    if (sources() > 0u) {
        var light = surface_light(s.p, rng, key);
        let crosses = dot(s.face, light.dir) < 0.0;
        let o = s.p + select(bias, -bias, crosses) * s.face;
        let limit = light.distance * 0.99998;
        if (light.pdf > 0.0 && nearest_panel(o, light.dir, limit).distance >= limit
            && shadow_hit(o, light.dir, limit, select(owners.x, owners.y, crosses), 4u).t < 0.0) {
            let sigma = select(incident, opposite, crosses);
            light.emission *= transmittance(sigma, light.distance) * visibility(o, light.dir, limit, rng);
            sum += connect_interface(s, eye, eta, light);
        }
    }
    if (frame.meshes != 0u) {
        let mesh = sample_mesh_boundary(s.p, incident, opposite, s.face * bias, owners, rng);
        sum += connect_interface(s, eye, eta, mesh);
    }
    return sum;
}
