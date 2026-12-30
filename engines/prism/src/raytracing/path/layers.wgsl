// layer.xy = signed anisotropy, rotation. layer.zw = dielectric
// clearcoat coverage and perceptual roughness. Local X follows increasing U.
fn layer_frame(s: Surface) -> mat3x3f {
    var x = s.tangent - s.n * dot(s.n, s.tangent);
    if (dot(x, x) < 1e-10) {
        x = basis(s.n)[0];
    }
    let t = normalize(x);
    let axis = t * cos(s.layer.y) + cross(s.n, t) * sin(s.layer.y);
    return mat3x3f(axis, cross(s.n, axis), s.n);
}

fn layer_width(s: Surface) -> vec2f {
    let aspect = sqrt(1.0 - 0.9 * abs(s.layer.x));
    let a = s.rough * s.rough * vec2f(1.0 / aspect, aspect);
    return select(a, a.yx, s.layer.x < 0.0);
}

fn layer_mask(w: vec3f, width: vec2f) -> f32 {
    return 2.0 * w.z / (w.z + length(vec3f(w.xy * width, w.z)));
}

fn coat_probability(s: Surface, nv: f32) -> f32 {
    return s.layer.z * clamp(fresnel(nv, 1.0 / 1.5), 0.12, 0.85);
}

fn layer_evaluation(s: Surface, ior: f32, v: vec3f, l: vec3f) -> Evaluation {
    let local = transpose(layer_frame(s));
    let wo = local * v;
    let wi = local * l;
    let h = normalize(wo + wi);
    let width = layer_width(s);
    let scaled = vec3f(h.xy / width, h.z);
    let r2 = dot(scaled, scaled);
    let d = 1.0 / (PI * width.x * width.y * r2 * r2);
    let p = d * layer_mask(wo, width) / (4.0 * wo.z);
    let cosine = saturate(dot(h, wo));
    let metal = mix(s.base, vec3f(1.0), pow(1.0 - cosine, 5.0));
    let f = mix(vec3f(fresnel(cosine, 1.0 / ior)), metal, s.metal);
    let spec = p * layer_mask(wi, width) * f;
    let t = (1.0 - fresnel(wo.z, 1.0 / ior)) * (1.0 - fresnel(wi.z, 1.0 / ior));
    let diffuse = (wi.z / PI) * t * (1.0 - s.metal) * s.base;
    let density = mix(wi.z / PI, p, mix(0.35, 1.0, s.metal));

    let a2 = pow(s.layer.w, 4.0);
    let nh2 = saturate(h.z * h.z);
    let denom = (1.0 - nh2) + nh2 * a2;
    let coat_pdf = a2 * smith(wo.z, a2) / (4.0 * PI * wo.z * denom * denom);
    let clear = coat_pdf * smith(wi.z, a2) * fresnel(cosine, 1.0 / 1.5);
    let through = (1.0 - fresnel(wo.z, 1.0 / 1.5)) * (1.0 - fresnel(wi.z, 1.0 / 1.5));
    let atten = mix(1.0, through, s.layer.z);
    let pdf = mix(density, coat_pdf, coat_probability(s, wo.z));
    return Evaluation((spec + diffuse) * atten + s.layer.z * clear, diffuse * atten, pdf);
}

fn layer_direction(s: Surface, v: vec3f, choice: f32, u: vec2f) -> vec3f {
    let axes = layer_frame(s);
    let p = coat_probability(s, dot(s.n, v));
    var width = layer_width(s);
    if (choice < p) {
        width = vec2f(s.layer.w * s.layer.w);
    } else if (choice >= p + (1.0 - p) * mix(0.35, 1.0, s.metal)) {
        return axes * vec3f(disk(u), sqrt(1.0 - u.x));
    }
    let scale = vec3f(width, 1.0);
    let local = transpose(axes) * v;
    let stretched = visible_normal(local * scale, 1.0, u);
    let h = axes * normalize(stretched * scale);
    return reflect(-v, h);
}
