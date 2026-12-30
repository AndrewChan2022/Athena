// Center-sample depth and normals serve SSAO and engineering overlays.
// The ID attachment has integer semantics even at a mixed pixel.
@fragment
fn prepass(v: Varying, @builtin(front_facing) front: bool) -> FieldOut {
    let g = gbuffer(v, front);
    return FieldOut(g.normal, g.flags);
}

@fragment
fn prepass_ids(v: Varying, @builtin(front_facing) front: bool) -> FieldIds {
    let g = gbuffer(v, front);
    return FieldIds(g.normal, g.flags, v.instance + 1u);
}

// Ordinary pixel-frequency shading. The rasterizer handles coverage per sample.
@fragment
fn forward(v: Varying, @builtin(front_facing) front: bool) -> @location(0) vec4f {
    let g = gbuffer(v, front);
    let lit = shade_surface(vec2i(v.pos.xy), v.pos.z, g.paint.rgb, g.normal, g.flags);
    return vec4f(lit.rgb, 1. + g.flags.a);
}

@group(1) @binding(6) var ms_source: texture_multisampled_2d<f32>;
@group(1) @binding(7) var ms_normals: texture_multisampled_2d<f32>;
@group(1) @binding(8) var ms_params: texture_multisampled_2d<f32>;
@group(1) @binding(9) var ms_z: texture_depth_multisampled_2d;
@group(1) @binding(10) var ms_weights: texture_multisampled_2d<f32>;
@group(1) @binding(11) var ms_transmission: texture_multisampled_2d<f32>;

// Use one consistent hardware sample for the entire AO kernel. Lighting still
// sees the four original depths. No second geometry traversal is required.
@fragment
fn ms_occlusion(@builtin(position) pos: vec4f) -> @location(0) f32 {
    let p = vec2i(pos.xy);
    let z = textureLoad(ms_z, p, 0);
    if z >= 1. {
        return 1.;
    }
    let n = textureLoad(ms_normals, p, 0).xyz;
    let center = world(p, z);
    let radius = frame.key.w * 0.135;
    let px = length(world(p + vec2i(1, 0), z) - center);
    let extent = clamp(radius / px, 3., 80.);
    var sum = 0.;
    for (var i = 0; i < 20; i += 1) {
        let q = pixel(p + ao_offset(i, extent));
        sum += ao_weight(n, world(q, textureLoad(ms_z, q, 0)) - center, radius);
    }
    return clamp(1. - sum * 0.137, 0.32, 1.);
}

// Alpha tags background (0), lit (1), and unlit (2). Resolve display-linear
// light after transparency and tone mapping, just like the SSAA reference.
fn sample_light(p: vec2i, sample: i32, value: vec4f) -> vec3f {
    var c = value.rgb;
    if value.a == 0. {
        if frame.options.z == 0. {
            let uv = (vec2f(p) + 0.5) * frame.size.zw - 0.5;
            return to_linear(frame.background.rgb + 0.045 - 0.13 * dot(uv, uv));
        }
        c = to_linear(frame.background.rgb);
    }
    if frame.options.z > 0. {
        let sum = textureLoad(ms_weights, p, sample);
        let transmittance = textureLoad(ms_transmission, p, sample).r;
        c = mix(sum.rgb / max(sum.a, 0.00001), c, transmittance);
    }
    if frame.settings.y != 0. {
        return to_linear(clamp(c, vec3f(0.), vec3f(1.)));
    }
    if value.a == 1. {
        return tonemap(c * frame.background.a);
    }
    return clamp(c, vec3f(0.), vec3f(1.));
}

fn present_ms(p: vec2i, light: vec3f) -> vec4f {
    var flags = vec4f(0.);
    if frame.settings.x > 0. || frame.options.w > 0. {
        flags = textureLoad(input2, p, 0);
    }
    return decorate(p, to_srgb(light), flags);
}

@fragment
fn forward_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = vec2i(pos.xy);
    let a = textureLoad(ms_source, p, 0);
    let b = textureLoad(ms_source, p, 1);
    let c = textureLoad(ms_source, p, 2);
    let d = textureLoad(ms_source, p, 3);
    // Even with identical opaque color, a translucent surface can cover a
    // different subset of the samples. Only share the work on opaque frames.
    let first = sample_light(p, 0, a);
    if frame.options.z == 0. && all(a == b) && all(a == c) && all(a == d) {
        return present_ms(p, first);
    }
    let sum = first + sample_light(p, 1, b) + sample_light(p, 2, c) + sample_light(p, 3, d);
    return present_ms(p, 0.25 * sum);
}

struct MaterialSample {
    paint: vec4f,
    normal: vec4f,
    flags: vec4f,
    depth: f32,
}

fn read_material(p: vec2i, i: i32) -> MaterialSample {
    return MaterialSample(textureLoad(ms_source, p, i), textureLoad(ms_normals, p, i),
        textureLoad(ms_params, p, i), textureLoad(ms_z, p, i));
}

fn light_material(p: vec2i, g: MaterialSample) -> vec4f {
    if g.depth >= 1. {
        return vec4f(0.);
    }
    let lit = shade_surface(p, g.depth, g.paint.rgb, g.normal, g.flags);
    return vec4f(lit.rgb, 1. + g.flags.a);
}

fn same_surface(a: MaterialSample, b: MaterialSample) -> bool {
    return (a.depth < 1.) == (b.depth < 1.) && abs(a.depth - b.depth) < 0.0005
        && all(a.paint == b.paint) && all(a.flags == b.flags) && all(a.normal == b.normal);
}

fn deferred_resolve(p: vec2i, selective: bool) -> vec4f {
    var materials: array<MaterialSample, 4>;
    materials[0] = read_material(p, 0);
    var share = selective;
    for (var i = 1; i < 4; i += 1) {
        materials[i] = read_material(p, i);
        share = share && same_surface(materials[0], materials[i]);
    }
    let first = light_material(p, materials[0]);
    if share && frame.options.z == 0. {
        return present_ms(p, sample_light(p, 0, first));
    }
    var sum = sample_light(p, 0, first);
    for (var i = 1; i < 4; i += 1) {
        var lit = first;
        if !share {
            lit = light_material(p, materials[i]);
        }
        sum += sample_light(p, i, lit);
    }
    return present_ms(p, 0.25 * sum);
}

@fragment
fn full_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return deferred_resolve(vec2i(pos.xy), false);
}

@fragment
fn selective_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    return deferred_resolve(vec2i(pos.xy), true);
}
