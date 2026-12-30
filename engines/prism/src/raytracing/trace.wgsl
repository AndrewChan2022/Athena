struct Instance {
    rows: array<vec4f, 3>,
    color: vec3f,
    metallic: f32,
    first: u32,
    roughness: f32,
    unlit: u32,
    node: u32,
}

struct Vertex {
    position: vec3f,
    color: u32,
    normal: vec3f,
    pad: u32,
}

struct Hit {
    t: f32,
    index: u32,
    triangle: u32,
    uv: vec2f,
}

struct Surface {
    p: vec3f,
    face: vec3f,
    n: vec3f,
    base: vec3f,
    metal: f32,
    rough: f32,
    unlit: bool,
    entering: bool,
    tangent: vec3f,
    layer: vec4f,
}

@group(0) @binding(0) var world: acceleration_structure;
@group(0) @binding(1) var<uniform> frame: Frame;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> vertices: array<Vertex>;
@group(0) @binding(4) var output: texture_storage_2d<rgba8unorm, write>;

fn trace(o: vec3f, d: vec3f, limit: f32, flags: u32) -> Hit {
    return trace_range(o, d, 0.0, limit, flags);
}

fn trace_range(o: vec3f, d: vec3f, start: f32, limit: f32, flags: u32) -> Hit {
    var q: ray_query;
    rayQueryInitialize(&q, world, RayDesc(flags, 255u, start, limit, o, d));
    // All geometries are opaque triangles. No candidate intersections.
    rayQueryProceed(&q);
    let hit = rayQueryGetCommittedIntersection(&q);
    if (hit.kind == 0u) {
        return Hit(-1.0, 0u, 0u, vec2f(0.0));
    }
    return Hit(hit.t, hit.instance_custom_index, hit.primitive_index, hit.barycentrics);
}

fn transform_normal(m: Instance, n: vec3f) -> vec3f {
    return normalize(vec3f(dot(m.rows[0].xyz, n), dot(m.rows[1].xyz, n), dot(m.rows[2].xyz, n)));
}

fn linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn surface(h: Hit, o: vec3f, d: vec3f) -> Surface {
    let m = instances[h.index];
    let start = m.first + h.triangle * 3u;
    let a = vertices[start];
    let b = vertices[start + 1u];
    let c = vertices[start + 2u];
    let w = vec3f(1.0 - h.uv.x - h.uv.y, h.uv);
    let g = transform_normal(m, cross(b.position - a.position, c.position - a.position));
    let face = select(g, -g, dot(g, d) > 0.0);
    let interp = a.normal * w.x + b.normal * w.y + c.normal * w.z;
    var n = face;
    if (dot(interp, interp) > 1e-12) {
        let interpolated = transform_normal(m, interp);
        n = select(interpolated, -interpolated, dot(interpolated, face) < 0.0);
        if (dot(n, d) >= 0.0) {
            n = face;
        }
    }
    let color = unpack4x8unorm(a.color).rgb * w.x + unpack4x8unorm(b.color).rgb * w.y
        + unpack4x8unorm(c.color).rgb * w.z;
    return Surface(o + d * h.t, face, n, linear(m.color * color),
        saturate(m.metallic), clamp(m.roughness, 0.04, 1.0), m.unlit != 0u, dot(g, d) < 0.0, vec3f(0.0), vec4f(0.0));
}

fn unproject(uv: vec2f, depth: f32) -> vec3f {
    let p = frame.inverse * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), depth, 1.0);
    return p.xyz / p.w;
}

fn display(radiance: vec3f) -> vec3f {
    let x = max(radiance * frame.exposure, vec3f(0.0));
    let c = saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
    return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}
