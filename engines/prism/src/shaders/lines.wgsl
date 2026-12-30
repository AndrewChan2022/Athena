// Every segment is shared by all instances of the same mesh.
struct Segment {
    a: vec4f,
    b: vec4f,
    first: vec4f,
    second: vec4f,
    adjacent_values: vec4f,
}
@group(2) @binding(0) var<storage, read> segments: array<Segment>;

struct EdgeInstance {
    @location(5) x: vec4f,
    @location(6) y: vec4f,
    @location(7) z: vec4f,
    @location(8) t: vec4f,
}

struct StrokeData {
    @builtin(position) pos: vec4f,
    @location(0) @interpolate(flat) ends: vec4f,
    @location(1) @interpolate(flat) depth: vec4f,
    @location(2) @interpolate(flat) slopes: vec4f,
    @location(3) @interpolate(flat) values: vec4f,
    @location(4) @interpolate(flat) strength: f32,
}

// The visible depth belongs to the pixel center, which may be off the segment.
// Transform the incident plane as a covector to predict its depth there.
fn depth_slope(n: vec3f, point: vec3f) -> vec2f {
    let plane = vec4f(n, -dot(n, point)) * frame.inverse_vp;
    if abs(plane.z) < 1e-8 {
        return vec2f(0.);
    }
    return plane.xy * vec2f(-2., 2.) * frame.size.zw / plane.z;
}

// Project a face altitude onto the screen normal to the edge. The derivative
// of the perspective divide is evaluated at the visible segment midpoint.
fn spacing(mid: vec4f, delta: vec4f, normal: vec2f) -> f32 {
    let ndc = (delta.xy - mid.xy * (delta.w / mid.w)) / mid.w;
    return abs(dot(ndc * vec2f(0.5, -0.5) * frame.size.xy, normal));
}

@vertex
fn expand_edge(v: EdgeInstance, @builtin(vertex_index) index: u32) -> StrokeData {
    var out: StrokeData;
    out.pos = vec4f(2., 2., 0., 1.);
    let s = segments[index / 6u];
    let m = mat4x4f(v.x, v.y, v.z, v.t);
    let a = (m * vec4f(s.a.xyz, 1.)).xyz;
    let b = (m * vec4f(s.b.xyz, 1.)).xyz;
    let normals = mat3x3f(cross(v.y.xyz,v.z.xyz),cross(v.z.xyz,v.x.xyz),cross(v.x.xyz,v.y.xyz));
    let first = normalize(normals * s.first.xyz);
    let second = normalize(normals * select(s.first.xyz, s.second.xyz, s.second.w > 0.));
    let eye = frame.eye.xyz - a * frame.eye.w;
    let silhouette = (dot(first, eye) > 0.) != (dot(second, eye) > 0.);
    let feature = s.second.w != 1. || dot(first, second) < frame.stroke.y || silhouette;
    if !select(feature, s.first.w > 0.5, frame.stroke.y > 1.) {
        return out;
    }

    let ca = frame.vp * vec4f(a, 1.);
    let cb = frame.vp * vec4f(b, 1.);
    if max(ca.z, cb.z) < 0. {
        return out;
    }
    // Clip the centerline at the near plane before dividing by W.
    var lo = 0.;
    var hi = 1.;
    if ca.z < 0. {
        lo = ca.z / (ca.z - cb.z);
    }
    if cb.z < 0. {
        hi = ca.z / (ca.z - cb.z);
    }
    let start = mix(ca, cb, lo);
    let end = mix(ca, cb, hi);
    let p = (start.xy / start.w * vec2f(0.5,-0.5) + 0.5) * frame.size.xy;
    let q = (end.xy / end.w * vec2f(0.5,-0.5) + 0.5) * frame.size.xy;
    let extent = length(q - p);
    if extent < 0.0001 {
        return out;
    }
    let tangent = (q - p) / extent;
    let normal = vec2f(-tangent.y, tangent.x);
    out.strength = 1.;
    let fade = frame.line_detail.x;
    let interior = s.second.w == 1. && !silhouette && dot(first, second) >= frame.line_detail.y;
    if fade > 0. && frame.stroke.y > 1. && interior {
        let along_local = normalize(s.b.xyz - s.a.xyz);
        let h1 = cross(s.first.xyz, along_local) * s.adjacent_values.z;
        let h2 = cross(s.second.xyz, along_local) * s.adjacent_values.w;
        let mid = (start + end) * 0.5;
        let d1 = spacing(mid, frame.vp * (m * vec4f(h1, 0.)), normal);
        let d2 = spacing(mid, frame.vp * (m * vec4f(h2, 0.)), normal);
        let pitch = (d1 + d2) * 0.5;
        out.strength = mix(0.18, 1., smoothstep(0.15 * fade, fade, pitch));
    }
    let corner = index % 6u;
    let along = select(-1., 1., corner == 1u || corner == 2u || corner == 4u);
    let side = select(-1., 1., corner == 2u || corner == 4u || corner == 5u);
    let pixel_pos = select(p, q, along > 0.) + (along * tangent + side * normal) * (frame.stroke.x + 1.);
    out.pos = vec4f(pixel_pos * frame.size.zw * vec2f(2., -2.) + vec2f(-1., 1.), 0., 1.);
    out.ends = vec4f(p, q);
    out.depth = vec4f(start.z / start.w, end.z / end.w, 1. / start.w, 1. / end.w);
    out.slopes = vec4f(depth_slope(first, a), depth_slope(second, a));
    let va = vec2f(s.a.w, s.adjacent_values.x);
    let vb = vec2f(s.b.w, s.adjacent_values.y);
    out.values = vec4f(mix(va, vb, lo), mix(va, vb, hi));
    return out;
}

// Integrate a unit box convolved with a 0.65 pixel box. The box partition
// preserves total coverage as a horizontal or vertical edge crosses pixel rows.
fn stroke_cdf(x: f32) -> f32 {
    let tail = max(0., 0.825 - abs(x));
    let area = tail * tail / 1.3;
    if abs(x) < 0.175 {
        return 0.5 + x;
    }
    return select(area, 1. - area, x > 0.);
}
fn filtered_strip(d: f32, radius: f32) -> f32 {
    return stroke_cdf(radius - d) - stroke_cdf(-radius - d);
}

@fragment
fn stroke(v: StrokeData) -> @location(0) vec4f {
    let p = v.pos.xy;
    let direction = v.ends.zw - v.ends.xy;
    let t = clamp(dot(p - v.ends.xy, direction) / dot(direction, direction), 0., 1.);
    let offset = p - (v.ends.xy + t * direction);
    let coverage = filtered_strip(length(offset), frame.stroke.x) * v.strength;
    let z = mix(v.depth.x, v.depth.y, t);
    if coverage <= 0. || z < 0. || z > 1. {
        discard;
    }
    if frame.settings.y == 2. {
        let w = t * v.depth.w / mix(v.depth.z, v.depth.w, t);
        let f = mix(v.values.xy, v.values.zw, w);
        if min(f.x, f.y) > frame.options.x {
            discard;
        }
    }
    let scene_z = textureLoad(z_buffer, vec2i(p), 0);
    let bias = frame.stroke.w;
    let slope = vec2f(dot(offset, v.slopes.xy), dot(offset, v.slopes.zw));
    let error = abs(vec2f(scene_z - z) - slope);
    let visible = z <= scene_z + bias || min(error.x, error.y) <= bias;
    if visible {
        return vec4f(coverage, 0., 0., 1.);
    }
    if frame.stroke.z == 0. {
        discard;
    }
    // Anchor dashes in screen space along the dominant axis across split edges.
    let axis = select(p.y, p.x, abs(direction.x) > abs(direction.y));
    let dash = 1. - smoothstep(2., 3., abs(fract(axis / (9. * frame.stroke.z)) - 0.5) * 9.);
    return vec4f(0., dash * coverage, 0., 1.);
}

@fragment
fn ink(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = vec2i(pos.xy);
    let c = textureLoad(input0, p, 0);
    let mask = textureLoad(input1, p, 0).rg;
    let alpha = frame.ink.a * max(mask.r, mask.g * 0.34);
    if alpha == 0. {
        return c;
    }
    return vec4f(to_srgb(mix(to_linear(c.rgb), to_linear(frame.ink.rgb), alpha)), c.a);
}
