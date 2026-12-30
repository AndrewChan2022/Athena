// One uint texture contains node records, triangle-corner UVs, mip
// descriptors and pairs of linear half4 samples. Zero means no map.
@group(0) @binding(14) var atlas: texture_2d<u32>;

fn atlas_word(index: u32) -> vec4u {
    let width = textureDimensions(atlas).x;
    return textureLoad(atlas, vec2i(i32(index % width), i32(index / width)), 0);
}

fn atlas_pixel(base: u32, index: u32) -> vec3f {
    let word = atlas_word(base + index / 2u);
    let sample = select(word.xy, word.zw, (index & 1u) != 0u);
    return vec3f(unpack2x16float(sample.x), unpack2x16float(sample.y).x);
}

struct FilteredMap {
    rgb: vec3f,
    slope: vec2f,
}

fn bilinear_map(level: vec4u, uv: vec2f) -> FilteredMap {
    let size = level.yz;
    let p = fract(uv) * vec2f(size) - 0.5;
    let f = fract(p);
    let lo = vec2u(vec2i(floor(p)) + vec2i(size)) % size;
    let hi = (lo + 1u) % size;
    let a = atlas_pixel(level.x, lo.y * size.x + lo.x);
    let b = atlas_pixel(level.x, lo.y * size.x + hi.x);
    let c = atlas_pixel(level.x, hi.y * size.x + lo.x);
    let d = atlas_pixel(level.x, hi.y * size.x + hi.x);
    let top = mix(a, b, f.x);
    let bottom = mix(c, d, f.x);
    let du = mix(b.x - a.x, d.x - c.x, f.y);
    return FilteredMap(mix(top, bottom, f.y), vec2f(du, bottom.x - top.x) * vec2f(size));
}

fn trilinear(index: u32, uv: vec2f, lod: f32) -> FilteredMap {
    let level = index + u32(lod);
    let a = bilinear_map(atlas_word(level), uv);
    if (fract(lod) == 0.0) {
        return a;
    }
    let b = bilinear_map(atlas_word(level + 1u), uv);
    return FilteredMap(mix(a.rgb, b.rgb, fract(lod)), mix(a.slope, b.slope, fract(lod)));
}

// The eigenvectors of J J^T give the footprint axes in texel space.
// Filter the minor axis with the mip chain and integrate the major axis.
fn read_map(index: u32, uv: vec2f, footprint: vec3f) -> FilteredMap {
    let head = atlas_word(index);
    let size = vec2f(head.yz);
    let a = footprint.x * size.x * size.x;
    let b = footprint.y * size.y * size.y;
    let c = footprint.z * size.x * size.y;
    let disc = length(vec2f(a - b, 2.0 * c));
    let major = sqrt(max(0.0, 0.5 * (a + b + disc)));
    let minor = max(max(1.0, major * 0.125), sqrt(max(0.0, 0.5 * (a + b - disc))));
    let lod = min(log2(minor), f32(head.w - 1u));
    if (major <= minor * 1.25 || lod == f32(head.w - 1u)) {
        return trilinear(index, uv, lod);
    }
    let theta = 0.5 * atan2(2.0 * c, a - b);
    let span = vec2f(cos(theta), sin(theta)) * major / size;
    let taps = clamp(u32(ceil(major / minor)), 2u, 8u);
    var result: FilteredMap;
    for (var i = 0u; i < taps; i += 1u) {
        let offset = (f32(i) + 0.5) / f32(taps) - 0.5;
        let tap = trilinear(index, uv + span * offset, lod);
        result.rgb += tap.rgb;
        result.slope += tap.slope;
    }
    return FilteredMap(result.rgb / f32(taps), result.slope / f32(taps));
}

// Transform a local covector with the inverse transpose, then remove
// the component perpendicular to the transformed triangle.
fn map_gradient(m: Instance, face: vec3f, local: vec3f) -> vec3f {
    let g = vec3f(dot(m.rows[0].xyz, local), dot(m.rows[1].xyz, local), dot(m.rows[2].xyz, local));
    return g - face * dot(face, g);
}

fn mapped_hit(hit: Hit, o: vec3f, d: vec3f, cone: f32) -> Surface {
    var s = surface(hit, o, d);
    let m = instances[hit.index];
    if (m.node < arrayLength(&optics) && optics[m.node].model.x == 6.0) {
        s.layer = vec4f(optics[m.node].absorption.xy, optics[m.node].model.zw);
    }
    if (m.node >= frame.texture_nodes) {
        return s;
    }
    let info = atlas_word(m.node);
    if (info.x == 0u) {
        return s;
    }
    let base = info.x & 0x7fffffffu;
    let maps = atlas_word(base);
    let start = m.first + 3u * hit.triangle;
    var u: vec3f;
    var v: vec3f;
    if (base != info.x) {
        for (var i = 0u; i < 3u; i += 1u) {
            let tex = unpack2x16float(vertices[start + i].color);
            u[i] = tex.x;
            v[i] = tex.y;
        }
        s.base = linear(m.color);
    } else {
        let first = base + 1u + 2u * hit.triangle;
        u = bitcast<vec3f>(atlas_word(first).xyz);
        v = bitcast<vec3f>(atlas_word(first + 1u).xyz);
    }
    let bary = vec3f(1.0 - hit.uv.x - hit.uv.y, hit.uv);
    let uv = vec2f(dot(u, bary), dot(v, bary));
    let a = vertices[start].position;
    let ab = vertices[start + 1u].position - a;
    let ac = vertices[start + 2u].position - a;
    let area = cross(ab, ac);
    let dual = area / max(1e-30, dot(area, area));
    let gu = map_gradient(m, s.face, cross(dual, ab * (u.z - u.x) - ac * (u.y - u.x)));
    let gv = map_gradient(m, s.face, cross(dual, ab * (v.z - v.x) - ac * (v.y - v.x)));
    // Primary footprints use the camera plane, later bounces use the ray cone.
    let axis = frame.axis.xyz;
    let depth = select(1.0, max(0.0, 3.6 * frame.radius - dot(s.p, axis)), abs(frame.inverse[2].w) > 1e-6);
    let pixel = 2.0 * depth * length(frame.inverse[0].xyz) / f32(frame.width);
    let normal_step = s.face / min(-0.02, dot(s.face, d));
    let pu = gu - normal_step * dot(gu, d);
    let pv = gv - normal_step * dot(gv, d);
    let plane = select(axis, d, cone > 0.0);
    let diameter = select(pixel, cone, cone > 0.0);
    let dx = diameter * (pu - plane * dot(pu, plane));
    let dy = diameter * (pv - plane * dot(pv, plane));
    let width = vec3f(dot(dx, dx), dot(dy, dy), dot(dx, dy));
    if (maps.x != 0u) {
        s.base *= read_map(maps.x, uv, width).rgb;
    }
    if (maps.y != 0u) {
        s.rough = clamp(read_map(maps.y, uv, width).rgb.x, 0.04, 1.0);
    }
    if (maps.z != 0u) {
        s.metal = saturate(read_map(maps.z, uv, width).rgb.x);
    }
    var n = s.n;
    let tangent = cross(gv, s.n);
    let orientation = dot(tangent, gu);
    if (abs(orientation) > 1e-12) {
        s.tangent = normalize(tangent) * sign(orientation);
    }
    if (maps.w == 0u && info.z == 0u) {
        return s;
    }
    if (maps.w != 0u && abs(orientation) > 1e-12) {
        let t = normalize(tangent) * sign(orientation);
        let b = cross(s.n, t) * sign(orientation);
        let map = 2.0 * read_map(maps.w, uv, width).rgb - 1.0;
        n = t * map.x + b * map.y + s.n * map.z;
    }
    if (info.z != 0u) {
        let slope = read_map(info.z, uv, width).slope;
        let gradient = gu * slope.x + gv * slope.y;
        n -= bitcast<f32>(info.w) * (gradient - s.n * dot(s.n, gradient));
    }
    let magnitude = dot(n, n);
    if (magnitude > 1e-12 && magnitude < 1e30 && dot(n, s.face) > 0.0 && dot(n, d) < 0.0) {
        s.n = n * inverseSqrt(magnitude);
    }
    return s;
}

fn mapped_surface(hit: Hit, o: vec3f, d: vec3f) -> Surface {
    return mapped_hit(hit, o, d, 0.0);
}
