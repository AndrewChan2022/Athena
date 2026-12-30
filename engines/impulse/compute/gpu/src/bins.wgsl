struct Marker {
    pos: vec4f,
    vel: vec4f,
}

struct Geometry {
    lower_pitch: vec4f,
    dims: vec4u,
}

@group(0) @binding(0) var<uniform> bins: Geometry;
@group(0) @binding(1) var<storage,read> draw: array<u32>;
@group(0) @binding(2) var<storage,read> points: array<Marker>;
@group(0) @binding(3) var<storage,read> offsets: array<u32>;
@group(0) @binding(4) var<storage,read> ids: array<u32>;

fn bin_at(x: vec3f) -> vec3i {
    let q = vec3i(floor((x-bins.lower_pitch.xyz)/bins.lower_pitch.w));
    return clamp(q,vec3i(0),vec3i(bins.dims.xyz)-vec3i(1));
}

fn linear_bin(q: vec3i) -> u32 {
    let p = vec3u(q);
    return p.x+bins.dims.x*(p.y+bins.dims.y*p.z);
}

// Nine contiguous runs of three x-adjacent bins cover a 3x3x3 support.
fn interval(center: vec3i, k: i32) -> vec2u {
    let q = center+vec3i(0,k%3-1,k/3-1);
    let size = vec3i(bins.dims.xyz);
    if any(q<vec3i(0)) || any(q>=size) {
        return vec2u(0u);
    }
    let first = linear_bin(vec3i(max(0,q.x-1),q.yz));
    let last = linear_bin(vec3i(min(size.x-1,q.x+1),q.yz));
    return vec2u(offsets[first],offsets[last+1u]);
}
