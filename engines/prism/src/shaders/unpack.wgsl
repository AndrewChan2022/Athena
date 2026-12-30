@group(0) @binding(0) var colors: texture_multisampled_2d<f32>;
@group(0) @binding(1) var depths: texture_depth_multisampled_2d;

@vertex
fn fullscreen(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4f(xy * 2. - 1., 0., 1.);
}

fn sample_number(p: vec2i) -> i32 {
    return (p.x & 1) + 2 * (p.y & 1);
}

@fragment
fn unpack_color(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = vec2i(pos.xy);
    return textureLoad(colors, p / 2, sample_number(p));
}

@fragment
fn unpack_depth(@builtin(position) pos: vec4f) -> @location(0) f32 {
    let p = vec2i(pos.xy);
    return textureLoad(depths, p / 2, sample_number(p));
}
