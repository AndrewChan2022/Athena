struct Frame {
    vp: mat4x4f,
    inverse_vp: mat4x4f,
    light_vp: mat4x4f,
    eye: vec4f,
    key: vec4f,
    size: vec4f,
    field: vec4f,
    settings: vec4f,
    background: vec4f,
    options: vec4f,
    ramp: array<vec4f, 6>,
    stroke: vec4f,
    ink: vec4f,
    line_detail: vec4f,
}

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var irradiance: texture_cube<f32>;
@group(0) @binding(2) var specular: texture_cube<f32>;
@group(0) @binding(3) var brdf: texture_2d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var shadow_sampler: sampler_comparison;

@group(1) @binding(0) var input0: texture_2d<f32>;
@group(1) @binding(1) var input1: texture_2d<f32>;
@group(1) @binding(2) var input2: texture_2d<f32>;
@group(1) @binding(3) var input3: texture_2d<f32>;
@group(1) @binding(4) var z_buffer: texture_depth_2d;
@group(1) @binding(5) var shadow_map: texture_depth_2d;

fn pixel(p: vec2i) -> vec2i {
    return clamp(p, vec2i(0), vec2i(frame.size.xy) - vec2i(1));
}

fn world(p: vec2i, z: f32) -> vec3f {
    let xy = (vec2f(p) + 0.5) * frame.size.zw * vec2f(2., -2.) + vec2f(-1., 1.);
    let pos = frame.inverse_vp * vec4f(xy, z, 1.);
    return pos.xyz / pos.w;
}

fn to_linear(x: vec3f) -> vec3f {
    return select(pow((x+0.055)/1.055, vec3f(2.4)), x/12.92, x <= vec3f(0.04045));
}

fn to_srgb(x: vec3f) -> vec3f {
    return select(1.055*pow(max(x,vec3f(0.)),vec3f(1./2.4))-0.055, 12.92*x, x <= vec3f(0.0031308));
}

@vertex
fn screen(@builtin(vertex_index) id: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((id << 1u) & 2u), f32(id & 2u));
    return vec4f(xy * 2. - 1., 0., 1.);
}
