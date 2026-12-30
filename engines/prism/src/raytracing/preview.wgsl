struct Frame {
    inverse: mat4x4f,
    key: vec3f,
    radius: f32,
    background: vec3f,
    exposure: f32,
    reach: f32,
    sun: f32,
    samples: u32,
    mode: u32,
    flags: vec4u,
}
