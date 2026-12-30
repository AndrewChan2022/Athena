struct Frame {
    inverse: mat4x4f,
    radius: f32,
    exposure: f32,
    start: u32,
    count: u32,
    seed: u32,
    bounces: u32,
    mis: u32,
    panels: u32,
    env_size: vec2u,
    meshes: u32,
    options: u32,
    lens: vec4f,
    focus: vec4f,
    grid_size: vec4u,
    grid_min: vec4f,
    grid_inverse: vec4f,
    grid_albedo: vec4f,
    axis: vec4f,
    adaptive: vec4f,
    width: u32,
    caustic_limit: f32,
    use_pattern: u32,
    texture_nodes: u32,
    targets: array<vec4f, 8>,
    current_clip: mat4x4f,
    previous_clip: mat4x4f,
    previous_axis: vec4f,
    di: vec4u,
    transport: vec4f,
    emission_bound: vec4f,
    launch_targets: array<vec4f, 8>,
}

struct Panel {
    center: vec3f,
    area: f32,
    u: vec4f,
    v: vec4f,
    emission: vec4f,
}

@group(0) @binding(5) var<storage, read_write> sums: array<vec4f>;
@group(0) @binding(6) var<storage, read> environment: array<vec4f>;
@group(0) @binding(7) var<storage, read> panels: array<Panel>;
struct Optics {
    model: vec4f,
    absorption: vec4f,
}

@group(0) @binding(8) var<storage, read> optics: array<Optics>;

const PI = 3.141592653589793;
const TAU = 6.283185307179586;
const FAR = 1e30;

fn hash(input: u32) -> u32 {
    var h = (input ^ (input >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    return h ^ (h >> 16u);
}

fn random(state: ptr<function, u32>) -> f32 {
    *state += 0x9e3779b9u;
    return (f32(hash(*state) >> 9u) + 0.5) * (1.0 / 8388608.0);
}

fn pair(state: ptr<function, u32>) -> vec2f {
    let x = random(state);
    return vec2f(x, random(state));
}
