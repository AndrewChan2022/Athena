struct Particle {
    position_radius: vec4<f32>,
    velocity_lifetime: vec4<f32>,
}

struct Instance {
    transform: mat4x4<f32>,
    color: vec4<f32>,
    surface: vec4<f32>,
}

struct Params {
    origin: vec3<f32>,
    vertices: u32,
    color: vec4<f32>,
    surface: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> live: vec4<u32>;
@group(0) @binding(2) var<storage, read_write> instances: array<Instance>;
@group(0) @binding(3) var<storage, read_write> command: vec4<u32>;
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(128)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    let count = min(live.y, arrayLength(&instances));
    if (i == 0u) {
        command = vec4<u32>(params.vertices, count, 0u, 0u);
    }
    if (i >= count) {
        return;
    }
    let p = particles[i].position_radius;
    let r = p.w;
    let m = mat4x4<f32>(
        vec4<f32>(r, 0, 0, 0),
        vec4<f32>(0, r, 0, 0),
        vec4<f32>(0, 0, r, 0),
        vec4<f32>(p.xyz - params.origin, 1)
    );
    instances[i] = Instance(m, params.color, params.surface);
}
