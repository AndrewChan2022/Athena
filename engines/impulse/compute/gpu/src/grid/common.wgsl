struct Parameters {
    cells: vec3u,
    mode: u32,
    gravity_dt: vec4f,
    // Solid xyz stores mass, mu/density, lambda/density.
    // Liquid stores tension/density, strand damping rate, CFL limit, FLIP blend.
    material: vec4f,
    // elevation, friction, enabled, longitudinal wave speed
    floor_data: vec4f,
    // Liquid law.x stores marker rest volume in cell units, zero for binary curvature.
    law: vec4f,
    damage: vec4f,
    sphere: vec4f,
    // xyz is boundary velocity. The fourth lane stores the sheet depth limit.
    wall_velocity: vec4f,
}

struct History {
    affine: mat3x3f,
    // Zero-initialized storage represents F = I.
    strain: mat3x3f,
    // Zero is reserved for an untouched slot with Jp = 1.
    plastic_j: f32,
    peak_strain: f32,
    degradation: f32,
    released: f32,
}

struct Status {
    occupied_count: atomic<u32>,
    failure: atomic<u32>,
    before: atomic<u32>,
    after: atomic<u32>,
    courant: atomic<u32>,
    yielded: atomic<u32>,
    reaction: array<atomic<i32>, 3>,
    refined: atomic<u32>,
    fine_before: atomic<u32>,
    fine_after: atomic<u32>,
    deeper: array<atomic<u32>, 2>,
    capillary: array<atomic<u32>, 3>,
}

@group(0) @binding(5) var<uniform> sim: Parameters;
@group(0) @binding(6) var<storage,read_write> history: array<History>;
@group(0) @binding(7) var<storage,read_write> nodes: array<vec4f>;
@group(0) @binding(8) var<storage,read_write> previous: array<vec4f>;
@group(0) @binding(9) var<storage,read_write> status: Status;

const unit = mat3x3f(vec3f(1,0,0),vec3f(0,1,0),vec3f(0,0,1));
const axes = array<vec3i,3>(vec3i(1,0,0),vec3i(0,1,0),vec3i(0,0,1));
const rubber = 3u;
const snow = 4u;
const sand = 5u;

fn volume(i: u32) -> f32 {
    let jp = history[i].plastic_j;
    return select(jp,1.0,jp==0.0);
}

fn hardening(i: u32) -> f32 {
    if sim.mode==snow {
        return exp(clamp(sim.law.z*(1.0-volume(i)),-4.0,4.0));
    }
    return 1.0;
}

fn check_courant(value: f32) {
    atomicMax(&status.courant, bitcast<u32>(value));
    if sim.mode < rubber && sim.material.z > 0. && value > sim.material.z {
        atomicOr(&status.failure, 2u);
    }
}

fn spacing() -> f32 {
    return bins.lower_pitch.w*0.5;
}

fn address(p: vec3i) -> u32 {
    let size = sim.cells+vec3u(1);
    let q = vec3u(p);
    return q.x+size.x*(q.y+size.y*q.z);
}

fn coord(i: u32) -> vec3i {
    let size = sim.cells+vec3u(1);
    return vec3i(vec3u(i%size.x,(i/size.x)%size.y,i/(size.x*size.y)));
}

fn valid_cell(q: vec3i) -> bool {
    return all(q>=vec3i(0)) && all(q<vec3i(sim.cells));
}
