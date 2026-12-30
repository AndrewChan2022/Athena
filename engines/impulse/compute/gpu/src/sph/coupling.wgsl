// Translating, frictionless spheres. The two projection stages use the
// current and predicted centers respectively, with velocity frozen per step.
struct Sphere {
    center: vec3f,
    radius: f32,
    velocity: vec3f,
    inverse_mass: f32,
}

@group(0) @binding(10) var<storage,read_write> spheres: array<Sphere>;
@group(0) @binding(11) var<storage,read_write> exchange: array<vec4f>;
@group(0) @binding(12) var<storage,read_write> partial: array<vec4f>;
@group(0) @binding(13) var<storage,read_write> trial_bodies: array<Sphere>;

fn predicted_center(body: Sphere) -> vec3f {
    return body.center+params.gravity_dt.w*body.velocity;
}

fn radial(d: vec3f) -> vec3f {
    let r = length(d);
    if r>1e-12 {
        return d/r;
    }
    return vec3f(0,0,1);
}

// Tangential components of the CPU ghost lattice cancel by symmetry.
// Evaluate its normal derivative and density in local coordinates.
fn ghost(p: vec3f, body: Sphere) -> vec4f {
    let center = select(body.center,predicted_center(body),params.stage.x==1u);
    let delta = p-center;
    let depth = max(length(delta)-body.radius,0.0);
    if depth>=2.0*params.cells_h.w {
        return vec4f(0);
    }
    var total = vec4f(0);
    let dx = params.lower_spacing.w;
    for (var k=0; k<50; k++) {
        let local = vec3f(f32(k%5-2),f32((k/5)%5-2),f32(k/25)+0.5)*dx;
        total += spline(local+vec3f(0,0,depth));
    }
    return vec4f(radial(delta)*total.z,total.w);
}

var<workgroup> sums: array<vec3f,256>;

fn reduce_impulse(lane: u32, value: vec3f) -> vec3f {
    sums[lane] = value;
    workgroupBarrier();
    for (var stride=128u; stride>0u; stride/=2u) {
        if lane<stride {
            sums[lane] += sums[lane+stride];
        }
        workgroupBarrier();
    }
    return sums[0];
}

@compute @workgroup_size(256)
fn reaction(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let groups = (arrayLength(&points)+255u)/256u;
    let body = group.x/groups;
    let i = group.x%groups*256u+lane;
    var change = vec3f(0);
    if i<draw[1] {
        let gradient = ghost(points[i].pos.xyz,spheres[body]).xyz;
        change = exchange[body*arrayLength(&points)+i].xyz+gradient*basis[i].applied;
    }
    let sum = reduce_impulse(lane,change);
    if lane==0u {
        partial[group.x] = vec4f(sum*params.material.w,0.0);
    }
}

@compute @workgroup_size(256)
fn integrate_bodies(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let id = group.x;
    let groups = arrayLength(&partial)/params.stage.z;
    var value = vec3f(0);
    for (var k=lane; k<groups; k+=256u) {
        value += partial[id*groups+k].xyz;
    }
    let impulse = reduce_impulse(lane,value);
    if lane!=0u {
        return;
    }
    var body = spheres[id];
    body.center = predicted_center(body);
    if body.inverse_mass>0.0 {
        body.velocity += impulse*body.inverse_mass+params.gravity_dt.xyz*params.gravity_dt.w;
    }
    let lo = params.lower_spacing.xyz+vec3f(body.radius);
    let hi = params.lower_spacing.xyz+params.cells_h.xyz*params.lower_spacing.w-vec3f(body.radius);
    if !all(abs(body.velocity)<vec3f(1e30)) || !all(body.center>=lo) || !all(body.center<=hi) {
        atomicOr(&control.invalid_solid,1u);
    }
    for (var j=0u; j<id; j++) {
        let other = spheres[j];
        if distance(body.center,predicted_center(other))<body.radius+other.radius {
            atomicOr(&control.invalid_solid,2u);
        }
    }
    trial_bodies[id] = body;
}

@compute @workgroup_size(256)
fn commit_bodies(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x<params.stage.z && accepted() {
        spheres[gid.x] = trial_bodies[gid.x];
    }
}
