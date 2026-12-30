struct Params {
    lower_spacing: vec4f,
    cells_h: vec4f,
    gravity_dt: vec4f,
    material: vec4f,
    stage: vec4u,
}

struct Basis {
    wall_density: vec4f,
    denominator: f32,
    lambda: f32,
    change: f32,
    boundary_rate: f32,
    applied: f32,
}

struct Projection {
    initial: f32,
    residual: f32,
    iterations: u32,
    stop: u32,
}

struct Control {
    reports: array<Projection,2>,
    peak: atomic<u32>,
    invalid_solid: atomic<u32>,
}

@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage,read_write> basis: array<Basis>;
@group(0) @binding(7) var<storage,read_write> velocities: array<vec4f>;
@group(0) @binding(8) var<storage,read_write> control: Control;
@group(0) @binding(9) var<storage,read_write> result: array<Marker>;

fn walls(p: vec3f) -> vec4f {
    let dx = params.lower_spacing.w;
    let local = p-params.lower_spacing.xyz;
    let cell = vec3i(floor(local/dx));
    let extent = vec3i(params.cells_h.xyz);
    var wall = vec4f(0.0);
    if any(cell<vec3i(2)) || any(cell>=extent-vec3i(2)) {
        for (var k=0; k<125; k++) {
            let q = cell+vec3i(k%5,(k/5)%5,k/25)-vec3i(2);
            if any(q<vec3i(0)) || any(q>=extent) {
                wall += spline(local-(vec3f(q)+vec3f(0.5))*dx);
            }
        }
    }
    return wall;
}

@compute @workgroup_size(256)
fn rebuild(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    let p = points[i];
    var wall = walls(p.pos.xyz);
    var rate = 0.0;
    for (var b=0u; b<params.stage.z; b++) {
        let sample = ghost(p.pos.xyz,spheres[b]);
        wall += sample;
        rate += dot(spheres[b].velocity,sample.xyz);
    }
    let center = bin_at(p.pos.xyz);
    var gradient = wall.xyz;
    var rho = wall.w;
    var sum = 0.0;
    var drag = vec3f(0.0);
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var slot=span.x; slot<span.y; slot++) {
            let j = ids[slot];
            let s = spline(p.pos.xyz-points[j].pos.xyz);
            rho += s.w;
            gradient += s.xyz;
            sum += dot(s.xyz,s.xyz);
            drag += (points[j].vel.xyz-p.vel.xyz)*s.w;
        }
    }
    basis[i] = Basis(vec4f(wall.xyz,rho),sum+dot(gradient,gradient),0.0,0.0,rate,0.0);
    var v = p.vel.xyz;
    if params.stage.x == 0u {
        let h = params.cells_h.w;
        v += params.gravity_dt.w*(params.gravity_dt.xyz+drag*(6.0*params.material.y/(h*h)));
    }
    velocities[i] = vec4f(v,p.vel.w);
}

@compute @workgroup_size(256)
fn measure(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let stage = params.stage.x;
    if i>=draw[1] || control.reports[stage].stop!=0u {
        return;
    }
    let p = points[i].pos.xyz;
    let center = bin_at(p);
    let v = velocities[i].xyz;
    let row = basis[i];
    let local = (p-params.lower_spacing.xyz)/params.lower_spacing.w;
    if !all(local>=vec3f(0)) || !all(local<=params.cells_h.xyz) || !all(abs(v)<vec3f(1e30)) {
        atomicMax(&control.peak,0x7f800000u);
        return;
    }
    // The final measurement proposes another correction but does not apply it.
    basis[i].applied = row.lambda;
    var error = dot(v,row.wall_density.xyz)-row.boundary_rate;
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var slot=span.x; slot<span.y; slot++) {
            let j = ids[slot];
            let g = spline(p-points[j].pos.xyz).xyz;
            error += dot(v-velocities[j].xyz,g);
        }
    }
    if stage == 0u {
        error += (row.wall_density.w-1.0)/params.gravity_dt.w;
    } else if row.wall_density.w < 0.98 {
        error = 0.0;
    }
    if !(abs(error)<1e30) {
        atomicMax(&control.peak,0x7f800000u);
        return;
    }
    let scaled = abs(max(0.0,error)*params.gravity_dt.w);
    atomicMax(&control.peak,bitcast<u32>(scaled));
    if row.denominator>1e-12 {
        let multiplier = max(0.0,row.lambda+0.4*error/row.denominator);
        basis[i].change = multiplier-row.lambda;
        basis[i].lambda = multiplier;
    }
}

@compute @workgroup_size(256)
fn decide(@builtin(global_invocation_id) gid: vec3u) {
    let stage = params.stage.x;
    if gid.x!=0u || control.reports[stage].stop!=0u {
        return;
    }
    let peak = bitcast<f32>(atomicExchange(&control.peak,0u));
    var report = control.reports[stage];
    if report.iterations == 0u {
        report.initial = peak;
    }
    report.residual = peak;
    if !(peak < 1e30) {
        report.stop = 3u;
    } else if peak <= params.material.z {
        report.stop = 1u;
    } else if report.iterations == params.stage.y {
        report.stop = 2u;
    } else {
        report.iterations++;
    }
    control.reports[stage] = report;
}

@compute @workgroup_size(256)
fn correct(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] || control.reports[params.stage.x].stop!=0u {
        return;
    }
    let p = points[i].pos.xyz;
    let center = bin_at(p);
    let own = basis[i].change;
    var dv = basis[i].wall_density.xyz*own;
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var slot=span.x; slot<span.y; slot++) {
            let j = ids[slot];
            dv += spline(p-points[j].pos.xyz).xyz*(own+basis[j].change);
        }
    }
    velocities[i] -= vec4f(dv,0.0);
}

@compute @workgroup_size(256)
fn advect(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    let dx = params.lower_spacing.w;
    let lo = params.lower_spacing.xyz+vec3f(0.5*dx);
    let hi = lo+(params.cells_h.xyz-vec3f(1.0))*dx;
    var v = velocities[i].xyz;
    var x = points[i].pos.xyz+params.gravity_dt.w*v;
    for (var b=0u; b<params.stage.z; b++) {
        let body = spheres[b];
        let center = predicted_center(body);
        let delta = x-center;
        var impulse = ghost(points[i].pos.xyz,body).xyz*basis[i].applied;
        let support = body.radius+0.5*dx;
        if length(delta)<support {
            let n = radial(delta);
            let change = n*max(0.0,dot(n,body.velocity-v));
            x = center+support*n;
            v += change;
            impulse -= change;
        }
        exchange[b*arrayLength(&points)+i] = vec4f(impulse,0.0);
    }
    v = select(v,max(v,vec3f(0.0)),x<=lo);
    v = select(v,min(v,vec3f(0.0)),x>=hi);
    result[i] = Marker(vec4f(clamp(x,lo,hi),points[i].pos.w),vec4f(v,points[i].vel.w));
}

fn accepted() -> bool {
    return control.reports[0].stop==1u && control.reports[1].stop==1u && atomicLoad(&control.invalid_solid)==0u;
}

@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i<draw[1] && accepted() {
        result[i] = Marker(points[i].pos,velocities[i]);
    }
}
