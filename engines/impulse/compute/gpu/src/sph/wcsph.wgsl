struct Marker {
    pos: vec4f,
    vel: vec4f,
}

struct Params {
    lower_spacing: vec4f,
    cells_h: vec4f,
    gravity_dt: vec4f,
    material: vec4f,
}

@group(0) @binding(0) var<storage,read> points: array<Marker>;
@group(0) @binding(1) var<storage,read> draw: array<u32>;
@group(0) @binding(2) var<storage,read> keys: array<vec2u>;
@group(0) @binding(3) var<storage,read_write> coefficients: array<vec4f>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var<storage,read_write> next: array<Marker>;

fn lower_bound(key: u32) -> u32 {
    var lo = 0u;
    var hi = draw[1];
    while lo < hi {
        let mid = (hi+lo)/2u;
        if keys[mid].x < key {
            lo = mid+1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn neighbors(i: u32, forces: bool) -> vec4f {
    let p = points[i];
    let h = params.cells_h.w;
    let cell = vec3i(floor((p.pos.xyz-params.lower_spacing.xyz)/(2.0*h)));
    var result = vec4f(0.0);
    for (var k=0i; k<27i; k++) {
        let q = cell+vec3i(k%3,(k/3)%3,k/9)-vec3i(1);
        if any(q<vec3i(0)) || any(q>=vec3i(1024)) {
            continue;
        }
        let key = morton_key(vec3u(q));
        var slot = lower_bound(key);
        while slot < draw[1] {
            if keys[slot].x!=key {
                break;
            }
            let j = keys[slot].y;
            let s = spline(p.pos.xyz-points[j].pos.xyz);
            if forces {
                let drag = (points[j].vel.xyz-p.vel.xyz)*(params.material.z*6.0*s.w/(h*h));
                let pressure = s.xyz*(coefficients[i].w+coefficients[j].w);
                result += vec4f(drag-pressure,0.0);
            } else {
                result.w += s.w;
            }
            slot++;
        }
    }
    return result;
}

@compute @workgroup_size(256)
fn compute_density(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    let dx = params.lower_spacing.w;
    let local = points[i].pos.xyz-params.lower_spacing.xyz;
    let cell = vec3i(floor(local/dx));
    let extent = vec3i(params.cells_h.xyz);
    var wall = vec4f(0.0);
    if any(cell<vec3i(2)) || any(cell>=extent-vec3i(2)) {
        for (var k=0i; k<125i; k++) {
            let q = cell+vec3i(k%5,(k/5)%5,k/25)-vec3i(2);
            if any(q<vec3i(0)) || any(q>=extent) {
                wall += spline(local-(vec3f(q)+vec3f(0.5))*dx);
            }
        }
    }
    let rho = wall.w+neighbors(i,false).w;
    let c = params.material.y;
    let rho2 = rho*rho;
    let tait = c*c*max(0.0,rho2*rho2*rho2*rho-1.0)/(7.0*rho2);
    coefficients[i] = vec4f(wall.xyz,tait);
}

@compute @workgroup_size(256)
fn advance_liquid(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    let p = points[i];
    let dx = params.lower_spacing.w;
    let lo = params.lower_spacing.xyz+vec3f(0.5*dx);
    let hi = lo+(params.cells_h.xyz-vec3f(1.0))*dx;
    let dt = params.gravity_dt.w;
    let c = coefficients[i];
    let accel = params.gravity_dt.xyz+neighbors(i,true).xyz-c.xyz*c.w;
    var v = p.vel.xyz+dt*accel;
    let x = p.pos.xyz+dt*v;
    v = select(v,max(v,vec3f(0.0)),x<=lo);
    v = select(v,min(v,vec3f(0.0)),x>=hi);
    next[i] = Marker(vec4f(clamp(x,lo,hi),p.pos.w),vec4f(v,p.vel.w));
}
