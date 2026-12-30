struct Params {
    cells_h: vec4f,
    // Kernel scale, mass, rest spacing, sound speed
    material: vec4f,
    // Melting point, solid and liquid capacities, fusion heat
    melt: vec4f,
    // Specific enthalpy at boiling, vaporization heat, gas capacity, boiling point
    vapor: vec4f,
    // Liquid and gas volume ratios, conductivity, viscosity
    ratios: vec4f,
    // Cohesive stiffness, onset and failure strains, repulsive stiffness
    law: vec4f,
    // Horizon, fracture heating fraction, minimum heat capacity, dt
    step: vec4f,
    gravity: vec4f,
    // Directed bond slots per marker, post-mechanics flag
    config: vec4u,
}

struct Link {
    peer: u32,
    rest: f32,
    damage: f32,
    work: f32,
}

struct Row {
    target_h: f32,
    initial: f32,
    next_h: f32,
    pressure: f32,
    force_heat: vec4f,
    before_energy: vec4f,
    after_energy: vec4f,
    exchange: vec4f,
}

struct Status {
    failure: atomic<u32>,
    changed: atomic<u32>,
    done: atomic<u32>,
    broken: atomic<u32>,
    formed: atomic<u32>,
}

@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage,read> links: array<Link>;
@group(0) @binding(7) var<storage,read_write> phase: array<vec4f>;
@group(0) @binding(8) var<storage,read_write> rows: array<Row>;
@group(0) @binding(9) var<storage,read_write> status: Status;
@group(0) @binding(10) var<storage,read> heat: array<f32>;
@group(0) @binding(11) var<storage,read_write> next_links: array<Link>;
@group(0) @binding(12) var<storage,read_write> output_points: array<Marker>;

// Temperature, solid mass fraction, vapor mass fraction, specific volume ratio.
fn mixture(h: f32) -> vec4f {
    let m = params.melt;
    let v = params.vapor;
    let solid = clamp(1.0-h/m.w,0.0,1.0);
    let gas = clamp((h-v.x)/v.y,0.0,1.0);
    var t = m.x+min(h,0.0)/m.y+max(h-m.w,0.0)/m.z;
    if h>=v.x {
        t = v.w+max(0.0,h-v.x-v.y)/v.z;
    }
    let volume = solid+(1.0-solid-gas)*params.ratios.x+gas*params.ratios.y;
    if !(t>0.0 && t<1e30 && volume>0.0 && volume<1e30) {
        atomicOr(&status.failure,1u);
    }
    return vec4f(t,solid,gas,volume);
}

@compute @workgroup_size(256)
fn decode(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x<arrayLength(&points) {
        phase[gid.x] = mixture(points[gid.x].pos.w);
    }
}

fn equation(density: f32, gas: f32) -> vec2f {
    if density<=1.0 {
        return vec2f(0);
    }
    let r = density;
    let r6 = r*r*r*r*r*r;
    let x = pow(r,0.4);
    let liquid = vec2f((r6-1.0)/6.0+1.0/r-1.0,(r6*r-1.0)/(r*r))/7.0;
    let vapor = vec2f((x-1.0)/0.4+1.0/r-1.0,(x*r-1.0)/(r*r))/1.4;
    return max(vec2f(0),mix(liquid,vapor,gas)*params.material.w*params.material.w);
}

// Per-marker potential, pressure coefficient, conduction rate and capacity bound.
fn evaluate(i: u32, conduction: bool) -> vec4f {
    let own = phase[i];
    let p = points[i].pos.xyz;
    let count = params.config.x;
    var energy = 0.0;
    var flux = 0.0;
    var conductance = 0.0;
    for (var k=0u; k<count; k++) {
        let link = links[i*count+k];
        if link.peer==0u {
            break;
        }
        let j = link.peer-1u;
        let fraction = (1.0-link.damage)*own.y*phase[j].y;
        let extension = distance(p,points[j].pos.xyz)-link.rest;
        energy += 0.25*params.law.x*extension*extension*fraction;
        if conduction {
            let rate = params.ratios.z*fraction;
            flux += rate*(phase[j].x-own.x);
            conductance += rate;
        }
    }
    let center = bin_at(p);
    let self_density = own.w*params.material.x;
    var rho = self_density;
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var slot=span.x; slot<span.y; slot++) {
            let j = ids[slot];
            if j==i {
                continue;
            }
            let d = p-points[j].pos.xyz;
            let r = length(d);
            let solid = own.y*phase[j].y;
            let overlap = max(0.0,params.material.z-r);
            energy += 0.25*params.law.w*overlap*overlap*solid;
            rho += spline(d).w*(1.0-solid)*phase[j].w;
            if conduction && r<=params.step.x {
                let rate = params.ratios.z*(1.0-solid);
                flux += rate*(phase[j].x-own.x);
                conductance += rate;
            }
        }
    }
    let eos = equation(rho,own.z);
    energy += params.material.y*(eos.x-equation(self_density,own.z).x);
    if !conduction && params.config.y==0u && own.y<1.0 {
        let r = max(rho,1.0);
        let speed = length(points[i].vel.xyz)+params.material.w*sqrt(mix(pow(r,6.0),pow(r,0.4),own.z));
        if params.step.w*speed>0.25*params.cells_h.w {
            atomicOr(&status.failure,2u);
        }
    }
    return vec4f(energy,eos.y,flux,conductance);
}

@compute @workgroup_size(256)
fn prepare(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&points) {
        return;
    }
    let before = params.config.y==0u;
    let v = evaluate(i,before);
    if params.step.w*v.w>0.5*params.material.y*params.step.z {
        atomicOr(&status.failure,2u);
    }
    let input_heat = select(points[i].vel.w,heat[i]+params.step.w*v.z,before);
    let h = points[i].pos.w+input_heat/params.material.y;
    let kinetic = 0.5*params.material.y*dot(points[i].vel.xyz,points[i].vel.xyz);
    if before {
        rows[i].before_energy = vec4f(kinetic,v.x,points[i].pos.w,heat[i]);
        rows[i].exchange = vec4f(0);
    } else {
        let work = params.material.y*params.step.w*dot(params.gravity.xyz,points[i].vel.xyz);
        rows[i].after_energy = vec4f(kinetic,v.x,h,work);
    }
    rows[i].target_h = h;
    rows[i].next_h = h;
    rows[i].initial = v.x;
}

@compute @workgroup_size(256)
fn update_phase(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x<arrayLength(&rows) && atomicLoad(&status.done)==0u {
        phase[gid.x] = mixture(rows[gid.x].next_h);
    }
}

@compute @workgroup_size(256)
fn relax(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&points) || atomicLoad(&status.done)!=0u {
        return;
    }
    let v = evaluate(i,false);
    let h = rows[i].target_h-(v.x-rows[i].initial)/params.material.y;
    rows[i].pressure = v.y;
    if params.config.y==0u {
        rows[i].exchange.x = v.x-rows[i].initial;
    } else {
        rows[i].exchange.y = v.x-rows[i].initial;
        rows[i].after_energy.y = v.x;
        rows[i].after_energy.z = rows[i].next_h;
    }
    if !(abs(h)<1e30) {
        atomicOr(&status.failure,1u);
    }
    if abs(h-rows[i].next_h)>2e-6*(1.0+abs(h)) {
        rows[i].next_h = h;
        atomicStore(&status.changed,1u);
    }
}

@compute @workgroup_size(1)
fn check(@builtin(global_invocation_id) gid: vec3u) {
    if atomicExchange(&status.changed,0u)==0u {
        atomicStore(&status.done,1u);
    }
}

@compute @workgroup_size(1)
fn finish() {
    if atomicExchange(&status.done,0u)==0u {
        atomicOr(&status.failure,4u);
    }
}
