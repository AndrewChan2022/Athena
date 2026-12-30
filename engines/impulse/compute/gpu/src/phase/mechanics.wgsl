// Each lane owns one directed row. Both ends evaluate the same traction.
// A zero peer terminates the row, positive IDs are one-based.
fn store_link(i:u32,k:u32,b:Link) {
    if k>=params.config.x {
        atomicOr(&status.failure,8u);
        return;
    }
    next_links[i*params.config.x+k] = b;
}

@compute @workgroup_size(256)
fn forces(@builtin(global_invocation_id) gid:vec3u) {
    let i = gid.x;
    if i>=arrayLength(&points) {
        return;
    }
    let count = params.config.x;
    let p = points[i];
    let own = phase[i];
    let mass = params.material.y;
    var force = vec3f(0);
    var generated = 0.0;
    var fracture = 0.0;
    var stiffness = 0.0;
    var damping = 0.0;
    var used = 0u;
    for (var k=0u; k<count; k++) {
        var link = links[i*count+k];
        if link.peer==0u {
            break;
        }
        let j = link.peer-1u;
        let solid = own.y*phase[j].y;
        if solid==0.0 {
            continue;
        }
        if link.damage<1.0 {
            let delta = points[j].pos.xyz-p.pos.xyz;
            let r = length(delta);
            let extension = r-link.rest;
            let a = link.rest*params.law.y;
            let b = link.rest*params.law.z;
            if extension>a {
                let peak = min(extension,b);
                let d = select(b*(peak-a)/(peak*(b-a)),1.0,peak>=b);
                if d>link.damage {
                    let previous = a*b/(b-link.damage*(b-a));
                    let work = 0.5*solid*params.law.x*a*b*max(peak-previous,0.0)/(b-a);
                    fracture += 0.5*work;
                    link.work += work;
                    link.damage = d;
                    if d>=1.0 && i<j {
                        atomicAdd(&status.broken,1u);
                    }
                }
            }
            stiffness += solid*params.law.x;
            force += solid*(1.0-link.damage)*params.law.x*extension*delta/max(r,1e-12);
        }
        store_link(i,used,link);
        used++;
    }
    let center = bin_at(p.pos.xyz);
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var slot=span.x; slot<span.y; slot++) {
            let j = ids[slot];
            if j==i {
                continue;
            }
            let other = points[j];
            let delta = other.pos.xyz-p.pos.xyz;
            let r = length(delta);
            if r<=1e-12 {
                atomicOr(&status.failure,16u);
                continue;
            }
            let solid = own.y*phase[j].y;
            if solid>0.0 && r<=params.step.x && max(p.pos.w,other.pos.w)>=params.melt.w {
                store_link(i,used,Link(j+1u,r,0.0,0.0));
                used++;
                stiffness += solid*params.law.x;
                if i<j {
                    atomicAdd(&status.formed,1u);
                }
            }
            let normal = delta/r;
            if r<params.material.z {
                stiffness += solid*params.law.w;
                force -= normal*solid*params.law.w*(params.material.z-r);
            }
            if solid<1.0 {
                let s = spline(delta);
                let pressure = rows[i].pressure*phase[j].w+rows[j].pressure*own.w;
                let rate = 6.0*params.ratios.w*s.w/(params.cells_h.w*params.cells_h.w);
                let speed = dot(other.vel.xyz-p.vel.xyz,normal);
                force += mass*(1.0-solid)*(pressure*s.xyz+normal*rate*speed);
                damping += (1.0-solid)*rate;
                generated += 0.5*params.step.w*mass*(1.0-solid)*rate*speed*speed;
            }
        }
    }
    if used<count {
        store_link(i,used,Link(0u,0.0,0.0,0.0));
    }
    let dt = params.step.w;
    if dt*dt*stiffness>0.16*mass || dt*damping>0.4 {
        atomicOr(&status.failure,2u);
    }
    rows[i].exchange.z = fracture;
    rows[i].exchange.w = generated;
    rows[i].force_heat = vec4f(force,generated+params.step.y*fracture);
}

@compute @workgroup_size(256)
fn move_points(@builtin(global_invocation_id) gid:vec3u) {
    let i = gid.x;
    if i>=arrayLength(&points) {
        return;
    }
    let dt = params.step.w;
    let row = rows[i];
    let v = points[i].vel.xyz+dt*(params.gravity.xyz+row.force_heat.xyz/params.material.y);
    let x = points[i].pos.xyz+dt*v;
    let local = (x-bins.lower_pitch.xyz)/bins.lower_pitch.w;
    if !all(abs(v)<vec3f(1e30)) || !all(local>=vec3f(0)) || !all(local<vec3f(bins.dims.xyz)) {
        atomicOr(&status.failure,32u);
    }
    output_points[i] = Marker(vec4f(x,row.next_h),vec4f(v,row.force_heat.w));
}

@group(0) @binding(13) var<storage,read_write> committed: array<Link>;

@compute @workgroup_size(256)
fn commit_phase(@builtin(global_invocation_id) gid:vec3u) {
    let i = gid.x;
    if i>=arrayLength(&points) || atomicLoad(&status.failure)!=0u {
        return;
    }
    let count = params.config.x;
    var used = 0u;
    for (var k=0u; k<count; k++) {
        let b = links[i*count+k];
        if b.peer==0u {
            break;
        }
        if phase[i].y*phase[b.peer-1u].y>0.0 {
            committed[i*count+used] = b;
            used++;
        }
    }
    if used<count {
        committed[i*count+used] = Link(0u,0.0,0.0,0.0);
    }
    output_points[i] = Marker(vec4f(points[i].pos.xyz,rows[i].next_h),vec4f(points[i].vel.xyz,0.0));
}
