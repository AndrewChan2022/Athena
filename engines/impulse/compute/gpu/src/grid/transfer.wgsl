// Each grid lane gathers from a spatially binned neighborhood. No floating
// point atomics and no fixed upper bound on the number of contributors.
@group(0) @binding(10) var<storage,read_write> candidate: array<Marker>;
@group(0) @binding(11) var<storage,read_write> trial: array<History>;
@group(0) @binding(12) var<storage,read_write> coefficient: array<mat3x3f>;

fn weight(d: vec3f) -> vec3f {
    let t = max(vec3f(0.0),vec3f(1.5)-abs(d));
    return select(0.5*t*t,vec3f(0.75)-d*d,abs(d)<vec3f(0.5));
}

fn product(v: vec3f) -> f32 {
    return v.x*v.y*v.z;
}

fn invalid(x: vec3f) -> bool {
    return !all(abs(x)<vec3f(1e30));
}

fn floor_contact(v: vec3f, z: f32) -> vec3f {
    let limit = -max(z-sim.floor_data.x,0.0)/sim.gravity_dt.w;
    if sim.floor_data.z>0.0 && v.z<limit {
        let slip = max(length(v.xy),1e-30);
        return vec3f(v.xy*max(0.0,1.0-sim.floor_data.y*(limit-v.z)/slip),limit);
    }
    return v;
}

@compute @workgroup_size(256)
fn prepare(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    let h = spacing();
    let p = (points[i].pos.xyz-bins.lower_pitch.xyz)/h;
    if invalid(p) || !valid_cell(vec3i(floor(p))) {
        atomicOr(&status.failure,1u);
    }
    let c = history[i].affine;
    var a = c*h;
    if sim.mode >= rubber {
        if any(p<vec3f(0.5)) || any(p>vec3f(sim.cells)-vec3f(0.5)) {
            atomicOr(&status.failure,1u);
        }
        let rate = sqrt(dot(c[0],c[0])+dot(c[1],c[1])+dot(c[2],c[2]));
        let factor = hardening(i);
        let speed = sim.floor_data.w*sqrt(factor)+length(points[i].vel.xyz)+h*rate;
        if sim.gravity_dt.w*speed > 0.35*h {
            atomicOr(&status.failure,2u);
        }
        let f = unit+history[i].strain;
        var tau = sim.material.y*(f*transpose(f)-unit)+sim.material.z*log(determinant(f))*unit;
        if sim.mode>rubber {
            tau = plastic_stress(f,factor);
        }
        a -= (4.0*sim.gravity_dt.w/h)*(1.0-history[i].degradation)*tau;
    }
    coefficient[i] = a;
}

// First and zeroth moments of the spline. Fold raw face samples just
// outside the tank onto the nearest valid MAC face, as on the CPU.
fn face_moments(q: vec3i, d: vec3f, upper: vec3i) -> vec4f {
    let w = weight(d);
    let minus = select(vec3f(0),weight(d-vec3f(1)),q==vec3i(0));
    let plus = select(vec3f(0),weight(d+vec3f(1)),q==upper);
    let sum = w+minus+plus;
    let m = sum*d+plus-minus;
    return vec4f(m*sum.yzx*sum.zxy,product(sum));
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&nodes) {
        return;
    }
    let q = coord(i);
    let h = spacing();
    let world = bins.lower_pitch.xyz + vec3f(q)*h;
    let center = bin_at(world);
    var weights = vec3f(0);
    var momentum = vec3f(0);
    var occupied = false;
    var fraction = 0.;
    for (var k=0; k<9; k++) {
        let span = interval(center,k);
        for (var s=span.x; s<span.y; s++) {
            let j = ids[s];
            // Negative radius reserves a fixed liquid slot for a spray parcel.
            if sim.mode < rubber && points[j].pos.w < 0. {
                continue;
            }
            let p = (points[j].pos.xyz-bins.lower_pitch.xyz)/h;
            let d = vec3f(q)-p;
            let v = points[j].vel.xyz;
            if sim.mode >= rubber {
                let w = product(weight(d));
                momentum += w*(v+coefficient[j]*d);
                weights += vec3f(w);
            } else {
                occupied = occupied || (valid_cell(q) && all(vec3i(floor(p))==q));
                if sim.law.x > 0. {
                    // Fold support through tank walls so a level surface
                    // remains flat all the way to the contact line.
                    let upper = vec3i(sim.cells) - vec3i(1);
                    let moment = face_moments(q, d + vec3f(0.5), upper);
                    fraction += moment.w * sim.law.x;
                }
                for (var a=0u; a<3u; a++) {
                    let upper = vec3i(sim.cells)-vec3i(1)+axes[a];
                    if any(q>upper) {
                        continue;
                    }
                    let moment = face_moments(q,d+0.5*(vec3f(1)-vec3f(axes[a])),upper);
                    weights[a] += moment.w;
                    momentum[a] += moment.w*v[a];
                    if sim.mode == 2u {
                        momentum[a] += (coefficient[j]*moment.xyz)[a];
                    }
                }
            }
        }
    }
    let v = select(vec3f(0),momentum/max(weights,vec3f(1e-30)),weights>vec3f(0));
    var advanced = v+select(vec3f(0),sim.gravity_dt.xyz*sim.gravity_dt.w,weights>vec3f(0));
    if sim.mode >= rubber {
        if weights.x>0.0 {
            advanced = floor_contact(advanced,world.z);
            atomicAdd(&status.occupied_count,1u);
        }
        nodes[i] = vec4f(advanced,weights.x*sim.material.x);
    } else {
        let center_cell = world + 0.5 * h;
        let solid = distance(center_cell, sim.sphere.xyz) < sim.sphere.w;
        if occupied && !solid {
            atomicAdd(&status.occupied_count,1u);
        }
        // Negative occupancy denotes solid. Both sides of a shared face
        // must use the same cell-centre calculation for classification.
        previous[i] = vec4f(v, select(select(0., 1., occupied), -1., solid));
        if sim.sphere.w > 0. {
            for (var a = 0u; a < 3u; a++) {
                let lower = bins.lower_pitch.xyz + vec3f(q - axes[a]) * h + 0.5 * h;
                if solid || distance(lower, sim.sphere.xyz) < sim.sphere.w {
                    advanced[a] = sim.wall_velocity[a];
                }
            }
        }
        advanced = select(advanced,vec3f(0),q==vec3i(0));
        advanced = select(advanced,vec3f(0),q==vec3i(sim.cells));
        nodes[i] = vec4f(advanced, min(fraction, 1.));
    }
}

struct Sample {
    v: vec3f,
    delta: vec3f,
    c: mat3x3f,
}

fn sample_velocity(p: vec3f, full: bool) -> Sample {
    var value: Sample;
    let solid = sim.mode>=rubber;
    for (var a=0u; a<3u; a++) {
        let shift = select(0.5*(vec3f(1)-vec3f(axes[a])),vec3f(0),solid);
        let upper = select(vec3i(sim.cells)-vec3i(1)+axes[a],vec3i(sim.cells),solid);
        let base = vec3i(floor(p-shift-vec3f(0.5)));
        for (var k=0; k<27; k++) {
            let raw = base+vec3i(k%3,(k/3)%3,k/9);
            let d = vec3f(raw)+shift-p;
            let w = product(weight(d));
            let j = address(clamp(raw,vec3i(0),upper));
            let v = nodes[j][a];
            value.v[a] += w*v;
            if full {
                if sim.mode == 1u {
                    value.delta[a] += w*(v-previous[j][a]);
                }
                for (var col=0u; col<3u; col++) {
                    value.c[col][a] += d[col]*w*v*(4.0/spacing());
                }
            }
        }
    }
    return value;
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    let dt = sim.gravity_dt.w;
    let h = spacing();
    let origin = bins.lower_pitch.xyz;
    let p = points[i];
    if sim.mode < rubber && p.pos.w < 0. {
        candidate[i] = p;
        var cleared: History;
        trial[i] = cleared;
        return;
    }
    let local = (p.pos.xyz-origin)/h;
    let field = sample_velocity(local,true);
    var motion = field.v;
    var v = motion;
    var x = p.pos.xyz+dt*v;
    var state: History;
    if sim.mode >= rubber {
        state.affine = field.c;
        let f = (unit+dt*field.c)*(unit+history[i].strain);
        let j = determinant(f);
        if !(j>0.0 && j<1e30) {
            atomicOr(&status.failure,4u);
        }
        state.strain = f-unit;
        if sim.mode>rubber {
            state = plastic_return(f,volume(i),field.c);
        }
        if sim.damage.w>0.0 {
            state = degrade(state,history[i]);
        }
        if sim.floor_data.z>0.0 && x.z<sim.floor_data.x {
            x.z = sim.floor_data.x;
            v.z = max(v.z,0.0);
        }
        let next_cell = (x-origin)/h;
        if any(next_cell<vec3f(0.5)) || any(next_cell>vec3f(sim.cells)-vec3f(0.5)) {
            atomicOr(&status.failure,1u);
        }
    } else {
        let mid = clamp(local+0.5*dt/h*field.v,vec3f(0),vec3f(sim.cells));
        motion = sample_velocity(mid,false).v;
        x = p.pos.xyz+dt*motion;
        if sim.mode==1u {
            v = mix(v,p.vel.xyz+field.delta,sim.material.w);
        }
        if sim.mode==2u {
            state.affine = field.c;
        }
        if sim.sphere.w > 0. {
            let end = sim.sphere.xyz + 0.5 * dt * sim.wall_velocity.xyz;
            let delta = x - end;
            let r = length(delta);
            if r < sim.sphere.w {
                var n = vec3f(0., 0., 1.);
                if r > 1e-8 {
                    n = delta / r;
                }
                x = end + n * sim.sphere.w;
                v -= min(0., dot(v - sim.wall_velocity.xyz, n)) * n;
                motion = (x - p.pos.xyz) / dt;
            }
        }
        let low = origin+vec3f(0.01*h);
        let high = origin+(vec3f(sim.cells)-vec3f(0.01))*h;
        v = select(v,max(v,vec3f(0)),x<=low);
        v = select(v,min(v,vec3f(0)),x>=high);
        x = clamp(x,low,high);
    }
    if invalid(v) || invalid(x) {
        atomicOr(&status.failure,8u);
    }
    check_courant(length(motion)*dt/h);
    candidate[i] = Marker(vec4f(x,p.pos.w),vec4f(v,p.vel.w));
    trial[i] = state;
}

@group(0) @binding(13) var<storage,read_write> output_points: array<Marker>;

@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i<draw[1] && atomicLoad(&status.failure)==0u {
        var accepted = candidate[i];
        if sim.mode < rubber && sim.material.y > 0. {
            accepted.vel = vec4f(accepted.vel.xyz + coefficient[i][0], accepted.vel.w);
        }
        output_points[i] = accepted;
        history[i] = trial[i];
    }
}
