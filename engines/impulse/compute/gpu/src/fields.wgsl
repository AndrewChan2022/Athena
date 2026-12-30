struct Particle {
    pos: vec4f,
    vel: vec4f,
}
@group(0) @binding(0) var<uniform> clock: vec4f;
@group(0) @binding(1) var<storage,read> old: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> next: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> drops: array<Particle>;

fn random(x: f32) -> f32 {
    return fract(sin(42.217*x+12.71)*4367.98);
}

fn spray(i: u32) {
    let k = f32(i);
    let dt = clock.y;
    let age = clock.x-clock.w-0.09-random(k)*0.23;
    var p = drops[i];
    if age >= 0.0 && age < dt {
        let a = k*2.399963;
        let dir = vec2f(cos(a),sin(a));
        let r = 0.38 + random(k+721.)*0.18;
        let lift = 1.55+2.78*random(k+211.);
        let root = vec2u(dir*r/0.03+96.);
        let crest = old[root.x+192u*root.y].x;
        p.pos = vec4f(dir*r,max(0.16,crest)+0.07*random(k+95.),0.011+0.041*pow(random(k+432.),3.));
        p.vel = vec4f(dir*(0.28+1.18*random(k+589.)),lift,1.);
    }
    if p.pos.w>0.0 {
        p.vel.z -= 9.81*dt;
        p.pos = vec4f(p.pos.xyz+p.vel.xyz*dt,p.pos.w);
        let column = vec2u(clamp(p.pos.xy/0.03+96.,vec2f(0.),vec2f(191.)));
        if p.vel.z<0. && p.pos.z < old[column.x+192u*column.y].x {
            p.pos.w = 0.0;
        }
    }
    drops[i] = p;
}

// Damped linearized shallow-water wave equation, 3 cm cells.
fn water(i: u32) {
    if i < 256u {
        spray(i);
    }
    let q = vec2u(i%192u,i/192u);
    if any(q==vec2u(0u)) || any(q==vec2u(191u)) {
        next[i] = vec4f(0.);
        return;
    }
    let xy = (vec2f(q)-95.5)*0.03;
    let r = length(xy);
    let angle = atan2(xy.y,xy.x);
    let h = old[i].x;
    let lap = old[i-1u].x+old[i+1u].x+old[i-192u].x+old[i+192u].x-4.*h;
    let t = clock.x-clock.w;
    let dt = clock.y;
    let edge = 1.-smoothstep(2.35,2.86,max(abs(xy.x),abs(xy.y)));
    var v = old[i].y + (1.12*1.12/(0.03*0.03))*lap*dt;
    if t>=0. && t<0.23 {
        let scallop = 0.57+0.34*cos(11.*angle)+0.22*sin(7.*angle)+0.09*cos(17.*angle);
        let d = (r-0.32-t*0.86-0.026*sin(9.*angle))/0.109;
        let pressure = 108.*exp(-d*d)*scallop-53.*exp(-r*r/0.064);
        v += pressure*dt*sin(3.14159265*t/0.23);
    }
    v *= 0.982*edge;
    next[i] = vec4f((h+v*dt)*edge,v,0.,0.);
}

@compute @workgroup_size(64)
fn step(@builtin(global_invocation_id) id: vec3u) {
    if clock.z<0.5 {
        water(id.x);
    } else {
        plume(id.x);
    }
}
