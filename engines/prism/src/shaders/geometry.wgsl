struct Vertex {
    @location(0) p: vec3f,
    @location(1) normal: vec3f,
    @location(2) edge: vec3f,
    @location(3) scalar: f32,
    @location(4) color: vec4f,
    @location(5) x: vec4f,
    @location(6) y: vec4f,
    @location(7) z: vec4f,
    @location(8) t: vec4f,
    @location(9) paint: vec4f,
    @location(10) material: vec4f,
}

struct Varying {
    @builtin(position) pos: vec4f,
    @location(0) n: vec3f,
    @location(1) @interpolate(linear) edge: vec3f,
    @location(2) value: f32,
    @location(3) paint: vec4f,
    @location(4) params: vec4f,
    @location(5) @interpolate(flat) instance: u32,
}

fn model(v: Vertex) -> mat4x4f {
    return mat4x4f(v.x,v.y,v.z,v.t);
}

@vertex
fn shadow(v: Vertex) -> @builtin(position) vec4f {
    return frame.light_vp * model(v) * vec4f(v.p,1.);
}

@vertex
fn surface(v: Vertex, @builtin(instance_index) instance: u32) -> Varying {
    let normal = mat3x3f(cross(v.y.xyz,v.z.xyz),cross(v.z.xyz,v.x.xyz),cross(v.x.xyz,v.y.xyz));
    return Varying(frame.vp*model(v)*vec4f(v.p,1.),normalize(normal*v.normal),v.edge,
        v.scalar,v.paint*v.color,v.material,instance);
}

fn mask(v: Varying) -> vec4f {
    let d = v.edge / max(fwidth(v.edge),vec3f(0.00001));
    let edge = 1.-smoothstep(max(0.,frame.settings.x-0.62),frame.settings.x+0.56,min(d.x,min(d.y,d.z)));
    return vec4f(v.params.y,select(0.,edge,frame.settings.x>0.),v.params.z,v.params.w);
}

struct GBuffer {
    @location(0) paint: vec4f,
    @location(1) normal: vec4f,
    @location(2) flags: vec4f,
}

fn gbuffer(v: Varying, front: bool) -> GBuffer {
    let n = normalize(select(-v.n,v.n,front));
    return GBuffer(v.paint,vec4f(n,v.params.x),mask(v));
}

@fragment
fn opaque(v: Varying, @builtin(front_facing) front: bool) -> GBuffer {
    return gbuffer(v, front);
}

struct GBufferIds {
    @location(0) paint: vec4f,
    @location(1) normal: vec4f,
    @location(2) flags: vec4f,
    @location(3) object: u32,
}

@fragment
fn opaque_ids(v: Varying, @builtin(front_facing) front: bool) -> GBufferIds {
    let g = gbuffer(v, front);
    return GBufferIds(g.paint, g.normal, g.flags, v.instance + 1u);
}

struct FieldOut {
    @location(0) color: vec4f,
    @location(1) flags: vec4f,
}

fn field_color(v: Varying) -> FieldOut {
    let flags = mask(v);
    if v.value > frame.options.x {
        discard;
    }
    let a=frame.field.x;
    let b=frame.field.y;
    var t=clamp((v.value-a)/(b-a),0.,1.);
    if frame.field.z>0. {
        t=clamp(log(max(a,v.value)/a)/log(b/a),0.,1.);
    }
    let bands=frame.field.w;
    if bands>1. {
        t=min(floor(t*bands),bands-1.)/(bands-1.);
    }
    let k=min(u32(t*5.),4u);
    var color=mix(frame.ramp[k].rgb,frame.ramp[k+1u].rgb,t*5.-f32(k));
    if frame.options.y>0. && v.value<=0. {
        color=vec3f(1.,0.,0.75);
    }
    return FieldOut(vec4f(color,1.),flags);
}

@fragment
fn scalar(v: Varying) -> FieldOut {
    return field_color(v);
}

struct FieldIds {
    @location(0) color: vec4f,
    @location(1) flags: vec4f,
    @location(2) object: u32,
}

@fragment
fn scalar_ids(v: Varying) -> FieldIds {
    let f = field_color(v);
    return FieldIds(f.color, f.flags, v.instance + 1u);
}

struct Accumulation {
    @location(0) weighted: vec4f,
    @location(1) reveal: f32,
}

@fragment
fn ghost(v: Varying) -> Accumulation {
    let rim=pow(1.-abs(dot(normalize(v.n),normalize(frame.eye.xyz))),3.);
    let alpha=min(0.99,v.paint.a*(0.58+1.25*rim));
    let w=clamp((alpha+0.01)*pow(1.05-v.pos.z,2.)*10.,0.05,5.);
    let tint=select(to_linear(v.paint.rgb),v.paint.rgb,frame.settings.y==2.);
    return Accumulation(vec4f(tint,1.)*alpha*w,alpha);
}
