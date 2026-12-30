struct Frame {
    eye: vec4f,
    focus: vec4f,
    config: vec4f,
    sampling: vec4f,
    key: vec4f,
    floor: vec4f,
}
struct Node {
    lo: vec4f,
    hi: vec4f,
    a: vec4f,
    b: vec4f,
    c: vec4f,
    paint: vec4f,
}
struct Hit {
    t: f32,
    n: vec3f,
    paint: vec4f,
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage,read> tree: array<Node>;
@group(0) @binding(2) var<storage,read> field: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> history: array<vec4f>;
@group(0) @binding(4) var output: texture_storage_2d<rgba8unorm,write>;
const EPS = 0.0004;
const FAR = 60.0;

fn bounds(o: vec3f, inv: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
    let a = (lo-o)*inv;
    let b = (hi-o)*inv;
    let t0 = min(a,b);
    let t1 = max(a,b);
    return vec2f(max(max(t0.x,t0.y),t0.z),min(min(t1.x,t1.y),t1.z));
}

fn frustum(ray: vec3f, dir: vec3f, shape: Node, initial: Hit) -> Hit {
    var result = initial;
    let span = shape.b.xyz-shape.a.xyz;
    let h = length(span);
    let axis = span/h;
    let z = dot(ray,axis);
    let dz = dot(dir,axis);
    let u = ray-axis*z;
    let v = dir-axis*dz;
    let k = (shape.b.w-shape.a.w)/h;
    let r = shape.a.w+k*z;
    let a = dot(v,v)-k*k*dz*dz;
    let b = dot(u,v)-r*k*dz;
    let c = dot(u,u)-r*r;
    let det = b*b-a*c;
    if det>0. && abs(a)>0.0000001 {
        let root = sqrt(det);
        for (var i=0; i<2; i+=1) {
            let t = (-b+select(-root,root,i==1))/a;
            let y = z+t*dz;
            if y>=0. && y<=h && t>EPS && t<result.t {
                result = Hit(t,normalize(u+t*v-axis*k*(shape.a.w+k*y)),shape.paint);
            }
        }
    }
    if abs(dz)>0.000001 {
        for (var i=0; i<2; i+=1) {
            let t = (select(0.,h,i==1)-z)/dz;
            let cap = select(shape.a.w,shape.b.w,i==1);
            let radial = u+v*t;
            if t>EPS && t<result.t && dot(radial,radial)<cap*cap {
                result = Hit(t,select(-axis,axis,i==1),shape.paint);
            }
        }
    }
    return result;
}

fn trace(origin: vec3f, dir: vec3f, shadow: bool) -> Hit {
    var hit = Hit(FAR,vec3f(0.,0.,1.),vec4f(0.));
    let inv = 1./dir;
    var index = 0u;
    while index<u32(frame.config.z) {
        let node = tree[index];
        let range = bounds(origin,inv,node.lo.xyz,node.hi.xyz);
        if max(EPS,range.x)>min(range.y,hit.t) {
            index = u32(node.lo.w);
            continue;
        }
        index += 1u;
        let kind = u32(node.hi.w);
        if kind==0u || (shadow && node.paint.w>=4. && node.paint.w!=5.) {
            continue;
        }
        let rel = origin-node.a.xyz;
        if kind==1u {
            let u = rel/node.b.xyz;
            let v = dir/node.b.xyz;
            let a = dot(v,v);
            let b = dot(u,v);
            let disc = b*b-a*(dot(u,u)-1.);
            if disc>0. {
                let t = (-b-sqrt(disc))/a;
                if t>EPS && t<hit.t {
                    hit = Hit(t,normalize((u+t*v)/node.b.xyz),node.paint);
                }
            }
        } else if kind==2u {
            hit = frustum(rel,dir,node,hit);
        } else {
            let p = cross(dir,node.c.xyz);
            let d = 1./dot(node.b.xyz,p);
            let u = dot(rel,p)*d;
            let q = cross(rel,node.b.xyz);
            let v = dot(dir,q)*d;
            let t = dot(node.c.xyz,q)*d;
            if t>EPS && t<hit.t && u>=0. && v>=0. && u+v<=1. {
                let n = normalize(cross(node.b.xyz,node.c.xyz));
                hit = Hit(t,select(n,-n,dot(n,dir)>0.),node.paint);
            }
        }
        if shadow && hit.t<FAR {
            return hit;
        }
    }
    return hit;
}

fn height(pos: vec2f) -> f32 {
    let x = clamp(pos/0.03+95.5,vec2f(0.),vec2f(190.999));
    let q = vec2u(x);
    let i = q.x+192u*q.y;
    let f = fract(x);
    let a = mix(field[i].x,field[i+1u].x,f.x);
    let b = mix(field[i+192u].x,field[i+193u].x,f.x);
    return mix(a,b,f.y);
}

fn surface(o: vec3f,d: vec3f,h: Hit) -> Hit {
    var hit = h;
    let ground = -o.z/d.z;
    if d.z<0. && ground<hit.t && ground>EPS {
        hit = Hit(ground,vec3f(0.,0.,1.),frame.floor);
    }
    if frame.config.x!=4. || frame.config.y<0.875 {
        return hit;
    }
    let span = bounds(o,1./d,vec3f(-2.86,-2.86,-1.8),vec3f(2.86,2.86,2.));
    if span.y<span.x || span.x>h.t {
        return hit;
    }
    var t = max(span.x,EPS);
    let end = min(span.y,h.t);
    for (var i=0; i<144 && t<=end; i+=1) {
        let p = o+d*t;
        let gap = p.z-height(p.xy);
        if gap<0.001 {
            let dx = vec2f(0.014,0.);
            let gx = height(p.xy-dx)-height(p.xy+dx);
            let gy = height(p.xy-dx.yx)-height(p.xy+dx.yx);
            return Hit(t,normalize(vec3f(gx,gy,0.028)),frame.floor);
        }
        t += max(gap*0.32,0.004);
    }
    if h.t<span.y && ground>span.x {
        return h;
    }
    return hit;
}
