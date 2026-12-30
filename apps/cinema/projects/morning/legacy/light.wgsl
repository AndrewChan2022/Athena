const TAU = 6.2831853;
fn hash(p: vec2f) -> f32 {
    var a = fract(vec3f(p.xyx)*vec3f(0.1031,0.1030,0.0973));
    a += dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f*f*(3.-2.*f);
    let a = mix(hash(i),hash(i+vec2f(1.,0.)),u.x);
    let b = mix(hash(i+vec2f(0.,1.)),hash(i+1.),u.x);
    return mix(a,b,u.y);
}

fn grain(p: vec3f) -> f32 {
    let uv = vec2f(p.x+0.27*p.y,p.y+0.37*p.z-0.14*p.x);
    let plank = uv.y*0.74+0.26;
    let joint = min(fract(plank),1.-fract(plank));
    let shade = (0.48+0.52*smoothstep(0.,0.0038,joint))*(0.86+0.22*hash(vec2f(floor(plank),41.)));
    let s = uv.y+0.08*noise(uv*vec2f(0.7,2.7))+0.012*sin(uv.x*2.3);
    let ring = sin(95.*s+6.*noise(vec2f(uv.x,27.*s)));
    let fiber = noise(vec2f(uv.x*4.,s*210.));
    return shade*(0.41+0.095*ring+0.54*fiber+0.38*noise(vec2f(uv.x*0.32,s*12.)));
}

fn environment(d: vec3f) -> vec3f {
    let angle = atan2(d.x,d.y);
    let uv = vec2f(angle,d.z);
    let right = smoothstep(0.68,0.73,d.x);
    var light = mix(vec3f(0.011,0.025,0.036),vec3f(0.10,0.23,0.26),0.5+0.5*d.z);
    light *= 0.16+0.84*noise(uv*vec2f(5.,1.));
    let window = smoothstep(0.52,0.56,-d.x)*(1.-smoothstep(0.66,0.69,abs(d.y)));
    let pane = smoothstep(0.028,0.062,abs(fract(angle*1.32)-0.5)) *
        smoothstep(0.027,0.068,abs(fract(d.z*1.54)-0.5));
    light += vec3f(1.1,1.24,1.3)*window*pane*(0.2+smoothstep(-0.2,0.22,d.z))*2.1;
    light += vec3f(2.8,1.2,0.43)*right*smoothstep(-0.15,0.12,d.z);
    light += vec3f(0.91,0.94,1.)*smoothstep(0.76,0.92,d.z);
    return light;
}

fn background(o: vec3f,d: vec3f) -> vec3f {
    let uv = o.xz+d.xz*((8.-o.y)/max(0.001,d.y));
    let candle = frame.config.x>=6.;
    var base = mix(vec3f(0.008,0.021,0.024),vec3f(0.046,0.132,0.157),noise(uv*vec2f(0.3,0.08)));
    base *= 0.26+0.74*noise(uv*vec2f(1.9,0.03));
    if candle {
        base *= 0.18;
    }
    let grid = floor(uv*0.69);
    let f = fract(uv*0.69)-0.5;
    let offset = vec2f(hash(grid),hash(grid+52.))-0.5;
    let r = length(f-offset*0.55);
    let bokeh = (1.-smoothstep(0.032,0.131,r))*smoothstep(0.66,0.98,hash(grid+3.));
    let wall = 0.5+0.5*cos(uv.x*0.65-uv.y*0.38);
    base *= 0.3+1.6*wall;
    base += vec3f(0.04,0.066,0.082)*exp(-0.36*length(uv-vec2f(-2.,1.)))*select(1.,0.26,candle);
    return base+vec3f(1.,0.42,0.11)*bokeh;
}

fn bubble(o: vec3f, d: vec3f, hit: Hit) -> vec3f {
    let p = o+d*hit.t;
    let n = hit.n;
    let mu = clamp(dot(n,-d),0.,1.);
    let inside = refract(d,n,1./1.333);
    let cos_t = max(0.,-dot(inside,n));
    let swirl = noise(p.xz*2.1+frame.config.y*0.16);
    let thickness = 470.+146.*sin(p.z*2.2+0.9*frame.config.y)+154.*swirl
                  +22.*sin(p.z*31.+5.*swirl)+16.*noise(p.xz*16.+0.3*frame.config.y);
    let phase = TAU*2.*1.333*thickness*cos_t/vec3f(650.,530.,455.);
    let film = 0.5-0.5*cos(phase);
    let fresnel = 0.08+0.92*pow(1.-mu,3.5);
    let mirror = environment(reflect(d,n));
    let transmitted = refract(inside,normalize(n+0.022*vec3f(sin(p.z*9.),0.,cos(p.x*7.))),1.333);
    let through = normalize(mix(d,transmitted,0.86));
    var behind = background(p,through);
    if through.z<0. && -p.z/through.z<9. {
        let q = p-through*p.z/through.z;
        behind = frame.floor.rgb * grain(q)*0.53;
    }
    let light = mirror*(0.055+film*0.86)*(0.17+fresnel)+film*(0.016+0.21*fresnel);
    return behind*(1.-fresnel)*0.86+light+vec3f(0.22,0.41,0.46)*pow(1.-mu,5.);
}

fn sample_slice(i: u32, f: vec2f) -> vec2f {
    let a = mix(field[i].xy,field[i+1u].xy,f.x);
    let b = mix(field[i+64u].xy,field[i+65u].xy,f.x);
    return mix(a,b,f.y);
}

fn volume(o: vec3f, d: vec3f, limit: f32, bg: vec3f, jitter: f32) -> vec3f {
    let span = bounds(o,1./d,vec3f(-0.78,-0.78,1.45),vec3f(0.78,0.78,4.57));
    var t = max(0.,span.x)+jitter*0.019;
    let end = min(span.y,limit);
    var throughput = 1.;
    var color = vec3f(0.);
    for (var s=0; s<128 && t<end; s+=1) {
        let p = o+d*t;
        let coord = (p-vec3f(0.,0.,1.45))*vec3f(40.,40.,20.)+vec3f(31.5,31.5,0.);
        let q = vec3u(coord);
        let i = q.x+64u*q.y+4096u*q.z;
        let f = fract(coord);
        let state = mix(sample_slice(i,f.xy),sample_slice(i+4096u,f.xy),f.z);
        let throat = smoothstep(-0.1,2.65,coord.z);
        let heat = smoothstep(0.10,0.7,state.y)*throat;
        let smoke = state.x;
        let ember = vec3f(6.,0.84+2.5*heat,0.075+0.62*heat)*heat;
        let blue = vec3f(0.03,0.3,2.8)*heat*exp(-11.*(p.z-1.45));
        let extinction = exp(-0.019*(8.*smoke+4.*heat));
        color += throughput*((ember+blue)*0.16+vec3f(0.44,0.55,0.64)*smoke*0.12);
        throughput *= extinction;
        t+=0.019;
    }
    let dist = length(cross(vec3f(0.,0.,1.72)-o,d));
    let bloom = vec3f(1.,0.32,0.038)*exp(-4.6*dist)*0.54*frame.key.w;
    return color+throughput*bg+bloom;
}

fn radiance(o: vec3f,d: vec3f,jitter: vec2f) -> vec3f {
    let hit = surface(o,d,trace(o,d,false));
    let p = o+d*hit.t;
    let n = hit.n;
    let mat = hit.paint.w;
    let candle = frame.config.x>=6.;
    var c = hit.paint.rgb;
    var rgb = background(o,d);
    if hit.t<FAR && mat==4. {
        return bubble(o,d,hit);
    }
    if hit.t<FAR && mat==6. {
        return c;
    }
    if hit.t<FAR {
        if mat==2. {
            c *= grain(p);
        }
        if mat==3. {
            c *= 1.-0.45*smoothstep(0.8,0.95,noise(p.xz*141.+p.y*64.));
        }
        let L = frame.key.xyz-p+vec3f(jitter*select(0.61,0.13,candle),0.);
        let l = normalize(L);
        let h = normalize(l-d);
        let facing = max(0.,dot(n,l));
        let occ = trace(p+n*0.0015,l,true);
        let visible = select(1.,0.,occ.t<length(L));
        let metal = mat==1.;
        let mirror = reflect(d,n);
        let sheen = pow(1.-max(0.,dot(n,-d)),4.);
        let rough = select(55.,175.,metal);
        let shine = pow(max(0.,dot(n,h)),rough);
        let tableLight = 0.54+0.56*smoothstep(-3.8,0.9,-p.x+0.61*p.y);
        var key = vec3f(1.26,1.06,0.80)*frame.key.w*tableLight;
        var ambient = vec3f(0.255,0.325,0.44)*(0.69+0.31*n.z);
        if candle {
            key = vec3f(1.9,0.82,0.21)*frame.key.w/(0.45+dot(L,L));
            ambient *= vec3f(0.16,0.21,0.28);
        }

        let rim = max(0.,dot(n,normalize(vec3f(0.8,0.6,0.45))));
        var ao = 1.;
        if (p.z<0.005 || (frame.config.x==3. && p.z<0.414 && n.z>0.99)) && frame.config.x!=4. {
            let test = normalize(vec3f(jitter,0.4));
            let blocker = trace(p+vec3f(0.,0.,0.004),test,true);
            ao = 0.26+0.74*smoothstep(0.,0.82,blocker.t);
        }
        var reflection = environment(mirror);
        if mirror.z<0. {
            reflection = mix(reflection,frame.floor.rgb*0.72,smoothstep(-0.05,0.34,-mirror.z));
        }
        rgb = c*(ambient*ao+key*visible*facing+vec3f(0.46,0.62,0.75)*rim*select(0.33,0.06,candle));
        rgb += key*visible*shine*0.39+reflection*(0.017+0.18*sheen)*select(1.,0.21,candle);
        if metal {
            rgb = c*(0.069+reflection*0.91+key*(0.21*facing+shine)*visible);
            rgb += vec3f(0.11,0.16,0.19)*smoothstep(0.55,0.99,abs(n.x));
        }
        if mat==5. {
            let warm = exp(-3.8*max(0.,1.31-p.z));
            rgb += vec3f(1.22,0.38,0.051)*warm*(0.66+0.34*n.y)*frame.key.w;
            rgb += vec3f(0.021,0.014,0.012)*(1.+n.x);
            rgb *= 0.99+0.025*noise(p.xz*43.);
        }
        if frame.config.x==7. && mat==3. {
            let shellGlow = exp(-3.7*distance(p,frame.key.xyz));
            rgb += vec3f(2.6,0.61,0.04)*shellGlow*frame.key.w;
        }
        if candle && p.z<0.2 && mat!=3. {
            rgb += vec3f(0.51,0.17,0.046)*frame.key.w*exp(-1.7*length(p.xy))*ao;
        }
        let haze = smoothstep(2.4,7.4,p.y);
        rgb = mix(rgb,background(o,d),haze);
        if p.z<0.002 && frame.config.x==1. {
            let r = length(p.xy);
            let ink = min(abs(r-0.85),min(abs(r-1.6),abs(r-2.65)));
            rgb += vec3f(0.38,0.235,0.10)*ao*(1.-smoothstep(0.002,0.007,ink));
        }
    }
    if frame.config.x==7. {
        let r = length(cross(frame.key.xyz-o,d));
        let halo = exp(-4.8*r)*frame.key.w*smoothstep(0.59,1.04,frame.config.y);
        return rgb+vec3f(1.55,0.41,0.065)*halo;
    }
    if candle {
        return volume(o,d,hit.t,rgb,jitter.x+0.5);
    }
    return rgb;
}

fn disk(i: f32,n: f32,turn: f32) -> vec2f {
    let a = i*2.399963+turn;
    return vec2f(cos(a),sin(a))*sqrt((i+0.5)/n);
}

@compute @workgroup_size(8,8)
fn render(@builtin(global_invocation_id) id: vec3u) {
    let xy = vec2f(id.xy);
    let size = frame.sampling.zw;
    if any(xy>=size) {
        return;
    }
    let forward = normalize(frame.focus.xyz-frame.eye.xyz);
    let right = normalize(cross(forward,vec3f(0.,0.,1.)));
    let up = cross(right,forward);
    let seed = hash(xy);
    let samples = frame.config.w;
    let total = samples*frame.sampling.y;
    var sum = vec3f(0.);
    for (var i=0.; i<samples; i+=1.) {
        let j = i+frame.sampling.x*samples;
        let lens = disk((i*frame.sampling.y+frame.sampling.x),total,TAU*seed)*frame.focus.w;
        let subpixel = fract(vec2f(0.754877666,0.56984029)*j+vec2f(seed,hash(xy+21.)))-0.5;
        let uv = (xy+0.5+subpixel-size*0.5)/size.y;
        let focus = frame.focus.xyz+(right*uv.x-up*uv.y)*frame.eye.w;
        let o = frame.eye.xyz+right*lens.x+up*lens.y;
        let light = disk(total-1.-(i*frame.sampling.y+frame.sampling.x),total,TAU*hash(xy+32.))*0.62;
        sum += radiance(o,normalize(focus-o),light);
    }
    let idx = id.x+id.y*u32(size.x);
    if frame.sampling.x>0. {
        sum += history[idx].xyz;
    }
    history[idx] = vec4f(sum,1.);
    if frame.sampling.x+1.==frame.sampling.y {
        let uv = (xy-size*0.5)/size.y;
        let x = max(vec3f(0.),sum/total*(1.-0.39*dot(uv,uv)));
        let film = clamp(x*(2.51*x+0.03)/(x*(2.43*x+0.59)+0.14),vec3f(0.),vec3f(1.));
        textureStore(output,id.xy,vec4f(pow(film,vec3f(1./2.2)),1.));
    }
}
