@fragment
fn composite(@builtin(position) pos:vec4f)->@location(0) vec4f {
    let p=vec2i(pos.xy);
    let sum=textureLoad(input1,p,0);
    let transmittance=textureLoad(input2,p,0).r;
    let base=textureLoad(input0,p,0).rgb;
    return vec4f(mix(sum.rgb/max(sum.w,0.00001),base,transmittance),1.);
}

fn tonemap(x:vec3f)->vec3f {
    return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),vec3f(0.),vec3f(1.));
}

@fragment
fn finish(@builtin(position) pos:vec4f)->@location(0) vec4f {
    let p=vec2i(pos.xy);
    let flags=textureLoad(input2,p,0);
    var c=textureLoad(input0,p,0).rgb;
    let z=textureLoad(z_buffer,p,0);
    let lit=frame.settings.y==0.;
    if lit {
        if z<1. && flags.a<0.5 {
            c=tonemap(c*frame.background.a);
        }
        c=to_srgb(c);
    }
    if z>=1. && frame.options.z==0. {
        let uv=pos.xy*frame.size.zw-vec2f(0.5);
        c=frame.background.rgb+0.045-0.13*dot(uv,uv);
    }
    return decorate(p, c, flags);
}

fn decorate(p: vec2i, color: vec3f, flags: vec4f) -> vec4f {
    var c=mix(color,vec3f(0.034,0.105,0.165),0.78*flags.g);
    if frame.options.w>0. {
        var selected=flags.b;
        for (var i=0;i<4;i+=1) {
            let d=vec2i(((i%2)*4-2)*i32(frame.options.w),0);
            let q=pixel(p+select(d,d.yx,i>1));
            selected=max(selected,textureLoad(input2,q,0).b);
        }
        c=mix(c,vec3f(1.,0.54,0.05),selected-select(0.88,1.,frame.settings.y==2.)*flags.b);
    }
    return vec4f(c,1.);
}

// Average display-referred colors in linear light. Keep IDs and depth per sample.
@fragment
fn downsample(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let p = vec2i(pos.xy) * 2;
    let a = to_linear(textureLoad(input0, p, 0).rgb);
    let b = to_linear(textureLoad(input0, p + vec2i(1, 0), 0).rgb);
    let c = to_linear(textureLoad(input0, p + vec2i(0, 1), 0).rgb);
    let d = to_linear(textureLoad(input0, p + vec2i(1, 1), 0).rgb);
    return vec4f(to_srgb((a + b + c + d) * 0.25), 1.);
}

fn lum(c:vec3f)->f32 {
    return dot(c,vec3f(0.299,0.587,0.114));
}

fn fetch(uv:vec2f)->vec3f {
    return textureSampleLevel(input0,linear_sampler,uv,0.).rgb;
}

@fragment
fn fxaa(@builtin(position) pos:vec4f)->@location(0) vec4f {
    let step=frame.size.zw;
    let uv=pos.xy*step;
    let center=fetch(uv);
    let nw=lum(fetch(uv-step));
    let se=lum(fetch(uv+step));
    let ne=lum(fetch(uv+step*vec2f(1.,-1.)));
    let sw=lum(fetch(uv+step*vec2f(-1.,1.)));
    let lo=min(lum(center),min(min(nw,se),min(ne,sw)));
    let hi=max(lum(center),max(max(nw,se),max(ne,sw)));
    if hi-lo<max(0.04,0.11*hi) {
        return vec4f(center,1.);
    }
    let dir=vec2f(sw+se-nw-ne,nw+sw-ne-se);
    let reduce=max((nw+ne+sw+se)*0.03125,0.0078125);
    let delta=step*clamp(dir/(min(abs(dir.x),abs(dir.y))+reduce),vec2f(-6.),vec2f(6.));
    let a=0.5*(fetch(uv-delta/6.)+fetch(uv+delta/6.));
    let b=0.5*a+0.25*(fetch(uv-delta/2.)+fetch(uv+delta/2.));
    return vec4f(select(b,a,lum(b)<lo || lum(b)>hi),1.);
}
