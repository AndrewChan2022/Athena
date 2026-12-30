fn cell(x: vec3u) -> vec4f {
    return old[x.x+64u*x.y+4096u*x.z];
}

fn layer(p: vec3u, f: vec2f) -> vec4f {
    let a = mix(cell(p),cell(p+vec3u(1,0,0)),f.x);
    let b = mix(cell(p+vec3u(0,1,0)),cell(p+vec3u(1,1,0)),f.x);
    return mix(a,b,f.y);
}

// Semi-Lagrangian smoke, temperature and buoyant vertical velocity.
fn plume(i: u32) {
    let t = clock.x;
    let q = vec3u(i%64u,(i/64u)%64u,i/4096u);
    let p = vec3f(q)-vec3f(31.5,31.5,0.);
    let gust = smoothstep(2.15,2.45,t)*(1.-smoothstep(2.5,2.95,t));
    let rise = old[i].z;
    let lateral = vec2f(0.26*sin(t*6.+p.z*0.22)+0.14*sin(t*15.-p.z*0.41)+gust*1.8,
                        0.2*cos(t*8.+p.z*0.32));
    let flow = vec3f(lateral*min(1.,p.z*0.12)-0.018*p.xy,0.95+rise);
    let src = clamp(vec3f(q)-clock.y*flow*vec3f(40.,40.,20.),vec3f(0.),vec3f(62.999));
    let b = vec3u(src);
    let f = fract(src);
    let advected = mix(layer(b,f.xy),layer(b+vec3u(0,0,1),f.xy),f.z);
    let burning = 1.-smoothstep(2.32,2.49,t);
    let pulse = 1.+0.1*sin(17.*t)+0.07*sin(29.*t);
    let source = exp(-dot(p.xy,p.xy)/(5.0+15.*burning)-p.z*p.z/4.5);
    let heat = max(advected.y*0.941,source*burning*pulse);
    let smoke = max(advected.x*0.978,source*(1.-burning)*0.83);
    let speed = min(2.,advected.z*0.96+heat*0.29+smoke*0.09);
    next[i] = vec4f(smoke,heat,speed,0.);
}
