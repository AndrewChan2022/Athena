fn ao_offset(i: i32, extent: f32) -> vec2i {
    let phi = f32(i) * 2.399963;
    return vec2i(vec2f(cos(phi), sin(phi)) * extent * (f32(i) + 1.) / 20.);
}

fn ao_weight(n: vec3f, v: vec3f, radius: f32) -> f32 {
    let dist = length(v);
    let slope = max(dot(n, v) / max(dist, 1e-7) - 0.065, 0.);
    return slope * (1. - smoothstep(0., radius, dist));
}

@fragment
fn occlusion(@builtin(position) pos: vec4f) -> @location(0) f32 {
    let p=vec2i(pos.xy);
    let z=textureLoad(z_buffer,p,0);
    if z>=1. {
        return 1.;
    }
    let n=textureLoad(input1,p,0).xyz;
    let center=world(p,z);
    let radius=frame.key.w*0.135;
    let px=length(world(p+vec2i(1,0),z)-center);
    let extent=clamp(radius/px,3.,80.);
    var sum=0.;
    for (var i=0; i<20; i+=1) {
        let q = pixel(p + ao_offset(i, extent));
        sum += ao_weight(n, world(q, textureLoad(z_buffer, q, 0)) - center, radius);
    }
    return clamp(1.-sum*0.137,0.32,1.);
}

fn visibility(point:vec3f,n:vec3f) -> f32 {
    let p=frame.light_vp*vec4f(point+n*frame.key.w*0.0013,1.);
    let uv=vec2f(0.5)+p.xy*vec2f(0.5,-0.5);
    let texel=1./vec2f(textureDimensions(shadow_map));
    var total=0.;
    for (var j=-1; j<=1; j+=1) {
        for (var i=-1; i<=1; i+=1) {
            total+=textureSampleCompareLevel(shadow_map,shadow_sampler,uv+vec2f(f32(i),f32(j))*texel,p.z-0.00035);
        }
    }
    return total/9.;
}

fn fresnel(cosine:f32,f0:vec3f)->vec3f {
    return f0+(1.-f0)*pow(clamp(1.-cosine,0.,1.),5.);
}

// Input normals and the half vector are unit length. The positive material
// roughness bound keeps the denominator nonzero, even at exact alignment.
fn ggx_distribution(n: vec3f, h: vec3f, alpha: f32) -> f32 {
    let tangent = cross(n, h);
    let projected = alpha * clamp(dot(n, h), 0., 1.);
    let denominator = dot(tangent, tangent) + projected * projected;
    let ratio = alpha / denominator;
    return ratio * ratio / 3.14159265;
}

fn smith(n:f32,k:f32)->f32 {
    return n/(n*(1.-k)+k);
}

@fragment
fn lighting(@builtin(position) pos:vec4f)->@location(0) vec4f {
    let p=vec2i(pos.xy);
    let z=textureLoad(z_buffer,p,0);
    if z>=1. {
        return vec4f(to_linear(frame.background.rgb),1.);
    }
    return shade_surface(p, z, textureLoad(input0,p,0).rgb,
        textureLoad(input1,p,0), textureLoad(input2,p,0));
}

fn shade_surface(p: vec2i, z: f32, paint: vec3f, nr: vec4f, flags: vec4f) -> vec4f {
    let point=world(p,z);
    let base=to_linear(paint);
    let n=normalize(nr.xyz);
    let v=normalize(frame.eye.xyz-point*frame.eye.w);
    let nv=clamp(dot(n,v),0.001,1.);
    let r=reflect(-v,n);
    if frame.settings.y==3. {
        return vec4f(0.5*n+0.5,1.);
    }
    if frame.settings.y==1. {
        let right=normalize(cross(vec3f(0.,0.,1.),frame.eye.xyz));
        let up=normalize(cross(frame.eye.xyz,right));
        let xy=vec2f(dot(n,right),dot(n,up));
        let sheen=exp(-32.*dot(xy-vec2f(-0.34,0.46),xy-vec2f(-0.34,0.46)));
        let clay=vec3f(0.68,0.81,0.91)*(0.35+0.50*nv+0.30*xy.y-0.15*xy.x);
        return vec4f(clay+0.3*sheen+0.14*pow(1.-nv,3.),1.);
    }
    if flags.a>0.5 {
        return vec4f(base,1.);
    }
    var ao=1.;
    var shade=1.;
    if frame.settings.z>0. {
        ao=textureLoad(input3,p,0).x;
    }
    if frame.settings.w>0. {
        shade=visibility(point,n);
    }
    let l=frame.key.xyz;
    let half_sum = l + v;
    var h = n;
    if dot(half_sum, half_sum) > 1e-12 {
        h = normalize(half_sum);
    }
    let nl=clamp(dot(n,l),0.,1.);
    let rough=nr.w;
    let metal=flags.r;
    let f0=mix(vec3f(0.04),base,metal);
    let f=fresnel(dot(v,h),f0);
    let ggx = ggx_distribution(n, h, rough * rough);
    let k=(rough+1.)*(rough+1.)/8.;
    let spec=ggx*f*smith(nv,k)*smith(nl,k)/max(4.*nv*nl,0.001);
    let diffuse=(1.-f)*(1.-metal)*base/3.141593;
    let direct=(spec+diffuse)*nl*shade*2.15;
    let ambient=textureSampleLevel(irradiance,linear_sampler,n,0.).rgb*4.;
    let reflection=textureSampleLevel(specular,linear_sampler,r,rough*6.).rgb*4.;
    let split=textureSampleLevel(brdf,linear_sampler,vec2f(nv,rough),0.).rg;
    let indirect=ambient*base*(1.-metal)*(1.-fresnel(nv,f0))+reflection*(f0*split.x+split.y);
    // Keep the result representable in the forward and deferred RGBA16F targets.
    return vec4f(min(direct + indirect * ao, vec3f(65504.)), 1.);
}
