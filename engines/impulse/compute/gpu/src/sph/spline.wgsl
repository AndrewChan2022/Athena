// XYZ stores the normalized gradient. W stores the density ratio contribution.
fn spline(d: vec3f) -> vec4f {
    let h = params.cells_h.w;
    let q = length(d)/h;
    if q>=2.0 {
        return vec4f(0.0);
    }
    if q<1.0 {
        return params.material.x*vec4f(d*((-3.0+2.25*q)/(h*h)),1.0-1.5*q*q+0.75*q*q*q);
    }
    let s = 2.0-q;
    return params.material.x*vec4f(d*(-0.75*s*s/(q*h*h)),0.25*s*s*s);
}
