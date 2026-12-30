// Concatenated with sparse.wgsl so both paths share the same Laplacian.
@group(0) @binding(6) var<storage,read> rhs: array<f32>;

@compute @workgroup_size(256)
fn jacobi_step(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i < arrayLength(&y) {
        let weight = 1.0/(9.0*f32((n+1u)*(n+1u)));
        y[i] = x[i]+weight*(rhs[i]-laplacian(i));
    }
}

@compute @workgroup_size(256)
fn residual(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x < arrayLength(&y) {
        y[gid.x] = rhs[gid.x]-laplacian(gid.x);
    }
}

@compute @workgroup_size(256)
fn coarsest(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x==0u {
        y[0] = rhs[0]/24.0;
    }
}

@compute @workgroup_size(256)
fn full_weighting(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&y) {
        return;
    }
    let m = n/2u;
    let offset = 2u*(i%m+n*((i/m)%m+n*(i/(m*m))));
    var total = 0.0;
    for (var k=0u; k<27u; k++) {
        let p = vec3u(k%3u,(k/3u)%3u,k/9u);
        let w = select(vec3f(0.25),vec3f(0.5),p==vec3u(1u));
        total += w.x*w.y*w.z*x[offset+p.x+n*(p.y+n*p.z)];
    }
    y[i] = total;
}

// Gather the eight neighboring coarse samples. Repeated indices along an
// aligned axis implement injection. Boundary samples outside the grid are zero.
@compute @workgroup_size(256)
fn prolong(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&y) {
        return;
    }
    let m = n/2u;
    let p = vec3u(i%n,(i/n)%n,i/(n*n));
    var total = 0.0;
    for (var k=0u; k<8u; k++) {
        let corner = vec3u(k&1u,(k>>1u)&1u,k>>2u);
        let q = (p+vec3u(1u)+corner)/vec3u(2u)-vec3u(1u);
        if all(q < vec3u(m)) {
            total += x[q.x+m*(q.y+m*q.z)];
        }
    }
    y[i] += total * 0.125;
}
