@group(0) @binding(0) var<storage,read> x: array<f32>;
@group(0) @binding(1) var<storage,read_write> y: array<f32>;
@group(0) @binding(2) var<storage,read> rows: array<u32>;
@group(0) @binding(3) var<storage,read> columns: array<u32>;
@group(0) @binding(4) var<storage,read> values: array<f32>;
@group(0) @binding(5) var<uniform> n: u32;

@compute @workgroup_size(256)
fn spmv(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&y) {
        return;
    }
    var result = 0.0;
    for (var j = rows[i]; j < rows[i+1u]; j++) {
        result += values[j]*x[columns[j]];
    }
    y[i] = result;
}

fn laplacian(i: u32) -> f32 {
    let plane = n*n;
    let p = vec3u(i%n,(i/n)%n,i/plane);
    var s = 6.0*x[i];
    if p.x > 0u {
        s -= x[i-1u];
    }
    if p.x+1u < n {
        s -= x[i+1u];
    }
    if p.y > 0u {
        s -= x[i-n];
    }
    if p.y+1u < n {
        s -= x[i+n];
    }
    if p.z > 0u {
        s -= x[i-plane];
    }
    if p.z+1u < n {
        s -= x[i+plane];
    }
    return s*f32((n+1u)*(n+1u));
}

@compute @workgroup_size(256)
fn poisson(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x < arrayLength(&y) {
        y[gid.x] = laplacian(gid.x);
    }
}
