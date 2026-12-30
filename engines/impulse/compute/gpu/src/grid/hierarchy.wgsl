// Each active row stores conductances to +x, +y, +z and its diagonal.
// Zero diagonal identifies an empty aggregate. Air and the fixed pressure
// reference contribute to the diagonal without adding a graph edge.
@group(0) @binding(0) var<uniform> shape: vec4u;
@group(0) @binding(1) var<storage,read> rows: array<vec4f>;
@group(0) @binding(2) var<storage,read_write> parent_rows: array<vec4f>;
@group(0) @binding(3) var<storage,read> rhs: array<f32>;
@group(0) @binding(4) var<storage,read_write> output_values: array<f32>;
@group(0) @binding(5) var<storage,read> coarse: array<f32>;

fn dims() -> vec3u {
    return (shape.xyz+vec3u(1))/2u;
}

fn cell(i: u32, size: vec3u) -> vec3u {
    return vec3u(i%size.x,(i/size.x)%size.y,i/(size.x*size.y));
}

fn index_of(q: vec3u, size: vec3u) -> u32 {
    return q.x+size.x*(q.y+size.y*q.z);
}

fn child(i: u32, k: u32) -> vec3u {
    return 2u*cell(i,dims())+vec3u(k%2u,(k/2u)%2u,k/4u);
}

@compute @workgroup_size(256)
fn aggregate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&parent_rows) {
        return;
    }
    var total = vec4f(0);
    for (var k=0u; k<8u; k++) {
        let q = child(i,k);
        if all(q<shape.xyz) {
            let r = rows[index_of(q,shape.xyz)];
            total.w += r.w;
            for (var a=0u; a<3u; a++) {
                if q[a]%2u==0u {
                    // Both halves of each internal edge vanish in P^T A P.
                    total.w -= 2.0*r[a];
                } else {
                    total[a] += r[a];
                }
            }
        }
    }
    parent_rows[i] = total;
}

const omega = 0.66666667;

fn initial(i: u32, extend: bool) -> f32 {
    var value = omega*rhs[i]/max(rows[i].w,1.0);
    if extend {
        let parent = cell(i,shape.xyz)/2u;
        value += coarse[index_of(parent,dims())];
    }
    return value;
}

// Downward pass computes the residual after a Jacobi sweep from zero.
// Upward pass smooths the injected correction with the same weight.
fn visit(q: vec3u, extend: bool) -> f32 {
    let i = index_of(q,shape.xyz);
    let row = rows[i];
    if row.w==0.0 {
        return 0.0;
    }
    let stride = vec3u(1u,shape.x,shape.x*shape.y);
    var sum = rhs[i];
    for (var a=0u; a<3u; a++) {
        if row[a]>0.0 {
            sum += row[a]*initial(i+stride[a],extend);
        }
        if q[a]>0u {
            let j = i-stride[a];
            if rows[j][a]>0.0 {
                sum += rows[j][a]*initial(j,extend);
            }
        }
    }
    let value = initial(i,extend);
    let residual = sum-row.w*value;
    if extend {
        return value+omega*residual/row.w;
    }
    return residual;
}

@compute @workgroup_size(256)
fn restrict_residual(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&output_values) {
        return;
    }
    var sum = 0.0;
    for (var k=0u; k<8u; k++) {
        let q = child(i,k);
        if all(q<shape.xyz) {
            sum += visit(q,false);
        }
    }
    output_values[i] = sum;
}

@compute @workgroup_size(256)
fn prolong_smooth(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x<arrayLength(&output_values) {
        output_values[gid.x] = visit(cell(gid.x,shape.xyz),true);
    }
}

@compute @workgroup_size(1)
fn exact() {
    output_values[0] = rhs[0]/max(rows[0].w,1.0);
}
