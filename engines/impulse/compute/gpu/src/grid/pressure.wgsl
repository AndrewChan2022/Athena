// MAC grid pressure potential p = dt/(density*h) * physical pressure.
// Cell flags use the same padded addressing as the lower faces.
@group(0) @binding(10) var<storage,read> input_vector: array<f32>;
@group(0) @binding(11) var<storage,read_write> output_vector: array<f32>;
@group(0) @binding(12) var<storage,read> metrics: State;

fn free(i: u32) -> bool {
    let size = sim.cells;
    let closed = atomicLoad(&status.occupied_count)==size.x*size.y*size.z;
    return previous[i].w>0.0 && !(closed && i==0u);
}

fn flux(i: u32) -> f32 {
    let q = coord(i);
    var value = 0.0;
    for (var a=0u; a<3u; a++) {
        value += nodes[address(q+axes[a])][a]-nodes[i][a];
    }
    return value;
}

@compute @workgroup_size(256)
fn rhs(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&nodes) {
        return;
    }
    output_vector[i] = 0.0;
    if previous[i].w>0.0 {
        let value = flux(i);
        atomicMax(&status.before,bitcast<u32>(abs(value)/spacing()));
        if free(i) {
            output_vector[i] = -value;
        }
    }
}

fn operator_row(i: u32, inverse: bool) {
    if i>=arrayLength(&input_vector) {
        return;
    }
    if !free(i) {
        output_vector[i] = input_vector[i];
        return;
    }
    let q = coord(i);
    var diagonal = 0.0;
    var sum = 0.0;
    for (var k=0u; k<6u; k++) {
        let neighbor = q+axes[k/2u]*select(-1,1,k%2u==0u);
        if valid_cell(neighbor) && previous[address(neighbor)].w >= 0. {
            diagonal += 1.0;
            let j = address(neighbor);
            var adjacent = 0.0;
            if free(j) {
                adjacent = input_vector[j];
            }
            // Accumulate face gradients in the same form as the velocity update.
            sum += input_vector[i]-adjacent;
        }
    }
    output_vector[i] = select(sum,input_vector[i]/diagonal,inverse);
}

@compute @workgroup_size(256)
fn multiply(@builtin(global_invocation_id) gid: vec3u) {
    operator_row(gid.x,false);
}

@compute @workgroup_size(256)
fn jacobi(@builtin(global_invocation_id) gid: vec3u) {
    operator_row(gid.x,true);
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if !valid_cell(q) || i>=arrayLength(&nodes) {
        return;
    }
    let limit = max(metrics.absolute,metrics.relative*sqrt(metrics.bb));
    if metrics.stop==2u || !(limit<1e30) || !(sqrt(metrics.rr)<=limit) {
        atomicOr(&status.failure,16u);
        return;
    }
    for (var a=0u; a<3u; a++) {
        if sim.sphere.w > 0. && previous[i].w > 0. {
            // Each exposed wall face contributes +/- p * dt * h^2.
            let plus = valid_cell(q + axes[a]) && previous[address(q + axes[a])].w < 0.;
            let minus = q[a] > 0 && previous[address(q - axes[a])].w < 0.;
            if plus != minus {
                let reaction = select(-1., 1., plus) * input_vector[i];
                atomicAdd(&status.reaction[a], i32(round(reaction * 65536.)));
            }
        }
        if q[a] > 0 && previous[i].w >= 0. && previous[address(q - axes[a])].w >= 0. {
            nodes[i][a] -= input_vector[i]-input_vector[address(q-axes[a])];
        }
    }
}

@compute @workgroup_size(256)
fn divergence(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i<arrayLength(&nodes) && previous[i].w>0.0 {
        atomicMax(&status.after,bitcast<u32>(abs(flux(i))/spacing()));
    }
}

@group(0) @binding(13) var<storage,read_write> fine_rows: array<vec4f>;

@compute @workgroup_size(256)
fn build_rows(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=arrayLength(&fine_rows) {
        return;
    }
    var row = vec4f(0);
    if free(i) {
        let q = coord(i);
        for (var a=0u; a<3u; a++) {
            if q[a] > 0 && previous[address(q - axes[a])].w >= 0. {
                row.w += 1.0;
            }
            let next = q+axes[a];
            if valid_cell(next) && previous[address(next)].w >= 0. {
                row.w += 1.0;
                if free(address(next)) {
                    row[a] = 1.0;
                }
            }
        }
    }
    fine_rows[i] = row;
}


// Extend the projected liquid velocity one MAC face into air so a marker
// leaving the surface does not sample an unprojected, falling air stencil.
@group(0) @binding(14) var<storage,read_write> extended: array<vec4f>;

fn adjacent_liquid(q: vec3i, a: u32) -> bool {
    return valid_cell(q) && q[a] > 0 &&
        (previous[address(q)].w > 0. || previous[address(q - axes[a])].w > 0.);
}

@compute @workgroup_size(256)
fn extend_velocity(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&nodes) {
        return;
    }
    let q = coord(i);
    var value = nodes[i];
    if valid_cell(q) && previous[i].w == 0. {
        for (var a = 0u; a < 3u; a++) {
            if q[a] == 0 || previous[address(q - axes[a])].w != 0. {
                continue;
            }
            var sum = 0.;
            var count = 0.;
            for (var k = 0u; k < 6u; k++) {
                let neighbor = q + axes[k / 2u] * select(-1, 1, k % 2u == 0u);
                if adjacent_liquid(neighbor, a) {
                    sum += nodes[address(neighbor)][a];
                    count += 1.;
                }
            }
            if count > 0. {
                value[a] = sum / count;
            }
        }
    }
    extended[i] = value;
}


// Smoothed outward normals from a separable 3D Sobel stencil. Extend the
// indicator across solid contacts to avoid applying tension inside the wall.
@compute @workgroup_size(256)
fn interface_normals(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if i >= arrayLength(&previous) || !valid_cell(q) {
        return;
    }
    var n = vec3f(0);
    for (var k = 0; k < 27; k++) {
        let offset = vec3i(k % 3, k / 3 % 3, k / 9) - vec3i(1);
        let r = clamp(q + offset, vec3i(0), vec3i(sim.cells) - vec3i(1));
        let flag = previous[address(r)].w;
        if flag > 0. || (flag < 0. && previous[i].w > 0.) {
            let w = vec3f(2) - abs(vec3f(offset));
            n -= vec3f(offset) * w.x * w.y * w.z;
        }
    }
    extended[i] = vec4f(n / max(length(n), 1.), 0.);
}

fn curvature(q: vec3i) -> f32 {
    var k = 0.;
    for (var a = 0u; a < 3u; a++) {
        let lo = max(q - axes[a], vec3i(0));
        let hi = min(q + axes[a], vec3i(sim.cells) - vec3i(1));
        k += extended[address(hi)][a] - extended[address(lo)][a];
    }
    return 0.5 * k / spacing();
}

// Young-Laplace pressure jump on the very same faces as the projection.
@compute @workgroup_size(256)
fn capillary(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if i >= arrayLength(&nodes) || !valid_cell(q) || previous[i].w < 0. {
        return;
    }
    for (var a = 0u; a < 3u; a++) {
        let lo = q - axes[a];
        if q[a] == 0 {
            continue;
        }
        let flag = previous[address(lo)].w;
        let jump = previous[i].w - flag;
        if flag >= 0. && jump != 0. {
            let k = 0.5 * (curvature(q) + curvature(lo));
            nodes[i][a] += jump * sim.material.x * sim.gravity_dt.w * k / spacing();
        }
    }
}
