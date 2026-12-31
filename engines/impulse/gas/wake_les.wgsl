// Subgrid stress on the staggered wake. params.origin_y.z is the signed
// model coefficient (positive Smagorinsky, negative WALE, zero disabled).
fn norm_sq(a: mat3x3f) -> f32 {
    return dot(a[0], a[0]) + dot(a[1], a[1]) + dot(a[2], a[2]);
}

fn eddy_rate(g: mat3x3f, wale: bool) -> f32 {
    let s = (g + transpose(g)) * 0.5;
    let a = norm_sq(s);
    if !wale {
        return sqrt(2. * a);
    }
    // Symmetric trace-free part of G squared (matrix product).
    let gg = g * g;
    let mean = (gg[0].x + gg[1].y + gg[2].z) / 3.;
    var d = (gg + transpose(gg)) * 0.5;
    d[0].x -= mean;
    d[1].y -= mean;
    d[2].z -= mean;
    let b = norm_sq(d);
    let divisor = a * a * sqrt(a) + b * sqrt(sqrt(b));
    return b * sqrt(b) / max(divisor, 1e-30);
}

// A diagonal stress lives at the cell center between opposite MAC faces.
// Both velocities must be free to receive the same and opposite impulse.
fn normal_rate(p: vec3i) -> vec3f {
    let lo = vec3f(field[index(p - X)].x, field[index(p - Y)].y, field[index(p - Z)].z);
    return (field[index(p)].xyz - lo) / params.step_data.xyz;
}

@compute @workgroup_size(256)
fn viscosity(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let h = params.step_data.xyz;
    var g = gradient_at(p, 1);
    let diagonal = normal_rate(p);
    g[0].x = diagonal.x;
    g[1].y = diagonal.y;
    g[2].z = diagonal.z;
    let length_scale = params.origin_y.z * pow(h.x * h.y * h.z, 1. / 3.);
    let rate = eddy_rate(g, length_scale < 0.);
    let raw = length_scale * length_scale * rate;
    let inv = 1. / h;
    let cap = 0.20 / max(params.step_data.w * dot(inv, inv), 1e-30);
    let nu = min(raw, cap);
    let area = min(wall(id.x).xyz, minus_area(p));
    let normal = select(vec3f(0.), 2. * nu * area * diagonal, p > vec3i(0));
    dst[id.x] = vec4f(normal, nu);
}

// xy, xz and yz shear stress at positive edges. Share one coefficient
// across all four faces. This gives paired exchanges even near a cut.
fn shear(p: vec3i, a: i32, b: i32, da: vec3i, db: vec3i) -> f32 {
    if any(p < vec3i(0)) || any(p + da + db >= grid_size()) {
        return 0.;
    }
    let i = index(p);
    let ia = index(p + da);
    let ib = index(p + db);
    let area_a = min(wall(i)[a], wall(ib)[a]);
    let area_b = min(wall(i)[b], wall(ia)[b]);
    let nu = 0.25 * (predicted[i].w + predicted[ia].w
        + predicted[ib].w + predicted[index(p + da + db)].w);
    let slope_a = (field[ib][a] - field[i][a]) / params.step_data[b];
    let slope_b = (field[ia][b] - field[i][b]) / params.step_data[a];
    return min(area_a, area_b) * nu * (slope_a + slope_b);
}

@compute @workgroup_size(256)
fn diffuse(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = position(i);
    let xy = shear(p, 0, 1, X, Y);
    let xz = shear(p, 0, 2, X, Z);
    let yz = shear(p, 1, 2, Y, Z);
    let normal = predicted[i].xyz;
    let high = vec3f(predicted[index(p + X)].x, predicted[index(p + Y)].y, predicted[index(p + Z)].z);
    let h = params.step_data.xyz;
    var force = (select(high, vec3f(0.), p == grid_size() - 1) - normal) / h;
    force.x += (xy - shear(p - Y, 0, 1, X, Y)) / h.y + (xz - shear(p - Z, 0, 2, X, Z)) / h.z;
    force.y += (xy - shear(p - X, 0, 1, X, Y)) / h.x + (yz - shear(p - Z, 1, 2, Y, Z)) / h.z;
    force.z += (xz - shear(p - X, 0, 2, X, Z)) / h.x + (yz - shear(p - Y, 1, 2, Y, Z)) / h.y;
    let velocity = field[i].xyz + params.step_data.w * force;
    dst[i] = vec4f(select(vec3f(0.), velocity, wall(i).xyz > vec3f(0.)), field[i].w);
}
