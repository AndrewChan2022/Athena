// Cell-centred colour and outward gradient in cell units. Copy the colour
// here before changing any velocity in nodes, including those of neighbours.
@group(0) @binding(14) var<storage, read_write> field: array<vec4f>;

@compute @workgroup_size(256)
fn marker_normals(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if i >= arrayLength(&field) || !valid_cell(q) {
        return;
    }
    let colour = nodes[i].w;
    var gradient = vec3f(0.);
    for (var k = 0; k < 27; k++) {
        let offset = vec3i(k % 3, k / 3 % 3, k / 9) - vec3i(1);
        let r = clamp(q + offset, vec3i(0), vec3i(sim.cells) - vec3i(1));
        let j = address(r);
        let value = select(nodes[j].w, colour, previous[j].w < 0.);
        let w = vec3f(2.) - abs(vec3f(offset));
        gradient -= vec3f(offset) * (w.x * w.y * w.z * value);
    }
    field[i] = vec4f(gradient / 32., colour);
}

// Fit the change of the outward normal in a local tangent frame. Its trace
// is the sum of the two principal curvatures. A radius-R sphere gives 2/R.
// Prefer normals from the same side of the sheet and skip solid samples.
fn marker_curvature(q: vec3i, axis: u32, jump: f32) -> f32 {
    let lo = q - axes[axis];
    let g = field[address(q)].xyz + field[address(lo)].xyz;
    if length(g) < 0.02 || g[axis] * jump >= 0. {
        return 0.;
    }
    let n = normalize(g);
    let helper = select(vec3f(0., 0., 1.), vec3f(1., 0., 0.), abs(n.z) > 0.8);
    let u = normalize(cross(helper, n));
    let v = cross(n, u);
    var total = 0.;
    var mean_position = vec2f(0.);
    var mean_normal = vec2f(0.);
    var covariance = mat2x2f();
    var variation = mat2x2f();
    // Four layers across the MAC face and a five-by-five footprint.
    let a = axes[axis];
    let b = axes[(axis + 1u) % 3u];
    let c = axes[(axis + 2u) % 3u];
    for (var k = 0; k < 100; k++) {
        let delta = a * (k / 25 - 2) + b * (k % 5 - 2) + c * (k / 5 % 5 - 2);
        let r = q + delta;
        if !valid_cell(r) {
            continue;
        }
        let index = address(r);
        let sample = field[index];
        let strength = length(sample.xyz);
        if strength < 0.04 || previous[index].w < 0. {
            continue;
        }
        let outward = sample.xyz / strength;
        let agreement = dot(n, outward);
        if agreement <= 0.35 {
            continue;
        }
        // Project onto the half-full contour. Limit the extrapolation in
        // weak gradients and taper the influence of samples far from it.
        let offset = (sample.w - 0.5) / strength;
        let p = vec3f(delta) + 0.5 * vec3f(a) + clamp(offset, -1., 1.) * outward;
        let x = vec2f(dot(p, u), dot(p, v));
        let y = vec2f(dot(outward, u), dot(outward, v));
        let w = strength * agreement * exp(-0.32 * dot(p, p) - 0.5 * offset * offset);
        total += w;
        mean_position += w * x;
        mean_normal += w * y;
        covariance += mat2x2f(x.x * x, x.y * x) * w;
        variation += mat2x2f(x.x * y, x.y * y) * w;
    }
    if total < 0.05 {
        return 0.;
    }
    let centre = mean_position / total;
    covariance -= mat2x2f(centre.x * mean_position, centre.y * mean_position);
    variation -= mat2x2f(centre.x * mean_normal, centre.y * mean_normal);
    let det = determinant(covariance);
    if det <= 0.001 * total * total {
        return 0.;
    }
    let trace = dot(variation[0], vec2f(covariance[1].y, -covariance[1].x))
        + dot(variation[1], vec2f(-covariance[0].y, covariance[0].x));
    return clamp(trace / det, -2., 2.) / spacing();
}

@compute @workgroup_size(256)
fn marker_tension(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if i >= arrayLength(&nodes) || !valid_cell(q) || previous[i].w < 0. {
        return;
    }
    for (var axis = 0u; axis < 3u; axis++) {
        if q[axis] == 0 {
            continue;
        }
        let flag = previous[address(q - axes[axis])].w;
        let jump = previous[i].w - flag;
        if flag >= 0. && jump != 0. {
            let k = marker_curvature(q, axis, jump);
            nodes[i][axis] += jump * sim.material.x * sim.gravity_dt.w * k / spacing();
        }
    }
}
