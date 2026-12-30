// Pairwise dissipation on under-resolved free surfaces. Bins refer to
// the accepted state. Levers use trial positions to avoid adding torque.
@group(0) @binding(12) var<storage, read_write> impulse: array<mat3x3f>;
@group(0) @binding(13) var<storage, read_write> degree: array<f32>;

fn pair_weight(i: u32, j: u32, h: f32) -> f32 {
    if i == j || points[j].pos.w <= 0. {
        return 0.;
    }
    let old = points[i].pos.xyz - points[j].pos.xyz;
    if dot(old, old) >= 2.25 * h * h {
        return 0.;
    }
    let dx = candidate[j].pos.xyz - candidate[i].pos.xyz;
    let w = max(0., 1. - dot(dx, dx) / (h * h));
    return w * w;
}

@compute @workgroup_size(256)
fn support(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    degree[i] = 0.;
    let p = points[i].pos;
    let h = spacing();
    let q = vec3i(floor((p.xyz - bins.lower_pitch.xyz) / h));
    if p.w <= 0. || !exposed(q) {
        return;
    }
    if sim.sphere.w > 0. && distance(p.xyz, sim.sphere.xyz) < sim.sphere.w + 2. * h {
        return;
    }
    let center = bin_at(p.xyz);
    var sum = 0.;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var s = run.x; s < run.y; s++) {
            sum += pair_weight(i, ids[s], h);
        }
    }
    degree[i] = max(1., sum);
}

@compute @workgroup_size(256)
fn damp_strands(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    impulse[i][0] = vec3f(0);
    if degree[i] == 0. {
        return;
    }
    let center = bin_at(points[i].pos.xyz);
    var change = vec3f(0);
    let p = candidate[i];
    let h = spacing();
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var s = run.x; s < run.y; s++) {
            let j = ids[s];
            if degree[j] == 0. {
                continue;
            }
            let w = pair_weight(i, j, h);
            if w <= 0. {
                continue;
            }
            let dx = candidate[j].pos.xyz - p.pos.xyz;
            let dv = candidate[j].vel.xyz - p.vel.xyz;
            let radial = dot(dv, dx) / max(dot(dx, dx), 1e-12 * h * h);
            change += (w / max(degree[i], degree[j])) * radial * dx;
        }
    }
    // Symmetric weights sum to at most one per row. Half a relaxation
    // step cannot reverse an isolated pair even at arbitrarily high rates.
    let strength = 0.5 * (1. - exp(-sim.material.y * sim.gravity_dt.w));
    let delta = strength * change;
    if !all(abs(p.vel.xyz + delta) < vec3f(1e30)) {
        atomicOr(&status.failure, 8u);
        return;
    }
    impulse[i][0] = delta;
}
