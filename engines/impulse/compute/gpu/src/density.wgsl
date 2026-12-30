struct Lattice {
    size: vec3u,
    cell: f32,
}

@group(0) @binding(5) var<storage, read_write> factors: array<f32>;
@group(0) @binding(6) var<uniform> lattice: Lattice;
@group(0) @binding(7) var<storage, read> reference: array<vec4f>;
@group(0) @binding(8) var<storage, read> slots: array<vec2u>;
@group(0) @binding(9) var<storage, read_write> field: array<vec4f>;

fn poly6(d: vec3f) -> f32 {
    let h = bins.lower_pitch.w;
    let w = max(0., 1. - dot(d, d) / (h * h));
    return w * w * w;
}

// Hold compensation constant over each kernel. Isolated markers retain
// a contour while dense interiors use the normalized 3D poly6 coefficient.
@compute @workgroup_size(256)
fn normalize_particles(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    let x = points[i].pos.xyz;
    let center = bin_at(x);
    var sum = 0.;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var s = run.x; s < run.y; s++) {
            let p = points[ids[s]].pos;
            if p.w >= 0. {
                sum += poly6(x - p.xyz);
            }
        }
    }
    let scale = 315. / (64. * 3.14159265 * 2.65 * 2.65 * 2.65);
    factors[i] = max(scale, 0.91 / max(sum, 1.));
}

@compute @workgroup_size(256)
fn sample_density(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&field) {
        return;
    }
    let n = lattice.size;
    let q = vec3u(i % n.x, i / n.x % n.y, i / (n.x * n.y));
    field[i] = vec4f(0);
    if any(q == vec3u(0)) || any(q + vec3u(1) == n) {
        return;
    }
    let x = bins.lower_pitch.xyz + vec3f(q) * lattice.cell;
    let center = bin_at(x);
    var density = 0.;
    var moment = vec4f(0);
    var focus = vec4f(0);
    var scatter = 0.;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var s = run.x; s < run.y; s++) {
            let j = ids[s];
            if points[j].pos.w < 0. {
                continue;
            }
            let p = points[j].pos.xyz;
            let w = poly6(x - p);
            if w > 0. {
                let d = reference[slots[j].x].xyz - p;
                moment += w * vec4f(d, 1.);
                scatter += w * dot(d, d);
                density += w * factors[j];
                // A continuous, narrow kernel replaces the discontinuous
                // nearest-marker choice when two folds exchange proximity.
                let squared = w * w;
                let fourth = squared * squared;
                focus += fourth * fourth * vec4f(d, 1.);
            }
        }
    }
    if moment.w <= 0. {
        return;
    }
    // At folds two remote material regions can occupy a single kernel.
    // Apply a robust range weight only where the displacement variance is high.
    let mean = moment.xyz / moment.w;
    let h2 = bins.lower_pitch.w * bins.lower_pitch.w;
    let variance = max(0., scatter / moment.w - dot(mean, mean));
    let fold = smoothstep(0.25 * h2, 1.1 * h2, variance);
    if fold > 0. && focus.w > 1e-15 {
        let anchor = focus.xyz / focus.w;
        moment = vec4f(0);
        for (var k = 0; k < 9; k++) {
            let run = interval(center, k);
            for (var s = run.x; s < run.y; s++) {
                let j = ids[s];
                if points[j].pos.w < 0. {
                    continue;
                }
                let p = points[j].pos.xyz;
                let w = poly6(x - p);
                if w > 0. {
                    let d = reference[slots[j].x].xyz - p;
                    let delta = d - anchor;
                    let range = h2 / (h2 + dot(delta, delta));
                    moment += w * range * range * vec4f(d, 1.);
                }
            }
        }
    }
    let robust = moment.xyz / max(moment.w, 1e-15);
    field[i] = vec4f(mix(mean, robust, fold), density);
}
