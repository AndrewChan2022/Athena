// Composite pressure correction on a staggered 2:1 hierarchy.
// A fine face is owned by the lower cell. A coarse/fine interface
// has one shared normal velocity, recovered by area restriction.
@group(0) @binding(12) var<storage, read> impulse: array<f32>;
@group(0) @binding(13) var<storage, read_write> updated: array<f32>;
@group(0) @binding(14) var<storage, read> forcing: array<f32>;
@group(0) @binding(15) var<storage, read> restricted: array<vec4f>;

const ABSENT = 0xffffffffu;

fn first_child(p: vec3i) -> u32 {
    let s = slot_at(p);
    if s != 0u {
        let first = base(p,s);
        if predicted[first].w >= 0. {
            return first;
        }
    }
    return ABSENT;
}

fn adjacent(p: vec3i, i: u32, axis: u32, positive: bool) -> u32 {
    let mask = 1u << axis;
    if ((i & mask) == 0u) == positive {
        return i ^ mask;
    }
    let direction = select(-1, 1, positive);
    let first = first_child(p + direction * vec3i(bits(mask)));
    if first == ABSENT {
        return ABSENT;
    }
    return first + ((i ^ mask) & 7u);
}

fn parent_of(i: u32) -> vec3i {
    return tile_origin(tiles[i / 512u] - 1u) + local(i / 8u);
}

@compute @workgroup_size(256)
fn fine_divergence(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if tiles[i / 512u] == 0u || predicted[i].w < 0. {
        return;
    }
    let p = parent_of(i);
    var low = vec3f(0.);
    for (var j = 0u; j < 3u; j++) {
        let k = adjacent(p,i,j,false);
        if k == ABSENT {
            low[j] = wake[cell(p - vec3i(bits(1u << j)))][j];
        } else {
            low[j] = predicted[k][j];
        }
    }
    updated[i] = dot(low - predicted[i].xyz, 2. / grid.step.xyz);
}

// Block smoother for the fine part of -div grad q = -div u.
// At a missing neighbor the coarse pressure increment is initially
// zero. Center separation is three halves of a fine cell width.
@compute @workgroup_size(256)
fn fine_relax(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if tiles[i / 512u] == 0u || predicted[i].w < 0. {
        return;
    }
    let p = parent_of(i);
    let weights = 4. / (grid.step.xyz * grid.step.xyz);
    var rhs = forcing[i];
    var diag = 0.;
    for (var j = 0u; j < 3u; j++) {
        for (var side = 0u; side < 2u; side++) {
            let k = adjacent(p,i,j,side != 0u);
            if k == ABSENT {
                diag += (2. / 3.) * weights[j];
            } else {
                diag += weights[j];
                rhs += weights[j] * impulse[k];
            }
        }
    }
    updated[i] = mix(impulse[i], rhs / diag, 0.75);
}

fn projected_child(p: vec3i, i: u32) -> vec3f {
    var high = predicted[i].xyz;
    for (var j = 0u; j < 3u; j++) {
        let neighbor = adjacent(p,i,j,true);
        if neighbor != ABSENT {
            high[j] += (impulse[i] - impulse[neighbor]) * 2. / grid.step[j];
        }
    }
    return high;
}

// Gather four subfaces even if the coarse side owns the face.
// A coarse pressure increment is solved globally on the resulting
// flux register. Never scatter multiple writes to a shared face.
@compute @workgroup_size(256)
fn reflux(@builtin(global_invocation_id) id: vec3u) {
    let index = id.x;
    let p = vec3i(vec3u(index % 256u, (index / 256u) % 80u, index / 20480u));
    let left = first_child(p);
    var value = wake[index];
    for (var j = 0u; j < 3u; j++) {
        let mask = 1u << j;
        let right = first_child(p + vec3i(bits(mask)));
        if left == ABSENT && right == ABSENT {
            continue;
        }
        let stride_a = 1u << ((j + 1u) % 3u);
        let stride_b = 1u << ((j + 2u) % 3u);
        var sum = 0.;
        for (var m = 0u; m < 4u; m++) {
            let k = (m & 1u) * stride_a + (m >> 1u) * stride_b;
            if left == ABSENT {
                sum += value[j] - (4. / 3.) * impulse[right+k] / grid.step[j];
            } else if right == ABSENT {
                sum += value[j] + (4. / 3.) * impulse[left+mask+k] / grid.step[j];
            } else {
                let i = left + k + mask;
                sum += predicted[i][j] + (impulse[i] - impulse[right+k]) * 2. / grid.step[j];
            }
        }
        value[j] = 0.25 * sum;
    }
    output[index] = value;
}

// Prolong the coarse pressure response without erasing tangential
// variations across the four fine faces. The last local Neumann solve
// removes all remaining zero-mean divergence inside each parent.
@compute @workgroup_size(256)
fn lift_response(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if tiles[i / 512u] == 0u {
        return;
    }
    let p = parent_of(i);
    let c = cell(p);
    if predicted[i].w < 0. {
        output[i] = vec4f(wake[c].xyz,-1.);
        return;
    }
    var velocity = projected_child(p,i);
    let delta = wake[c].xyz - restricted[c].xyz;
    for (var j = 0u; j < 3u; j++) {
        let mask = 1u << j;
        if (i & mask) == 0u {
            let low = cell(p - vec3i(bits(mask)));
            velocity[j] += 0.5 * (delta[j] + wake[low][j] - restricted[low][j]);
        } else if adjacent(p,i,j,true) == ABSENT {
            velocity[j] = wake[c][j];
        } else {
            velocity[j] += delta[j];
        }
    }
    output[i] = vec4f(velocity, predicted[i].w);
}
