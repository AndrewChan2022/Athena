@group(0) @binding(0) var<storage,read_write> state: State;
@group(0) @binding(1) var<storage,read> work: array<f32>;
@group(0) @binding(2) var<storage,read_write> r: array<f32>;
@group(0) @binding(3) var<storage,read> b: array<f32>;
@group(0) @binding(4) var<storage,read_write> p: array<f32>;
@group(0) @binding(5) var<storage,read_write> x: array<f32>;

@compute @workgroup_size(256)
fn subtract(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x < arrayLength(&r) {
        r[gid.x] = b[gid.x]-work[gid.x];
    }
}

@compute @workgroup_size(256)
fn recheck(@builtin(global_invocation_id) gid: vec3u) {
    if state.stop == 1u && gid.x < arrayLength(&r) {
        r[gid.x] = b[gid.x]-work[gid.x];
    }
}

@compute @workgroup_size(1)
fn restart() {
    if state.stop == 1u && sqrt(state.rr) > max(state.relative*sqrt(state.bb),state.absolute) {
        state.stop = 0u;
        state.previous = 0.0;
        state.coefficient = 0.0;
    }
}

@compute @workgroup_size(256)
fn beta(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x != 0u || state.stop != 0u {
        return;
    }
    if sqrt(state.rr) <= max(state.relative*sqrt(state.bb),state.absolute) {
        state.stop = 1u;
        return;
    }
    if !(state.rho > 0.0) {
        state.stop = 2u;
        return;
    }
    if state.previous > 0.0 {
        state.coefficient = state.rho/state.previous;
    }
    state.previous = state.rho;
}

@compute @workgroup_size(256)
fn search(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&p) || state.stop != 0u {
        return;
    }
    var value = work[i];
    if state.coefficient != 0.0 {
        value += state.coefficient*p[i];
    }
    p[i] = value;
}

@compute @workgroup_size(256)
fn alpha(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x != 0u || state.stop != 0u {
        return;
    }
    if !(state.curvature > 0.0) {
        state.stop = 2u;
        return;
    }
    state.coefficient = state.rho/state.curvature;
    state.iterations += 1u;
}

@compute @workgroup_size(256)
fn update_solution(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i < arrayLength(&x) && state.stop == 0u {
        x[i] += state.coefficient*p[i];
        r[i] -= state.coefficient*work[i];
    }
}
