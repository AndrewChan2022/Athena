@group(0) @binding(0) var<storage, read> inertia: array<vec4f>;
@group(0) @binding(1) var<storage, read> force: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> displacement: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> velocity: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> rhs: array<f32>;
@group(0) @binding(5) var<storage, read_write> trial: array<f32>;
@group(0) @binding(6) var<storage, read> report: State;
@group(0) @binding(7) var<storage, read_write> failures: array<u32>;

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&displacement)) {
        return;
    }
    let old = displacement[i].xyz;
    let mass = inertia[i];
    let load = force[i].xyz + mass.xyz * (old + mass.w * velocity[i].xyz);
    for (var a = 0u; a < 3u; a += 1u) {
        rhs[3u * i + a] = select(0.0, load[a], mass[a] > 0.0);
        trial[3u * i + a] = old[a];
    }
}

// Check the final recomputed residual, independently of the CG recurrence.
@compute @workgroup_size(256)
fn commit(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if (i >= arrayLength(&displacement)) {
        return;
    }
    let tolerance = max(report.relative * sqrt(report.bb), report.absolute);
    if (report.stop == 2u || !(sqrt(report.rr) <= tolerance) || !(tolerance < 3.4e38)) {
        if (i == 0u) {
            failures[0] += 1u;
        }
        return;
    }
    let u = vec3f(trial[3u * i], trial[3u * i + 1u], trial[3u * i + 2u]);
    velocity[i] = vec4f((u - displacement[i].xyz) / inertia[i].w, 0.0);
    displacement[i] = vec4f(u, 0.0);
}
