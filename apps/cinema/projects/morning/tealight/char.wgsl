// One-way thermal model for three exposed ends. The wet wick supplies
// heat and the remaining carbon limits oxidation. This subgrid estimate
// affects only light, never the conserved wax or gas inventory.
@group(0) @binding(0) var<storage, read> wick: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> state: array<vec4f>;
@group(0) @binding(2) var<uniform> control: vec4f;

@compute @workgroup_size(1)
fn evolve() {
    let dt = control.x;
    let oxygen = saturate(control.y * wick[0].z);
    let fiber = saturate(wick[2].z / 0.05);
    let wet = wick[1].y;
    let old = select(state[1].xyz, vec3f(293.), control.z > 0.);
    let ignition = smoothstep(540., 950., wet) * fiber;
    let air = smoothstep(0.38, 0.95, oxygen);
    let equilibrium = vec3f(293. + 0.63 * (wet - 293.)) + vec3f(387., 375., 365.) * air;
    // Lumped heat balance in K/s. While burning, rapidly approach the
    // wet-contact temperature plus oxidation heating. On extinction the
    // dry char loses heat to air, the wet core and radiation (T^4).
    let exchange = ignition * mix(12., 75., air);
    let loss = vec3f(0.029, 0.043, 0.124) * (old - 293.)
        + 24. * (pow(old / 1200., vec3f(4.)) - pow(293. / 1200., 4.));
    // The char no longer receives oxidation heat as the wet core
    // cools. Dry tips have limited thermal contact with the wet core.
    let heating = exchange * max(equilibrium - old, vec3f(0.)) / (1. + dt * exchange);
    let conduction = 0.024 * (old - wet);
    let next = old + dt * (heating - conduction - loss);
    state[0] = select(state[1], vec4f(293., 293., 293., 0.), control.z > 0.);
    state[1] = vec4f(clamp(next, vec3f(293.), vec3f(1225.)), fiber);
}
