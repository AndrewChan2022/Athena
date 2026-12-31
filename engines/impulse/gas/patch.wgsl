// Concentrations in the local window use the same units as the parent.
// The patch is one-way coupled. Inflow is fresh air at ambient temperature.
struct Params {
    origin: vec3f,
    dx: f32,
    parent_dx: vec3f,
    dt: f32,
    tip: vec3f,
    weight: f32,
    radius: f32,
}

@group(0) @binding(0) var<uniform> region: Params;
@group(0) @binding(1) var<storage, read> gas: array<vec4f>;
@group(0) @binding(2) var<storage, read> state: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> result: array<vec4f>;
@group(0) @binding(4) var<storage, read> wick: array<vec4f>;
@group(0) @binding(5) var<storage, read> soot: array<f32>;
@group(0) @binding(7) var<storage, read_write> soot_out: array<f32>;
@group(0) @binding(6) var<uniform> crosswind: vec4f;

const SIZE = vec3i(160, 128, 256);

fn position(i: u32) -> vec3i {
    return vec3i(vec3u(i % 160u, i / 160u % 128u, i / 20480u));
}

fn index(p: vec3i) -> u32 {
    return u32(p.x + 160 * p.y + 20480 * p.z);
}

fn sample_field(p: vec3i) -> vec4f {
    if any(p < vec3i(0)) || any(p >= SIZE) {
        return vec4f(0.);
    }
    return state[index(p)];
}

fn sample_soot(p: vec3i) -> f32 {
    if any(p < vec3i(0)) || any(p >= SIZE) {
        return 0.;
    }
    return soot[index(p)];
}

fn axis_velocity(q: vec3f, k: u32) -> f32 {
    var face = q;
    face[k] -= 0.5;
    let f = fract(face);
    let base = vec3i(floor(face));
    var v = 0.;
    for (var j = 0; j < 8; j++) {
        let c = vec3i(j, j >> 1u, j >> 2u) & vec3i(1);
        let w = select(1. - f, f, c != vec3i(0));
        let p = clamp(base + c, vec3i(0), vec3i(127));
        v += w.x * w.y * w.z * gas[2u * u32(p.x + 128 * p.y + 16384 * p.z)][k];
    }
    return v;
}

fn front_velocity(p: vec3f) -> vec3f {
    let point = region.origin + (p + 0.5) * region.dx;
    let q = point / region.parent_dx - 0.5;
    let flow = vec3f(axis_velocity(q, 0u), axis_velocity(q, 1u), axis_velocity(q, 2u));
    let r = point - region.tip;
    // Velocity deficit behind the fibers. Hot products above the wick
    // accelerate faster than the fuel-rich base. The transverse shear
    // tilts the front, while the downwash compresses its upper layers.
    let shelter = smoothstep(-0.085, 0.12, r.z);
    let reach = smoothstep(0.05, 0.49, r.z);
    let exposed = shelter * (0.703 + 0.61 * reach);
    let drop = smoothstep(-0.025, 0.34, r.z) * (1. + 0.285 * smoothstep(0., 0.36, -r.x));
    return flow + crosswind.xyz * vec3f(exposed, exposed, drop);
}

@compute @workgroup_size(256)
fn advect(@builtin(global_invocation_id) id: vec3u) {
    let p = vec3f(position(id.x));
    let step = region.dt / region.dx;
    var v = front_velocity(p);
    // Resolve curved characteristics through the rapid shear during
    // blowout. Quiescent flow retains the inexpensive first-order trace.
    if abs(crosswind.x) > 0.015 {
        v = front_velocity(p - 0.5 * step * v);
    }
    let back = p - step * v;
    let f = fract(back);
    let base = vec3i(floor(back));
    var mass = 0.;
    var s = vec4f(0.);
    for (var j = 0; j < 8; j++) {
        let c = vec3i(j, j >> 1u, j >> 2u) & vec3i(1);
        let w = select(1. - f, f, c != vec3i(0));
        s += w.x * w.y * w.z * sample_field(base + c);
        mass += w.x * w.y * w.z * sample_soot(base + c);
    }
    result[id.x] = s;
    soot_out[id.x] = mass;
}

@compute @workgroup_size(256)
fn react(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let dt = region.dt;
    // Wide, symmetric diffusion stencil. Match its second moment to 2 D dt
    // on each axis without making negative concentrations at large dt.
    // Lower diffusivity for the particles than for the gas species.
    let w = 0.63 * region.weight;
    var particles = (1. - 6. * w) * soot[id.x];
    var s = (1. - 6. * region.weight) * state[id.x];
    for (var k = 0u; k < 3u; k++) {
        var e = vec3i(0);
        e[k] = 5;
        particles += w * (sample_soot(p + e) + sample_soot(p - e));
        s += region.weight * (sample_field(p + e) + sample_field(p - e));
    }
    let r = region.origin + (vec3f(p) + 0.5) * region.dx - region.tip - vec3f(0., 0., wick[3].x);
    // Narrow the vent while preserving its Gaussian volume integral.
    let radius = vec3f(0.054, 0.054, 0.032);
    let scaled = r / radius;
    let source = exp(-dot(scaled, scaled));
    let ratio = vec3f(region.radius) / radius;
    let vapor = dt * wick[0].x * ratio.x * ratio.y * ratio.z * source;
    // C24H50 + 36.5 O2 -> 24 CO2 + 25 H2O. The parent transports
    // fuel concentration, the patch stores its oxygen demand.
    let oxygen_per_fuel = 36.5 * 32. / (24. * 12.011 + 50. * 1.008);
    let fuel = s.x + oxygen_per_fuel * vapor;
    // Entrain ambient air in the rising products as they expand.
    // Additional entrainment at the strained flame sheet. Mix fresh
    // air into both the oxygen deficit and the local thermal field.
    let shear = abs(crosswind.x) * smoothstep(0.04, 0.42, r.z);
    let mixing = exp(-dt * 0.46 * shear);
    let dilution = exp(-dt * 0.96 * saturate(s.z)) * mixing;
    let deficit = s.y * dilution;
    let oxygen = max(0., wick[0].z - deficit);
    let pilot = wick[0].y * sqrt(source);
    let ignition = smoothstep(0.018, 0.15, max(pilot, s.z));
    let stretch = crosswind.w;
    let extent = 1. - exp(-dt * 246. * ignition * stretch);
    let burned = min(fuel, oxygen) * extent;
    let heat = (mixing * s.z + 1.92 * burned) * exp(-dt * (2.35 + 12. * (1. - stretch)));
    // Reduced soot kinetics. The hot fuel-rich side of the front
    // nucleates soot after leaving the wet wick. Oxygen consumes it.
    // Integrate df/dt = formation * (limit - f) - loss * f exactly
    // at frozen rates. The tracer represents a volume fraction in ppm.
    let rich = smoothstep(0.002, 0.072, fuel - burned);
    let pyrolysis = smoothstep(0.62, 1.16, heat) * smoothstep(0.025, 0.195, r.z);
    let formation = 19. * rich * pyrolysis * stretch;
    let oxidation = 92. * smoothstep(0.005, 0.26, oxygen - burned) * saturate(heat);
    let loss = 1.6 + oxidation + 80. * (1. - stretch);
    let equilibrium = 6. * formation / (formation + loss);
    soot_out[id.x] = mix(equilibrium, particles, exp(-dt * (formation + loss)));
    result[id.x] = vec4f(fuel - burned, deficit + burned, heat, burned / dt);
}
