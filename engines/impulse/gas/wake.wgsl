// Positive face velocities, with pressure impulses at cell centers.
struct WakeParams {
    step_data: vec4f,
    rolls: array<vec4f, 6>,
    region: vec4f,
    origin_y: vec4f,
    sources: array<vec4f, 16>,
    breakdown: vec4f,
    vent: vec4f,
    plume: vec4f,
}
@group(0) @binding(0) var<uniform> params: WakeParams;
@group(0) @binding(1) var<storage, read> coarse: array<vec4f>;
@group(0) @binding(2) var<storage, read> field: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(4) var<storage, read> pressure: array<f32>;
@group(0) @binding(5) var<storage, read_write> result: array<f32>;

@group(0) @binding(6) var<storage, read_write> vortices: array<vec4f>;

@group(0) @binding(7) var<storage, read> predicted: array<vec4f>;

fn grid_size() -> vec3i {
    return vec3i(256, 80, i32(params.origin_y.y));
}
const X = vec3i(1, 0, 0);
const Y = vec3i(0, 1, 0);
const Z = vec3i(0, 0, 1);

fn position(i: u32) -> vec3i {
    return vec3i(i32(i % 256u), i32(i / 256u % 80u), i32(i / 20480u));
}

fn index(p: vec3i) -> u32 {
    let q = clamp(p, vec3i(0), grid_size() - 1);
    return u32(q.x + 256 * (q.y + 80 * q.z));
}

fn interpolate(q: vec3f, parent: bool) -> vec4f {
    let low = vec3i(floor(q));
    let f = fract(q);
    var v = vec4f(0.);
    for (var k = 0; k < 8; k++) {
        let c = vec3i(k, k >> 1u, k >> 2u) & vec3i(1);
        let w = select(1. - f, f, c != vec3i(0));
        var sample: vec4f;
        if parent {
            let p = clamp(low + c, vec3i(0), vec3i(127));
            let j = u32(p.x + 128 * (p.y + 128 * p.z)) * 2u;
            sample = vec4f(coarse[j].xyz, coarse[j + 1u].y);
        } else {
            sample = field[index(low + c)];
        }
        v += w.x * w.y * w.z * sample;
    }
    return v;
}

// Average opposite MAC faces before differentiating. Each component
// of the curl then occupies the same cell as the transported heat.
fn centered(p: vec3i) -> vec3f {
    let minus = vec3f(field[index(p - X)].x, field[index(p - Y)].y, field[index(p - Z)].z);
    return 0.5 * (field[index(p)].xyz + minus);
}

fn gradient_at(p: vec3i, radius: i32) -> mat3x3f {
    let span = 2. * f32(radius) * params.step_data.xyz;
    let dx = (centered(p + radius * X) - centered(p - radius * X)) / span.x;
    let dy = (centered(p + radius * Y) - centered(p - radius * Y)) / span.y;
    let dz = (centered(p + radius * Z) - centered(p - radius * Z)) / span.z;
    return mat3x3f(dx, dy, dz);
}

fn rotation(g: mat3x3f) -> vec3f {
    return vec3f(g[1].z - g[2].y, g[2].x - g[0].z, g[0].y - g[1].x);
}

// Remove local expansion before evaluating vortex stretching. Splitting
// the gradient first cancels same-band products without injecting noise.
fn stretching(g: mat3x3f) -> vec3f {
    let omega = rotation(g);
    let mean = (g[0].x + g[1].y + g[2].z) / 3.;
    return 0.5 * ((g + transpose(g)) * omega) - mean * omega;
}

fn interaction(p: vec3i, fine: mat3x3f, broad: mat3x3f) -> vec3f {
    let mid = gradient_at(p, 2);
    let exchange = stretching(fine) - stretching(fine - mid)
        - stretching(mid - broad) - stretching(broad);
    let dt = params.step_data.w;
    let h = min(params.step_data.x, min(params.step_data.y, params.step_data.z));
    // Velocity potential in length squared / time. Limit the contribution
    // to a face displacement of 0.12 of the smallest cell per step.
    let omega = rotation(fine);
    // Keep only the turning component. On the open staggered stencil,
    // cell curl is the adjoint of the edge-averaged potential curl.
    let spin2 = dot(omega, omega);
    let turn = exchange - omega * (dot(exchange, omega) / max(spin2, 1e-12));
    let raw = params.breakdown.x * dt * (h * h) * turn;
    let limit = h * h * min(0.04 * sqrt(spin2), 0.03 / max(dt, 1e-8));
    let edge = min(p, grid_size() - 1 - p);
    let fade = smoothstep(1., 5., f32(min(edge.x, min(edge.y, edge.z))));
    return fade * raw * min(1., limit / max(length(raw), 1e-12));
}

@compute @workgroup_size(256)
fn curl(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let fine = gradient_at(p, 1);
    let broad = gradient_at(p, 4);
    let core = rotation(broad);
    let detail = rotation(fine) - core;
    // Large eddies tilt the residual, while small-scale strain turns the
    // core. Use both interactions to guide confinement before projection.
    let coupling = broad * detail + (fine - broad) * core;
    let limit = 0.35 * length(rotation(fine));
    let stretch = coupling * min(params.step_data.w, limit / max(length(coupling), 1e-8));
    let omega = core + 1.42 * detail + stretch;
    if params.breakdown.x > 0. {
        vortices[id.x] = vec4f(interaction(p, fine, broad), length(omega));
    } else {
        vortices[id.x] = vec4f(omega, length(omega));
    }
}

// Average cell potentials to positive edges. The same edge contributes
// to both neighboring face curls, so their discrete divergence cancels.
fn edge_potential(p: vec3i, a: vec3i, b: vec3i, axis: u32) -> f32 {
    return 0.25 * (vortices[index(p)][axis] + vortices[index(p + a)][axis]
        + vortices[index(p + b)][axis] + vortices[index(p + a + b)][axis]);
}

fn exchange_velocity(p: vec3i) -> vec3f {
    let h = params.step_data.xyz;
    let ax = edge_potential(p, Y, Z, 0u);
    let ay = edge_potential(p, Z, X, 1u);
    let az = edge_potential(p, X, Y, 2u);
    return vec3f(
        (az - edge_potential(p - Y, X, Y, 2u)) / h.y - (ay - edge_potential(p - Z, Z, X, 1u)) / h.z,
        (ax - edge_potential(p - Z, Y, Z, 0u)) / h.z - (az - edge_potential(p - X, X, Y, 2u)) / h.x,
        (ay - edge_potential(p - X, Z, X, 1u)) / h.x - (ax - edge_potential(p - Y, Y, Z, 0u)) / h.y
    );
}

// Restore circulation lost during semi-Lagrangian advection. Limit the
// displacement due to this correction to a fifth of a cell per tick.
fn confinement(p: vec3i) -> vec3f {
    let gradient = vec3f(
        vortices[index(p + X)].w - vortices[index(p - X)].w,
        vortices[index(p + Y)].w - vortices[index(p - Y)].w,
        vortices[index(p + Z)].w - vortices[index(p - Z)].w
    ) / params.step_data.xyz;
    let axis = gradient / max(length(gradient), 1e-6);
    let h = min(params.step_data.x, min(params.step_data.y, params.step_data.z));
    let impulse = 23. * params.step_data.w * h * cross(axis, vortices[index(p)].xyz);
    return impulse * min(1., 0.2 * h / max(1e-9, params.step_data.w * length(impulse)));
}

// Trace heat with the cell-centered flow.
// Store the predictor before adding forcing or confinement so the reverse
// trace measures only the local advection error.
fn trace_offset(p: vec3i, dt: f32) -> vec3f {
    let i = index(p);
    let minus = vec3f(field[index(p - X)].x, field[index(p - Y)].y, field[index(p - Z)].z);
    let flow = 0.5 * (minus + field[i].xyz);
    let h = dt / params.step_data.xyz;
    let mid = vec3f(p) - 0.5 * h * flow;
    let velocity = vec3f(
        interpolate(mid - vec3f(0.5, 0., 0.), false).x,
        interpolate(mid - vec3f(0., 0.5, 0.), false).y,
        interpolate(mid - vec3f(0., 0., 0.5), false).z
    );
    return -h * velocity;
}

// Departure points are traced from each individual staggered face.
// All arguments are in cell-center index coordinates.
fn velocity_at(q: vec3f) -> vec3f {
    return vec3f(
        interpolate(q - vec3f(0.5, 0., 0.), false).x,
        interpolate(q - vec3f(0., 0.5, 0.), false).y,
        interpolate(q - vec3f(0., 0., 0.5), false).z
    );
}

fn cubic(f: f32) -> vec4f {
    let f2 = f * f;
    let f3 = f2 * f;
    return vec4f(-0.5 * f + f2 - 0.5 * f3,
        1. - 2.5 * f2 + 1.5 * f3,
        0.5 * f + 2. * f2 - 1.5 * f3,
        0.5 * (f3 - f2));
}

fn transport_face(p: vec3i, axis: u32) -> f32 {
    if wall(index(p))[axis] == 0. {
        return 0.;
    }
    var offset = vec3f(0.);
    offset[axis] = 0.5;
    let face = vec3f(p) + offset;
    let h = params.step_data.w / params.step_data.xyz;
    let k1 = velocity_at(face);
    let k2 = velocity_at(face - 0.5 * h * k1);
    let k3 = velocity_at(face + h * (k1 - 2. * k2));
    let origin = vec3f(p) - h * (k1 + 4. * k2 + k3) / 6.;
    let base = vec3i(floor(origin));
    if any(base < vec3i(1)) || any(base + 2 >= grid_size()) {
        return interpolate(origin, false)[axis];
    }
    let f = fract(origin);
    let wx = cubic(f.x);
    let wy = cubic(f.y);
    let wz = cubic(f.z);
    var low = 1e20;
    var high = -1e20;
    var sum = 0.;
    var cut = false;
    for (var z = 0; z < 4; z++) {
        for (var y = 0; y < 4; y++) {
            let j = index(base + vec3i(-1, y - 1, z - 1));
            let row = vec4f(field[j][axis], field[j+1u][axis], field[j+2u][axis], field[j+3u][axis]);
            sum += wz[z] * wy[y] * dot(row, wx);
            if y > 0 && y < 3 && z > 0 && z < 3 {
                low = min(low, min(row.y, row.z));
                high = max(high, max(row.y, row.z));
                cut = cut || min(wall(j+1u)[axis], wall(j+2u)[axis]) < 1.;
            }
        }
    }
    if cut {
        return interpolate(origin, false)[axis];
    }
    return clamp(sum, low, high);
}

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let origin = vec3f(p) + trace_offset(p, params.step_data.w);
    dst[id.x] = vec4f(transport_face(p, 0u), transport_face(p, 1u),
        transport_face(p, 2u), interpolate(origin, false).w);
}

// Modified MacCormack for heat. Discard the correction near open boundaries and
// restrict each component to its original eight donors to prevent ringing.
fn corrected(p: vec3i) -> vec4f {
    let q = vec3f(p);
    let i = index(p);
    let previous = predicted[i];
    let origin = q + trace_offset(p, params.step_data.w);
    let back = q + trace_offset(p, -params.step_data.w);
    if any(min(origin, back) < vec3f(0.)) || any(max(origin, back) >= vec3f(grid_size() - 1)) {
        return previous;
    }
    let f = fract(back);
    var reconstructed = vec4f(0.);
    var low = vec4f(1e20);
    var high = vec4f(-1e20);
    for (var k = 0; k < 8; k++) {
        let c = vec3i(k, k >> 1u, k >> 2u) & vec3i(1);
        let w = select(1. - f, f, c != vec3i(0));
        reconstructed += w.x * w.y * w.z * predicted[index(vec3i(back) + c)];
        let donor = field[index(vec3i(origin) + c)];
        low = min(low, donor);
        high = max(high, donor);
    }
    let heat = clamp(previous.w + 0.5 * (field[i].w - reconstructed.w), low.w, high.w);
    return vec4f(previous.xyz, heat);
}

// Evaluate a potential at x/z cell corners. Opposite faces share
// corner values, so the two cross differences cancel in divergence.
fn potential(corner: vec3f) -> f32 {
    let spacing = params.step_data.xyz;
    let point = (corner + vec3f(0., 0.5, 0.)) * spacing + vec3f(0., 0., params.region.x);
    let depth = point.y - 40. * spacing.y;
    var psi = 0.;
    for (var k = 0u; k < 6u; k++) {
        let roll = params.rolls[k];
        if roll.w != 0. {
            var d = point.xz - roll.xy;
            if params.breakdown.y > 0. {
                // Spanwise displacement of the incoming shear layer. No
                // time-dependent random terms or extra vortex centers.
                let phase = depth / roll.z;
                d -= (params.breakdown.y * roll.z) * vec2f(
                    sin(3.1 * phase) + 0.22 * sin(7.7 * phase),
                    0.52 * sin(4.7 * phase + 0.7 * f32(k)));
            }
            let r2 = (dot(d, d) + 0.65 * depth * depth) / (roll.z * roll.z);
            psi += roll.w * roll.z * exp(-0.5 * r2);
        }
    }
    return psi;
}

// Positive vertical MAC face. Conserve the vertical impulse per horizontal
// slice above the inlet ramp as the entraining plume spreads. The subsequent
// pressure solve induces the compensating inflow in the surrounding air.
fn plume_acceleration(q: vec3f) -> f32 {
    if params.plume.w == 0. {
        return 0.;
    }
    let point = (q + vec3f(0.5, 0.5, 1.)) * params.step_data.xyz
        + vec3f(0., params.origin_y.x, params.region.x);
    let rise = point.z - params.vent.z;
    if rise <= 0. {
        return 0.;
    }
    let r = params.vent.w;
    let width = r + params.plume.z * rise;
    let d = (point.xy - params.vent.xy - params.plume.xy * rise) / width;
    let dilution = r / width;
    return params.plume.w * smoothstep(0., r, rise) * dilution * dilution * exp(-dot(d, d));
}

// Crosswind along X turns opposite sides of the plume in opposite
// senses. Sample an odd X potential on shared YZ edges. Its discrete
// curl folds the sheet in depth with no net vertical impulse in free air.
fn streamwise_edge(corner: vec3f) -> f32 {
    let p = (corner + vec3f(0.5, 0., 0.)) * params.step_data.xyz
        + vec3f(0., params.origin_y.x, params.region.x);
    let s = p.z - params.vent.z;
    let r = params.vent.w;
    let width = r + params.plume.z * max(0., s);
    let d = p.xy - params.vent.xy - params.plume.xy * s;
    let q = vec3f(d.x / (1.45 * width), d.y / (0.55 * width), (s - 1.55 * r) / (1.25 * r));
    return -d.y * smoothstep(0., r, s) * exp(-dot(q, q));
}

fn crosswind_pair(q: vec3f) -> vec3f {
    let strength = params.breakdown.z * params.plume.w;
    if strength == 0. {
        return vec3f(0.);
    }
    let corner = q + vec3f(0., 1., 1.);
    let top = streamwise_edge(corner);
    let v = (top - streamwise_edge(corner - vec3f(0., 0., 1.))) / params.step_data.z;
    let w = (streamwise_edge(corner - vec3f(0., 1., 0.)) - top) / params.step_data.y;
    return strength * vec3f(0., v, w);
}

fn local_drive(q: vec3f) -> vec4f {
    let corner = q + vec3f(1., 0., 1.);
    let high = potential(corner);
    let u = (potential(corner - vec3f(0., 0., 1.)) - high) / params.step_data.z;
    let w = (high - potential(corner - vec3f(1., 0., 0.))) / params.step_data.x;
    return vec4f(vec3f(u, 0., w + plume_acceleration(q)) + crosswind_pair(q), 0.);
}

@compute @workgroup_size(256)
fn advect(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = position(i);
    let q = vec3f(p);
    let scale = vec3f(0.5, 0.8, 128. * params.step_data.z / params.region.y);
    let center = (q + 0.5) * scale + vec3f(0., 32., 128. * params.region.x / params.region.y) - 0.5;
    // Interpolate each parent face in its own staggered coordinates.
    var driven = vec4f(0.);
    for (var k = 0u; k < 3u; k++) {
        var offset = vec3f(0.);
        offset[k] = 0.5 * (scale[k] - 1.);
        driven[k] = interpolate(center + offset, true)[k];
    }
    driven.w = interpolate(center, true).w;
    let ambient_speed = length(driven.xyz);
    let forcing = airflow(q);
    driven += vec4f(forcing.xyz, 0.);
    let margin = min(p, grid_size() - 1 - p);
    let distance = min(margin.x, min(margin.y, margin.z));
    let dt = params.step_data.w;
    if dt == 0. || distance == 0 {
        dst[i] = constrain(i, driven);
        return;
    }
    var previous = corrected(p);
    if params.breakdown.x == 0. {
        previous += vec4f(params.origin_y.w * confinement(p), 0.);
    }
    // Keep small eddies alive between parent updates. Quiescent gas
    // and the open boundary still use the original relaxation.
    let swirl = smoothstep(4., 42., vortices[i].w);
    let fade = smoothstep(0., 6., f32(distance));
    let retain = exp(-dt * mix(24., 11., swirl)) * fade;
    var relaxed = mix(driven, previous, retain);
    if forcing.w > 0. {
        // Let shed vorticity travel beyond the inlet slab. Preserve
        // the original scalar coupling and free boundary treatment.
        // Ambient advection supplies fresh momentum over an inlet
        // radius. Avoid relaxing the jet into its own forcing mask.
        let turnover = clamp(ambient_speed / forcing.w, 3., 24.);
        let keep = exp(-dt * turnover * mix(1., 0.5, swirl)) * fade;
        relaxed = vec4f(mix(driven.xyz, previous.xyz, keep), relaxed.w);
    }
    if params.breakdown.x > 0. {
        relaxed += vec4f(exchange_velocity(p), 0.);
    }
    dst[i] = constrain(i, relaxed + (dt * fade) * local_drive(q));
}

@compute @workgroup_size(256)
fn divergence(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let minus = vec3f(field[index(p - X)].x, field[index(p - Y)].y, field[index(p - Z)].z);
    let flux = wall(id.x).xyz * field[id.x].xyz - minus_area(p) * minus;
    let div = dot(flux, 1. / params.step_data.xyz);
    let exterior = any(p == vec3i(0)) || any(p == grid_size() - 1);
    result[id.x] = select(-div, 0., exterior);
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let high = vec3f(pressure[index(p + X)], pressure[index(p + Y)], pressure[index(p + Z)]);
    let gradient = (high - pressure[id.x]) / params.step_data.xyz;
    let u = select(vec3f(0.), field[id.x].xyz - gradient, wall(id.x).xyz > vec3f(0.));
    dst[id.x] = vec4f(u, field[id.x].w);
}
