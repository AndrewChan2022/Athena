// Hybrid vortex-in-cell correction for the wake. Positions use cell-center
// coordinates, velocity and gradient use physical solver units.
struct Vorton {
    q: vec3f,
    valid: f32,
    omega: vec3f,
    pad: f32,
}

struct Deposit {
    x: atomic<i32>,
    y: atomic<i32>,
    z: atomic<i32>,
    weight: atomic<i32>,
}

struct Coupling {
    // Return rate, relaxation rate, screening length (fine cells), reserved.
    rates: vec4f,
}

@group(0) @binding(9) var<storage, read_write> particles: array<Vorton>;
@group(0) @binding(10) var<storage, read_write> sums: array<Deposit>;
@group(0) @binding(11) var<uniform> coupling: Coupling;

fn coarse_size() -> vec3i {
    return (grid_size() + 1) / 2;
}

fn coarse_position(i: u32) -> vec3i {
    return vec3i(i32(i % 128u), i32(i / 128u % 40u), i32(i / 5120u));
}

fn coarse_index(p: vec3i) -> u32 {
    let q = clamp(p, vec3i(0), coarse_size() - 1);
    return u32(q.x + 128 * (q.y + 40 * q.z));
}

fn open_center(q: vec3f) -> bool {
    let p = vec3i(floor(q + 0.5));
    if any(p < vec3i(1)) || any(p >= grid_size() - 1) {
        return false;
    }
    return all(min(wall(index(p)).xyz, minus_area(p)) > vec3f(0.));
}

// March in half-cell increments. A blocked or unreasonably long step
// retires the particle rather than allowing it to cross a thin obstacle.
fn clear_path(a: vec3f, b: vec3f) -> bool {
    let extent = abs(b - a);
    let steps = max(1, i32(ceil(2. * max(extent.x, max(extent.y, extent.z)))));
    if steps > 32 {
        return false;
    }
    for (var k = 1; k <= steps; k++) {
        if !open_center(mix(a, b, f32(k) / f32(steps))) {
            return false;
        }
    }
    return true;
}

fn offsets(k: i32) -> vec3i {
    return vec3i(k, k >> 1u, k >> 2u) & vec3i(1);
}

fn hat(f: vec3f, offset: vec3i) -> f32 {
    let w = select(1. - f, f, offset != vec3i(0));
    return w.x * w.y * w.z;
}

// Quantize the cumulative CIC weights. The final tap takes the remainder
// so every particle deposits its entire quantized residual, even on a tie.
fn scatter(q: vec3f, residual: vec3f) {
    let r = (q - 0.5) * 0.5;
    let base = vec3i(floor(r));
    let total = vec4f(clamp(residual * 16., vec3f(-2048.), vec3f(2048.)), 2048.);
    var last = vec4i(0);
    var cumulative = 0.;
    for (var k = 0; k < 8; k++) {
        let o = offsets(k);
        cumulative += hat(fract(r), o);
        let upto = vec4i(round(total * select(cumulative, 1., k == 7)));
        let part = upto - last;
        last = upto;
        let j = coarse_index(base + o);
        atomicAdd(&sums[j].x, part.x);
        atomicAdd(&sums[j].y, part.y);
        atomicAdd(&sums[j].z, part.z);
        atomicAdd(&sums[j].weight, part.w);
    }
}

// Read old projected velocity from field and this tick's provisional curl
// from predicted. Particle volume stays fixed under incompressible transport.
@compute @workgroup_size(256)
fn carry_vorticity(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    var particle = particles[i];
    if particle.valid == 0. {
        let seed = vec3f(coarse_position(i) * 2) + 0.5;
        if !open_center(seed) {
            return;
        }
        particle = Vorton(seed, 1., rotation(gradient_at(vec3i(seed), 1)), 0.);
    }
    let h = params.step_data.w;
    let travel = h / params.step_data.xyz;
    let mid = particle.q + 0.5 * travel * velocity_at(particle.q);
    let q = particle.q + travel * velocity_at(mid);
    if !clear_path(particle.q, mid) || !clear_path(mid, q) {
        particles[i].valid = 0.;
        return;
    }
    // Frozen midpoint gradient, second-order Taylor step for d(omega)/dt.
    // Limit deformation per tick, without normalizing away stretching.
    let g = gradient_at(vec3i(floor(mid + 0.5)), 1);
    let dt = min(h, 0.25 / max(sqrt(norm_sq(g)), 1e-8));
    let derivative = g * particle.omega;
    let moved = particle.omega + dt * (g * (particle.omega + (0.5 * dt) * derivative));
    let p = vec3i(floor(q));
    var grid = vec3f(0.);
    for (var k = 0; k < 8; k++) {
        let o = offsets(k);
        grid += hat(fract(q), o) * predicted[index(p + o)].xyz;
    }
    let delta = moved - grid;
    let bounded = delta * min(1., 128. / max(length(delta), 1e-8));
    scatter(q, bounded);
    let memory = exp(-coupling.rates.y * h);
    particles[i] = Vorton(q, 1., grid + memory * bounded, 0.);
}

@compute @workgroup_size(256)
fn resolved_spin(@builtin(global_invocation_id) id: vec3u) {
    dst[id.x] = vec4f(rotation(gradient_at(position(id.x), 1)), 0.);
}

fn core_sq() -> f32 {
    let h = params.step_data.xyz;
    let core = coupling.rates.z * pow(h.x * h.y * h.z, 1. / 3.);
    return core * core;
}

// Screened vector Poisson solve on the particle mesh. One invocation per
// coarse cell, homogeneous Dirichlet potential on the outside layer.
@compute @workgroup_size(256)
fn relax_potential(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = coarse_position(i);
    if any(p == vec3i(0)) || any(p == coarse_size() - 1) {
        dst[i] = vec4f(0.);
        return;
    }
    let weight = f32(atomicLoad(&sums[i].weight)) / 2048.;
    let residual = vec3f(f32(atomicLoad(&sums[i].x)), f32(atomicLoad(&sums[i].y)),
        f32(atomicLoad(&sums[i].z))) / (16. * max(1., weight));
    let h = 2. * params.step_data.xyz;
    let w = 1. / (h * h);
    let neighbors = w.x * (field[i - 1u] + field[i + 1u])
        + w.y * (field[i - 128u] + field[i + 128u])
        + w.z * (field[i - 5120u] + field[i + 5120u]);
    let diagonal = 1. / core_sq() + 2. * (w.x + w.y + w.z);
    dst[i] = vec4f((neighbors.xyz + residual) / diagonal, 0.);
}

// Interpolate A to the positive corner of each cell. Suppress potential
// inside solid regions. Projection handles the remaining cut-face imbalance.
@compute @workgroup_size(256)
fn corner_potential(@builtin(global_invocation_id) id: vec3u) {
    let p = position(id.x);
    let q = 0.5 * vec3f(p);
    let base = vec3i(floor(q));
    var value = vec3f(0.);
    for (var k = 0; k < 8; k++) {
        let o = offsets(k);
        value += hat(fract(q), o) * field[coarse_index(base + o)].xyz;
    }
    let fraction = 1. - exp(-coupling.rates.x * params.step_data.w);
    let valid = all(wall(id.x).xyz > vec3f(0.));
    dst[id.x] = vec4f(select(vec3f(0.), fraction * value, valid), 0.);
}

// Stokes' theorem on each MAC face. Opposite oriented edges cancel
// exactly in the discrete divergence in the interior of an open grid.
@compute @workgroup_size(256)
fn apply_circulation(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = position(i);
    let a = predicted[i].xyz;
    let x = predicted[index(p - X)].xyz;
    let y = predicted[index(p - Y)].xyz;
    let z = predicted[index(p - Z)].xyz;
    let xy = predicted[index(p - X - Y)].xyz;
    let xz = predicted[index(p - X - Z)].xyz;
    let yz = predicted[index(p - Y - Z)].xyz;
    let inv = 0.5 / params.step_data.xyz;
    let correction = vec3f(
        (a.z + z.z - y.z - yz.z) * inv.y - (a.y + y.y - z.y - yz.y) * inv.z,
        (a.x + x.x - z.x - xz.x) * inv.z - (a.z + z.z - x.z - xz.z) * inv.x,
        (a.y + y.y - x.y - xy.y) * inv.x - (a.x + x.x - y.x - xy.x) * inv.y
    );
    let velocity = select(vec3f(0.), field[i].xyz + correction, wall(i).xyz > vec3f(0.));
    dst[i] = vec4f(velocity, field[i].w);
}

// Optional massless dye. The seed rows store domain position and release
// time relative to the start of the wake. No loading into the gas or mist.
@compute @workgroup_size(256)
fn trace_dye(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&dst) {
        return;
    }
    let seed = predicted[id.x];
    let age = params.region.z - seed.w;
    let origin = vec3f(0., params.origin_y.x, params.region.x);
    let h = params.step_data.xyz;
    if params.step_data.w == 0. || age < 0. {
        dst[id.x] = vec4f(seed.xyz, 0.);
        return;
    }
    var dye = dst[id.x];
    if dye.w < 0. {
        return;
    }
    let a = (dye.xyz - origin) / h - 0.5;
    let travel = min(age, params.step_data.w) / h;
    let mid = a + 0.5 * travel * velocity_at(a);
    let b = a + travel * velocity_at(mid);
    if !clear_path(a, mid) || !clear_path(mid, b) {
        dst[id.x].w = -1.;
        return;
    }
    dst[id.x] = vec4f(origin + (b + 0.5) * h, 1.);
}
