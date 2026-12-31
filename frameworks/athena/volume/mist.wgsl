// Advect the optical residue of the wick. Positions are in gas units.
struct Params {
    tip: vec3f,
    dt: f32,
    span: vec3f,
    tick: f32,
    fraction: f32,
    extinction: f32,
    crossflow: f32,
    vent_lift: f32,
    vertical: vec4f,
    condensation: vec4f,
    sheet: vec4f,
}

struct Marker {
    start: vec3f,
    age: f32,
    end: vec3f,
    mass: f32,
    // Previous and current condensed fractions, excess heat, birth delay.
    state: vec4f,
    old_diag: vec4f,
    old_off: vec4f,
    diag: vec4f,
    off: vec4f,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> gas: array<vec4f>;
@group(0) @binding(2) var<storage, read> wick: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> markers: array<Marker>;
@group(0) @binding(4) var<storage, read_write> density: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> base: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(7) var<storage, read_write> majorant: atomic<u32>;

const SIZE = vec3u(320u, 64u, 192u);
const N = SIZE.x * SIZE.y * SIZE.z;
const OPTICAL = N + 1u + N / 512u;
const OLD_OPTICAL = 128u * 128u * 128u + 4097u;
const FIXED = 2097152.;
const BATCH = 4096u;
@group(0) @binding(8) var<storage, read> wake: array<vec4f>;
@group(0) @binding(9) var<storage, read> population: array<vec4f>;
// Opposite child offsets (gas units) and split strength at both shutter endpoints.
struct Branch {
    previous: vec4f,
    current: vec4f,
    old_bend: vec4f,
    bend: vec4f,
}
@group(0) @binding(10) var<storage, read_write> branches: array<Branch>;
struct Wall {
    anchor: vec4f,
    data: vec4f,
}
@group(0) @binding(11) var<storage, read> walls: array<Wall>;

fn clearance(p: vec3f) -> f32 {
    var distance = 1e20;
    for (var k = 0u; k < arrayLength(&walls); k++) {
        let wall = walls[k];
        let q = p - wall.anchor.xyz;
        if wall.anchor.w == 1. {
            distance = min(distance, dot(q, wall.data.xyz));
        } else if wall.anchor.w == 2. {
            distance = min(distance, length(q) - wall.data.x);
        } else if wall.anchor.w == 3. {
            let d = vec2f(length(q.xy) - wall.data.x, max(-q.z, q.z - wall.data.y));
            distance = min(distance, length(max(d, vec2f(0.))) + min(0., max(d.x, d.y)));
        }
    }
    return distance;
}

// Backtrace interpolation can carry a parcel across a thin obstacle even
// when every blocked face has zero flux. Bound travel by signed distance.
fn advance_free(p: vec3f, step: vec3f) -> vec3f {
    let span = length(step);
    var travel = 0.;
    for (var k = 0u; k < 8u; k++) {
        let at = p + step * (travel / max(span, 1e-10));
        let safe = clearance(at);
        if safe >= span - travel {
            return p + step;
        }
        if safe < 1e-6 {
            return at;
        }
        travel += safe;
    }
    return p + step * (travel / max(span, 1e-10));
}

const IDENTITY = mat3x3f(vec3f(1.,0.,0.), vec3f(0.,1.,0.), vec3f(0.,0.,1.));
fn wake_size() -> vec3i {
    return vec3i(256, 80, i32(params.vertical.z));
}


// Concentration for the next refinement decision, independent of shutter
// sample count. Marker inventory is untouched. At most 2^20 live markers.
@group(0) @binding(12) var<storage, read_write> concentration: array<atomic<u32>>;
@group(0) @binding(13) var<storage, read> block_map: array<u32>;
@group(0) @binding(14) var<storage, read> children: array<vec4f>;

@compute @workgroup_size(128)
fn measure_mist(@builtin(global_invocation_id) id: vec3u) {
    let m = markers[id.x];
    if m.mass <= 0. {
        return;
    }
    let q = vec3i(floor(vec3f(m.end.x * 256. / params.span.x,
        m.end.y * 160. / params.span.y - 40., (m.end.z - params.vertical.x) / params.vertical.y)));
    if any(q < vec3i(0)) || any(q >= wake_size()) {
        return;
    }
    let index = u32(q.x + 256 * (q.y + 80 * q.z));
    let amount = m.mass * m.state.y * exp(-0.51 * m.age);
    let units = u32(clamp(round(amount * 68719476736.), 0., 2048.));
    atomicAdd(&concentration[index], units);
}

fn child_sample(q: vec3f, axis: u32, parent: f32) -> f32 {
    var v = 2. * q + 0.5;
    if axis < 3u {
        v[axis] -= 0.5;
    }
    let lo = vec3i(floor(v));
    if any(lo < vec3i(0)) || any(lo + 1 >= 2 * wake_size()) {
        return parent;
    }
    var sum = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let fine = lo + vec3i(c);
        let p = fine / 2;
        let block = p / 4;
        let slot = block_map[u32(block.x + 64 * (block.y + 20 * block.z))];
        if slot == 0u {
            return parent;
        }
        let a = p & vec3i(3);
        let b = fine & vec3i(1);
        let i = (slot - 1u) * 512u + u32(8 * (a.x + 4 * a.y + 16 * a.z) + b.x + 2 * b.y + 4 * b.z);
        let row = children[i];
        if row.w < 0. {
            return parent;
        }
        sum += weight(fract(v),c) * row[axis];
    }
    return sum;
}

fn coord(i: u32, size: vec3u) -> vec3u {
    return vec3u(i % size.x, (i / size.x) % size.y, i / (size.x * size.y));
}

fn address(q: vec3u) -> u32 {
    return q.x + SIZE.x * (q.y + SIZE.y * q.z);
}

fn corner(i: u32) -> vec3u {
    return vec3u(i, i >> 1u, i >> 2u) & vec3u(1u);
}

fn weight(f: vec3f, c: vec3u) -> f32 {
    let w = select(1. - f, f, c != vec3u(0u));
    return w.x * w.y * w.z;
}

// Transfer both phases to the same lattice. CIC scatter and gather
// use identical weights. All phase changes occur on the markers.
const MIX_SIZE = vec3u(80u, 32u, 48u);
const MIX_FIXED = 137438953472.;

fn mix_cell(q: vec3i) -> u32 {
    let p = vec3u(clamp(q, vec3i(0), vec3i(MIX_SIZE) - 1));
    return p.x + MIX_SIZE.x * (p.y + MIX_SIZE.y * p.z);
}

@compute @workgroup_size(128)
fn gather_mass(@builtin(global_invocation_id) id: vec3u) {
    let marker = markers[id.x];
    if marker.mass <= 0. || id.x / BATCH == u32(params.tick) % (arrayLength(&markers) / BATCH) {
        return;
    }
    let q = marker.end * vec3f(MIX_SIZE) / params.span - 0.5;
    let units = round(marker.mass * MIX_FIXED);
    var accumulated = 0.;
    var sent = 0u;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        accumulated += weight(fract(q), c);
        let subtotal = u32(round(units * min(1., accumulated)));
        let cell = mix_cell(vec3i(floor(q)) + vec3i(c));
        atomicAdd(&density[cell], subtotal - sent);
        sent = subtotal;
    }
}

@compute @workgroup_size(128)
fn saturation(@builtin(global_invocation_id) id: vec3u) {
    let marker = markers[id.x];
    if marker.mass <= 0. {
        return;
    }
    let dx = params.span / vec3f(MIX_SIZE);
    let q = marker.end * vec3f(MIX_SIZE) / params.span - 0.5;
    var mass = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let cell = mix_cell(vec3i(floor(q)) + vec3i(c));
        mass += weight(fract(q), c) * f32(atomicLoad(&density[cell]));
    }
    let concentration = mass / (MIX_FIXED * dx.x * dx.y * dx.z);
    // Scratch consumed by integrate in this step only. Never overwrite
    // current drift, deformation or either optical endpoint.
    markers[id.x].old_off.w = saturate(1. - params.sheet.w / max(concentration, 1e-20));
}

fn source_index(q: vec3u) -> u32 {
    let p = min(q, vec3u(127u));
    return p.x + 128u * (p.y + 128u * p.z);
}

fn face(p: vec3f, axis: u32) -> f32 {
    var q = p;
    q[axis] -= 0.5;
    q = clamp(q, vec3f(0.), vec3f(127.));
    var value = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        value += weight(fract(q), c) * gas[2u * source_index(vec3u(q) + c)][axis];
    }
    return value;
}

// Use the projected face field at both midpoint stages. Jet spreading,
// turbulent momentum exchange and roll-up take place before projection.
fn refined(q: vec3f, axis: u32) -> f32 {
    var v = q;
    if axis < 3u {
        v[axis] -= 0.5;
    }
    var sum = 0.;
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let p = clamp(vec3i(floor(v)) + vec3i(c), vec3i(0), wake_size() - 1);
        let i = u32(p.x + 256 * (p.y + 80 * p.z));
        sum += weight(fract(v), c) * wake[i][axis];
    }
    if arrayLength(&block_map) > 1u {
        return child_sample(q, axis, sum);
    }
    return sum;
}

fn flow_at(p: vec3f) -> vec4f {
    let uvw = p / params.span;
    let q = 128. * uvw - 0.5;
    let v = vec3f(uvw.x * 256., (uvw.y - 0.25) * 160.,
        (p.z - params.vertical.x) / params.vertical.y) - 0.5;
    let edge = min(v, vec3f(wake_size()) - 1. - v);
    let blend = smoothstep(0., 5., min(edge.x, min(edge.y, edge.z)));
    var flow = vec4f(0.);
    if blend < 1. {
        let j = source_index(vec3u(max(q + 0.5, vec3f(0.))));
        flow = vec4f(face(q, 0u), face(q, 1u), face(q, 2u), gas[2u * j + 1u].y);
    }
    if blend > 0. {
        let fine = vec4f(refined(v, 0u), refined(v, 1u), refined(v, 2u), refined(v, 3u));
        flow = mix(flow, fine, blend);
    }
    let slip = params.crossflow * (1. - smoothstep(0.2, 0.8, params.tip.x - p.x));
    return flow + vec4f(slip, 0., 0., 0.);
}

// Vapor and suspended condensate share one fixed tracer inventory.
// A first order relaxation accounts for cooling and re-evaporation.
fn equilibrate(old: f32, heat: f32, h: f32, limit: f32) -> f32 {
    let liquid = min(limit, 1. - smoothstep(0.14, 0.88, heat));
    // A newly vented parcel has fewer droplet nuclei. Recover the
    // mature growth rate as the condensed fraction increases.
    let growth = mix(params.condensation.y, 28., smoothstep(0.05, 0.50, old));
    let rate = select(growth, 58., liquid < old);
    return mix(old, liquid, 1. - exp(-rate * h));
}

// Transport the symmetric, trace-free part of the local strain history.
// Rotate it with the flow and relax to an isotropic kernel in quiet air.
fn unpack_shape(diag: vec3f, off: vec3f) -> mat3x3f {
    return mat3x3f(vec3f(diag.x, off.x, off.y), vec3f(off.x, diag.y, off.z), vec3f(off.y, off.z, diag.z));
}

fn local_velocity(q: vec3i) -> vec3f {
    let p = clamp(q, vec3i(0), wake_size() - 1);
    return wake[u32(p.x + 256 * (p.y + 80 * p.z))].xyz;
}

// Reuse the gradient already sampled for marker deformation.
fn deform(mid: vec3f, h: f32, history: mat3x3f, strain: ptr<function, f32>) -> mat3x3f {
    let cells = vec3f(256., 160., params.span.z / params.vertical.y);
    let v = (mid - vec3f(0., params.span.y * 0.25, params.vertical.x)) * cells / params.span;
    let q = vec3i(floor(v));
    let decay = exp(-h * 12.);
    if any(q < vec3i(2)) || any(q >= wake_size() - 2) {
        return history * decay;
    }
    let inv = 0.5 * cells / params.span;
    let dx = (local_velocity(q + vec3i(1,0,0)) - local_velocity(q - vec3i(1,0,0))) * inv.x;
    let dy = (local_velocity(q + vec3i(0,1,0)) - local_velocity(q - vec3i(0,1,0))) * inv.y;
    let dz = (local_velocity(q + vec3i(0,0,1)) - local_velocity(q - vec3i(0,0,1))) * inv.z;
    let gradient = mat3x3f(dx, dy, dz);
    let spin = (gradient - transpose(gradient)) * 0.5;
    let shear = (gradient + transpose(gradient)) * 0.5 - IDENTITY * ((dx.x + dy.y + dz.z) / 3.);
    *strain = sqrt(2. * (dot(shear[0],shear[0]) + dot(shear[1],shear[1]) + dot(shear[2],shear[2])));
    let next = history * decay + (shear + spin * history - history * spin) * h;
    let norm = sqrt(dot(next[0], next[0]) + dot(next[1], next[1]) + dot(next[2], next[2]));
    return next * min(1., 0.48 / max(norm, 1e-8));
}

fn tap(k: u32) -> vec3i {
    return vec3i(vec3u(k, k >> 2u, k >> 4u) & vec3u(3u)) - 1;
}

fn support(metric: mat3x3f, offset: vec3f) -> f32 {
    // The minimum eigenvalue is at least 1 - 0.48. Radius stays below
    // two cells even at maximum extension. The kernel has a smooth edge.
    let weight = max(0., 1. - dot(offset, metric * offset) / (1.43 * 1.43));
    return weight * weight * weight;
}

// A symmetric pair resolves the expanding tangent of a compressed sheet.
// Track the material axis between ticks so eigenvector sign changes cannot
// exchange the two trajectories during shutter interpolation.
fn refine_sheet(mid: vec3f, velocity: vec3f, h: f32, shape: mat3x3f,
                old: vec4f, bend: ptr<function, vec3f>) -> vec4f {
    let norm = sqrt(dot(shape[0], shape[0]) + dot(shape[1], shape[1]) + dot(shape[2], shape[2]));
    let demand = smoothstep(0.19, 0.44, norm);
    let rate = select(24., 65., demand > old.w);
    let strength = mix(old.w, demand, 1. - exp(-rate * h));
    if strength < 0.003 {
        *bend = vec3f(0.);
        return vec4f(0.);
    }
    let stretch = IDENTITY + 2. * shape;
    var axis = old.xyz;
    if old.w == 0. {
        axis = stretch[0];
        if dot(stretch[1], stretch[1]) > dot(axis, axis) {
            axis = stretch[1];
        }
        if dot(stretch[2], stretch[2]) > dot(axis, axis) {
            axis = stretch[2];
        }
    }
    for (var k = 0u; k < 3u; k++) {
        axis = normalize(stretch * axis);
    }
    let scale = vec3f(SIZE) / params.span;
    let extent = axis * (0.61 / length(axis * scale));
    var delta = extent;
    if old.w > 0. {
        // Advect the two satellites through distinct velocities, removing
        // common translation. Relax their spacing toward one cell apart.
        let left = flow_at(mid - old.xyz).xyz;
        let right = flow_at(mid + old.xyz).xyz;
        // Even part of the velocity difference bends the material line.
        // The odd part stretches it. Remove tangential reparameterization.
        if params.sheet.z > 0. {
            let bow = exp(-28. * h) * (*bend) + (h * params.sheet.z) * (0.5 * (left + right) - velocity);
            let normal = bow - axis * dot(axis, bow);
            *bend = normal * min(1., 0.42 / max(length(normal * scale), 1e-7));
        } else {
            *bend = vec3f(0.);
        }
        delta = mix(old.xyz + 0.5 * h * (right - left), extent, 1. - exp(-48. * h));
        if dot(delta, old.xyz) <= 0. {
            delta = extent;
        }
        delta *= min(1., 0.84 / max(length(delta * scale), 1e-7));
    }
    return vec4f(delta, strength);
}

// Apply a bounded square root of the local diffusion tensor. The
// deformation history is symmetric with Frobenius norm at most 0.48.
// Normalize the trace of the covariance, never the random sample.
fn sheet_noise(shape: mat3x3f, noise: vec3f) -> vec3f {
    if params.condensation.w == 0. {
        return noise;
    }
    let root = IDENTITY + (2. * params.condensation.w) * shape;
    let trace = dot(root[0], root[0]) + dot(root[1], root[1]) + dot(root[2], root[2]);
    return (root * noise) * sqrt(3. / max(trace, 1e-8));
}

// Reproducible, zero-mean, unit-variance innovations. Adjacent marker
// pairs receive opposite draws. Only gas tick and marker slot enter.
fn innovation(slot: u32, tick: u32) -> vec3f {
    var n = vec3u((slot >> 1u) + tick * 0x9e3779b9u) + vec3u(1u, 0x74a928adu, 0x926c2139u);
    n = (n ^ (n >> vec3u(16u))) * 0x7feb352du;
    n = (n ^ (n >> vec3u(15u))) * 0x846ca68bu;
    n ^= n >> vec3u(16u);
    let direction = select(-1., 1., (slot & 1u) == 0u);
    return direction * 3.4641016 * ((vec3f(n >> vec3u(8u)) + 0.5) / 16777216. - 0.5);
}

@compute @workgroup_size(128)
fn integrate(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    var particle = markers[i];
    var h = params.dt;
    if i / BATCH == u32(params.tick) % (arrayLength(&markers) / BATCH) {
        // Gaussian vent, integrated with a stratified disk and a staggered
        // birth time. The support integral is pi^(3/2) * (radius/4)^3.
        let mass = wick[2].w * h * 0.000059291 / f32(BATCH) * params.vertical.w;
        if mass <= 0. {
            markers[i].mass = 0.;
            return;
        }
        let j = f32(i % BATCH);
        let u = fract((j + 0.5) / f32(BATCH) + fract(params.tick * 0.75487767));
        let r = 0.034 * sqrt(-log(max(1. - u, 0.000001)));
        let theta = 2.399963 * j + params.tick * 0.47;
        let y = 3.35 * r * cos(theta);
        var z = 0.77 * r * sin(theta);
        if params.sheet.x > 0. {
            // Two shear layers emerge on opposite sides of the wet tip.
            // Map the original samples without spawning or deleting markers.
            let side = select(-1., 1., z >= 0.);
            z = mix(z, 0.021 * side + 0.18 * z, params.sheet.x);
            z += 0.16 * params.sheet.y * y;
        }
        let origin = params.tip + vec3f(0., y, params.vent_lift + wick[3].x + z);
        h *= fract((j + 0.5) * 0.41421356);
        let heat = clamp((wick[1].y - 293.) / 480., 0., 1.);
        particle = Marker(origin, 0., origin, mass, vec4f(params.condensation.xx, heat, params.dt - h),
            vec4f(0.), vec4f(0.), vec4f(0.), vec4f(0.));
    }
    if particle.mass <= 0. {
        return;
    }
    let a = particle.end;
    let mid = a + 0.5 * h * flow_at(a).xyz;
    let flow = flow_at(mid);
    let heat = mix(particle.state.z, max(0., flow.w), 1. - exp(-h * 24.));
    let limit = select(1., particle.old_off.w, params.sheet.w > 0. && particle.age > 0.);
    let liquid = equilibrate(particle.state.y, heat, h, limit);
    var strain = 0.;
    let shape = deform(mid, h, unpack_shape(particle.diag.xyz, particle.off.xyz), &strain);
    // Spare W components store a persistent unresolved velocity in gas
    // units per second. Optical reconstruction only consumes XYZ.
    let old = vec3f(particle.diag.w, particle.off.w, particle.old_diag.w);
    var drift = vec3f(0.);
    if params.condensation.z > 0. {
        let spacing = vec3f(params.span.x / 256., params.span.y / 160., params.vertical.y);
        let width = pow(spacing.x * spacing.y * spacing.z, 1. / 3.);
        let sigma = params.condensation.z * min(0.85, width * strain);
        let memory = exp(-h / 0.040);
        let noise = sheet_noise(shape, innovation(i, u32(params.tick)));
        drift = memory * old + sigma * sqrt(max(0., 1. - memory * memory)) * noise;
    }
    let b = advance_free(a, h * (flow.xyz + 0.5 * (old + drift)));
    if any(b < vec3f(0.)) || any(b >= params.span) {
        markers[i].mass = 0.;
        return;
    }
    let state = vec4f(particle.state.y, liquid, heat, params.dt - h);
    var previous = branches[i].current;
    var old_bend = branches[i].bend;
    if particle.age == 0. {
        previous = vec4f(0.);
        old_bend = vec4f(0.);
    }
    var bend = old_bend.xyz;
    let next = refine_sheet(mid, flow.xyz, h, shape, previous, &bend);
    branches[i] = Branch(previous, next, old_bend, vec4f(bend, params.sheet.x));
    let diag = vec4f(shape[0].x, shape[1].y, shape[2].z, 0.);
    let off = vec4f(shape[0].y, shape[0].z, shape[1].z, 0.);
    markers[i] = Marker(a, particle.age + h, b, particle.mass, state,
        vec4f(particle.diag.xyz, drift.z), particle.off, vec4f(diag.xyz, drift.x), vec4f(off.xyz, drift.y));
}

fn splat(q: vec3f, metric: mat3x3f, amount: f32, response: vec4f) {
    let low = vec3i(floor(q));
    let f = fract(q);
    var total = 0.;
    for (var k = 0u; k < 64u; k++) {
        total += support(metric, vec3f(tap(k)) - f);
    }
    // Normalize before clipping the domain. Only the portion of a kernel
    // beyond an open boundary can lose mass. Quantize cumulative sums.
    var cumulative = 0.;
    var sent = 0u;
    var accumulated = vec4u(0u);
    for (var k = 0u; k < 64u; k++) {
        let c = tap(k);
        let w = support(metric, vec3f(c) - f);
        if w == 0. {
            continue;
        }
        let v = low + c;
        cumulative += w;
        let mass = amount * min(cumulative / total, 1.);
        let subtotal = u32(round(mass));
        let bands = vec4u(round(response * mass));
        if all(v >= vec3i(0)) && all(v < vec3i(SIZE)) {
            let j = address(vec3u(v));
            atomicAdd(&density[j], subtotal - sent);
            for (var channel = 0u; channel < 4u; channel++) {
                atomicAdd(&density[(channel + 1u) * N + j], bands[channel] - accumulated[channel]);
            }
        }
        sent = subtotal;
        accumulated = bands;
    }
}

@compute @workgroup_size(128)
fn deposit(@builtin(global_invocation_id) id: vec3u) {
    let marker = markers[id.x];
    let age = marker.age - (1. - params.fraction) * params.dt;
    if marker.mass <= 0. || age <= 0. {
        return;
    }
    let fraction = saturate((params.fraction * params.dt - marker.state.w) / max(params.dt - marker.state.w, 1e-9));
    let p = mix(marker.start, marker.end, fraction);
    let liquid = mix(marker.state.x, marker.state.y, fraction);
    let q = p * vec3f(SIZE) / params.span - 0.5;
    let dx = params.span / vec3f(SIZE);
    let lifetime = 1. - smoothstep(0.78, 1.30, age);
    let signal = marker.mass * liquid * lifetime * exp(-0.51 * age) / (dx.x * dx.y * dx.z);
    let diag = mix(marker.old_diag.xyz, marker.diag.xyz, fraction);
    let off = mix(marker.old_off.xyz, marker.off.xyz, fraction);
    let strain = unpack_shape(diag, off);
    var metric = IDENTITY - strain;
    // Mix cross-sections, not particle sizes. A newly condensed sheet
    // crossing an old one contributes its own spectrum and phase moment.
    let row = 64. * saturate(liquid);
    let lut = mix(population[u32(row)], population[min(u32(row) + 1u, 64u)], fract(row));
    let response = vec4f(lut.rgb, lut.a * dot(lut.rgb, vec3f(1. / 3.)));
    let branch = branches[id.x];
    let split = mix(branch.previous, branch.current, fraction);
    let delta = split.xyz / dx;
    let curve = mix(branch.old_bend, branch.bend, fraction);
    if curve.w > 0. {
        // A positive-semidefinite metric increment narrows the kernel
        // along compression while retaining support along the tangent.
        let normal = IDENTITY * 0.48 - strain;
        metric += (0.48 * curve.w) * (normal * normal);
    }
    let amount = round(FIXED * signal);
    let side = round(0.32 * split.w * amount);
    let count = select(1u, 3u, side > 0.);
    let centroid = 2. * side / max(1., amount);
    let bend = curve.xyz / dx;
    // Split integer mass before normalizing individual kernels. The two
    // satellites have equal weight, preserving the parent first moment.
    for (var j = 0u; j < count; j++) {
        let offset = select(0., select(-1., 1., j == 2u), j > 0u);
        let share = select(amount - 2. * side, side, j > 0u);
        // Center both children and parent about the original marker
        // with the actual rounded mass fractions, at every shutter time.
        let position = q + offset * delta + (abs(offset) - centroid) * bend;
        splat(position, metric * (1. + 0.42 * split.w), share, response);
    }
}

@compute @workgroup_size(128)
fn pack(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    let p = (vec3f(coord(i, SIZE)) + 0.5) / vec3f(SIZE);
    let q = clamp(128. * p - 0.5, vec3f(0.), vec3f(127.));
    var thermal = vec4f(0.);
    var scatter = vec4f(0.);
    for (var k = 0u; k < 8u; k++) {
        let c = corner(k);
        let j = source_index(vec3u(q) + c);
        let w = weight(fract(q), c);
        thermal += w * base[j];
        scatter += w * base[OLD_OPTICAL + j];
    }
    // Only replace cooled aerosol. Hot soot and all emission stay on
    // the thermochemical field. Retain a diffuse fraction in the wake.
    let g = scatter.a / max(thermal.a, 1e-10);
    let keep = 1. - 0.96 * smoothstep(0.24, 0.44, g);
    // Add optical depths before evaluating transmittance. The angular
    // moment is weighted by mean RGB scattering, not by particle count.
    var bands = vec4f(0.);
    for (var channel = 0u; channel < 4u; channel++) {
        bands[channel] = f32(atomicLoad(&density[(channel + 1u) * N + i]));
    }
    let peak = max(bands.r, max(bands.g, bands.b));
    let phase = clamp(bands.w / max(dot(bands.rgb, vec3f(1. / 3.)), 1.), 0., 0.99);
    let sigma = min(210., peak * (params.extinction / FIXED));
    let optics = vec4f(bands.rgb / max(peak, 1.), phase);
    output[i] = vec4f(thermal.rgb, keep * thermal.a + sigma);
    output[OPTICAL + i] = keep * scatter + sigma * optics;
}

@compute @workgroup_size(128)
fn bound(@builtin(global_invocation_id) id: vec3u) {
    let start = 8u * coord(id.x, SIZE / 8u);
    let lo = max(start, vec3u(1u)) - 1u;
    let hi = min(start + 9u, SIZE);
    var peak = vec4f(0.);
    for (var z = lo.z; z < hi.z; z++) {
        for (var y = lo.y; y < hi.y; y++) {
            for (var x = lo.x; x < hi.x; x++) {
                peak = max(peak, output[address(vec3u(x, y, z))]);
            }
        }
    }
    let power = max(peak.r, max(peak.g, peak.b));
    let rate = max(peak.w, select(0., 0.01, power > 0.));
    output[N + 1u + id.x] = vec4f(power, rate, 0., 0.);
    atomicMax(&majorant, bitcast<u32>(rate));
}
