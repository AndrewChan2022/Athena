// Three-dimensional active volume with finite-volume transfers. Mass in mg, energy in mJ,
// time in seconds. Enthalpy zero is solid wax at 293 K.
struct GasParams {
    size: vec3u,
    dt: f32,
    spacing: vec3f,
    confinement: f32,
    center: vec3f,
    radius: f32,
    wind: vec3f,
    fuel: f32,
    forcing: vec4f,
    jet: vec4f,
    kinetics: vec4f,
    wake: vec4f,
}

struct Feed {
    source: vec4f,
    wick: vec4f,
    transfer: vec4f,
    thermal: vec4f,
    ledger: vec4f,
    // Retained, vented and oxidized optical tracer, ember response.
    residue: vec4f,
}

struct Material {
    uptake: f32,
    transfer: f32,
    oxygen: f32,
    initial_mass: f32,
    pitch: f32,
    side: f32,
    weight_sum: f32,
    depth: f32,
    evaporation_limit: f32,
    net_heat: f32,
    stripping_rate: f32,
}

@group(0) @binding(0) var<uniform> gas: GasParams;
@group(0) @binding(1) var<storage, read> products: array<vec4f>;
@group(0) @binding(2) var<storage, read> layer: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> result: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> feed: Feed;
@group(0) @binding(5) var<storage, read> wax: Material;

const EDGES = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
const SOLID = 80.;
const LATENT = 180.;
const MELTED = SOLID + LATENT;

fn location(i: u32) -> vec2i {
    let side = u32(wax.side);
    return vec2i(vec2u(i % side, i / side)) - vec2i(i32(side / 2u));
}

fn specific(c: vec4f) -> f32 {
    return c.y / max(c.x, 1e-8);
}

fn above_ambient(c: vec4f) -> f32 {
    let h = specific(c);
    return 0.5 * (min(h, SOLID) + max(h - MELTED, 0.));
}

fn liquid(c: vec4f) -> f32 {
    return c.x * saturate((specific(c) - SOLID) / LATENT);
}


// Four filled slices and four freeboard slices. Each voxel stores mg, mJ,
// cumulative ambient losses and cumulative vertical mass throughput.
@group(0) @binding(6) var<storage, read_write> surface: array<vec4f>;

fn inside(p: vec2i) -> bool {
    let r = i32(wax.side) / 2;
    return dot(p, p) <= r * r;
}

fn area() -> u32 {
    return u32(wax.side * wax.side);
}

fn index(p: vec2i) -> u32 {
    let side = i32(wax.side);
    let q = p + vec2i(side / 2);
    return u32(q.x + side * q.y);
}

fn weight(p: vec2i) -> f32 {
    let q = vec2f(p) * wax.pitch;
    return exp(-dot(q, q) / 0.0042);
}

fn emitter_sum(dz: f32, radius: f32) -> f32 {
    let origin = gas.center + vec3f(0., 0., dz);
    var total = vec3f(0.);
    for (var k = 0u; k < 3u; k++) {
        for (var j = 0u; j < gas.size[k]; j++) {
            let d = ((f32(j) + 0.5) * gas.spacing[k] - origin[k]) / radius;
            total[k] += exp(-d * d);
        }
    }
    return total.x * total.y * total.z;
}

var<workgroup> partial: array<f32, 256>;

// Recover only heat removed by the preceding gas pass. A unit of fuel
// yields 1.72 thermal units, and 1452 summed concentrations per mg apply
// at the original cell volume. Integrate both sides of the exchange
// with the same physical cell volume on a refined mesh.
fn concentrations_per_mg() -> f32 {
    let volume = gas.spacing.x * gas.spacing.y * gas.spacing.z;
    return 1452. * (0.025 * 0.025 * 0.05) / volume;
}

@compute @workgroup_size(256)
fn wick(@builtin(local_invocation_index) lane: u32) {
    var captured = 0.;
    for (var i = lane; i < arrayLength(&products); i += 256u) {
        captured += products[i].x;
    }
    partial[lane] = captured;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }
    if lane != 0u {
        return;
    }
    let recovered = partial[0] * (wax.net_heat / (concentrations_per_mg() * 1.72));
    let dt = gas.dt;
    let previous = feed.wick;
    let fiber = feed.transfer.z;
    var pool = 0.;
    var enthalpy = 0.;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            for (var z = 0u; z < u32(wax.depth); z++) {
                let c = layer[index(vec2i(x, y)) + z * area()];
                pool += liquid(c);
                enthalpy += liquid(c) * max(MELTED, specific(c));
            }
        }
    }
    let drawn = min(pool, min(wax.uptake * dt * saturate(fiber / 0.2), max(0., 3. - previous.x)));
    let ratio = drawn / max(pool, 1e-8);
    let mass = previous.x + drawn;
    let capacity = 1.75 * fiber + 2. * mass;
    let gust = smoothstep(0.46, 1.15, length(gas.wind.xy));
    let input = min(0.38 * recovered, 5900. * dt) * saturate(fiber / 0.1);
    let incident = (recovered - input) * wax.transfer;
    let initial = (1.75 * fiber + 2. * previous.x) * (previous.y - 293.);
    let energy = initial + input + max(0., ratio * enthalpy - drawn * LATENT);
    // The flame shelters the hot wick. Once the pilot collapses, the
    // remaining draft exchanges heat directly with the exposed fiber.
    let convection = mix(108., 57., feed.source.y);
    let loss = min(energy, dt * (4.2 + convection * gust) * (previous.y - 293.));
    let warm = (energy - loss) / max(1e-8, capacity);
    let evaporation = min(mass, dt * wax.evaporation_limit * saturate((warm - 187.) / 410.) * saturate(fiber / 0.05));
    let sensible = max(0., energy - loss - evaporation * 900.);
    let rise = min(907., sensible / max(1e-8, capacity));
    let excess = max(0., sensible - 907. * capacity);
    let temperature = 293. + rise;
    // Oxygen-limited oxidation of the exposed hot fibre. A wet wick
    // chars more slowly. Removed char carries its sensible heat away.
    let rate = 0.115 * wax.oxygen * smoothstep(395., 670., temperature)
        * (1. - 0.72 * smoothstep(0., 1., mass));
    let charred = min(fiber, dt * rate);
    let remaining = fiber - charred;
    let pilot = smoothstep(510., 660., temperature) * saturate(remaining / 0.05);
    let dz = -0.115 * (1. - remaining / 0.8);
    let injection = concentrations_per_mg() * evaporation / (dt * max(emitter_sum(dz, gas.radius), 1e-12));
    feed.source = vec4f(injection, pilot, wax.oxygen, 1.);
    feed.wick = vec4f(mass - evaporation, temperature, previous.z + drawn, previous.w + evaporation);
    // Track an optical yield from existing mass fluxes, never a second
    // fuel source. Hot pores oxidize it. Extinction vents the remaining
    // condensate over a finite time even after vaporization has ceased.
    let available = feed.residue.x + 1.8 * evaporation + 9. * charred;
    let oxidation = 6. * pilot * wax.oxygen;
    let vent = gas.kinetics.w * (1. - pilot) * (1.65 + 1.15 * gust) + wax.stripping_rate * pilot;
    let removal = oxidation + vent;
    let discharged = available * (1. - exp(-dt * removal));
    let released = discharged * vent / max(1e-8, removal);
    let glow = smoothstep(455., 890., temperature) * saturate(remaining / 0.05);
    // Char stays incandescent after visible combustion ends. Separate
    // its optical response time from cooling of the wet reservoir.
    let decay = mix(5.8, 1.25, smoothstep(0.04, 0.18, feed.residue.w));
    let response = select(decay + 0.55 * gust, 24., glow > feed.residue.w);
    let ember = mix(feed.residue.w, glow, 1. - exp(-dt * response));
    feed.residue += vec4f(0., released, discharged - released, 0.);
    feed.residue.x = max(0., available - discharged);
    feed.residue.w = ember;
    // Match the vent kernel in burn_vapor. Integrate over the
    // finite domain so the emitted optical volume survives grid changes.
    let cell_volume = gas.spacing.x * gas.spacing.y * gas.spacing.z;
    let support = emitter_sum(dz, gas.radius * 0.25) * cell_volume;
    let smoke_rate = 0.00175 * released / (dt * max(support, 1e-12));
    feed.transfer = vec4f(input / (5900. * dt), ratio, remaining, smoke_rate);
    feed.thermal = vec4f(dz, incident / wax.weight_sum,
        feed.thermal.z + loss + excess + (recovered - input - incident),
        feed.thermal.w + (900. + LATENT + 2. * rise) * evaporation + 1.75 * charred * rise);
    feed.ledger += vec4f(recovered, input, incident, charred);
}

fn after_draw(i: u32) -> vec4f {
    var c = layer[i];
    if all(abs(location(i % area())) <= vec2i(1)) {
        let draw = liquid(c) * feed.transfer.y;
        c.y = max(0., c.y - draw * max(MELTED, specific(c)));
        c.x -= draw;
    }
    return c;
}

fn conduct(c: vec4f, b: vec4f) -> f32 {
    let delta = above_ambient(b) - above_ambient(c);
    return gas.dt * 1.65 * min(c.x, b.x) * delta;
}

// Each column receives its share of incident heat exactly once. Track
// rejected heat even when the entire local solid has receded.
@compute @workgroup_size(256)
fn heat_volume(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= area() {
        return;
    }
    let p = location(id.x);
    if !inside(p) {
        return;
    }
    let incident = feed.thermal.y * weight(p);
    var incoming = incident;
    for (var z = i32(wax.depth) - 1; z >= 0; z--) {
        let i = id.x + u32(z) * area();
        let c = after_draw(i);
        var energy = c.y;
        for (var k = 0u; k < 4u; k++) {
            let q = p + EDGES[k];
            if inside(q) {
                energy += conduct(c, after_draw(index(q) + u32(z) * area()));
            }
        }
        if z > 0 {
            energy += conduct(c, after_draw(i - area()));
        }
        if z + 1 < i32(wax.depth) {
            energy += conduct(c, after_draw(i + area()));
        }
        let mass = c.x;
        var lost = 0.;
        // A trace of melt in the next slice must not shade the whole
        // column. Distribute incident heat over one voxel of optical depth.
        let hit = min(incoming, incident * 4. * mass / wax.initial_mass);
        let absorbed = min(hit, max(0., 560. * mass - energy));
        energy += absorbed;
        incoming -= hit;
        lost = hit - absorbed;
        if z == 0 {
            lost += incoming;
        }
        let degrees = above_ambient(c);
        let cooling = min(max(energy, 0.), gas.dt * mass * (1.65 + 0.016 * degrees) * degrees);
        result[i] = vec4f(mass, max(0., energy - cooling), c.z + lost + cooling, c.w);
    }
}



// Gravity and pressure driven Darcy flow on six shared faces. The two
// endpoints read the same immutable donor, with a bounded total discharge.
fn discharge(a: vec4f, b: vec4f, gravity: f32) -> vec2f {
    let capacity = wax.initial_mass * 0.25;
    let volume_a = a.x + 0.105 * liquid(a);
    let volume_b = b.x + 0.105 * liquid(b);
    let head = max(0., volume_a - volume_b + gravity * capacity);
    let rate = (1. - exp(-120. * gas.dt)) * select(0.12, 0.47, gravity > 0.);
    let room = max(0., capacity - volume_b);
    let amount = rate * min(min(liquid(a), head), room);
    return vec2f(amount, amount * max(MELTED, specific(a)));
}

@compute @workgroup_size(256)
fn flow_volume(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&layer) {
        return;
    }
    let p = location(i % area());
    if !inside(p) {
        return;
    }
    let c = layer[i];
    var next = c.xy;
    for (var k = 0u; k < 4u; k++) {
        let q = p + EDGES[k];
        if inside(q) {
            let b = layer[index(q) + i / area() * area()];
            next += discharge(b, c, 0.) - discharge(c, b, 0.);
        }
    }
    var fall = 0.;
    if i >= area() {
        let down = discharge(c, layer[i - area()], 1.);
        next += discharge(layer[i - area()], c, -1.) - down;
        fall = down.x;
    }
    if i + area() < arrayLength(&layer) {
        next += discharge(layer[i + area()], c, 1.) - discharge(c, layer[i + area()], -1.);
    }
    result[i] = vec4f(next, c.z, c.w + fall);
}

struct Drop {
    position: vec4f, // xyz and mg
    motion: vec4f, // xyz velocity and mJ
    loss: vec4f,
}

@group(0) @binding(7) var<storage, read_write> drops: array<Drop>;
@group(0) @binding(8) var<storage, read> old_drops: array<Drop>;
@group(0) @binding(9) var<storage, read> outlets: array<u32>;

fn radius(mass: f32) -> f32 {
    return pow(0.2387324 * mass * wax.pitch * wax.pitch * 0.075 / wax.initial_mass, 1. / 3.);
}

// One ordered allocator makes release deterministic. Back pressure leaves
// the melt on the grid when all Lagrangian parcel slots are occupied.
@compute @workgroup_size(256)
fn spill(@builtin(global_invocation_id) id: vec3u) {
    if id.x != 0u {
        return;
    }
    var slot = 0u;
    // Adjacent lip cells share a meniscus. Detachment requires enough
    // mobile liquid to create a drop, and clearance from its predecessor.
    for (var j = 0u; j < arrayLength(&outlets); j += 4u) {
        let end = min(j + 4u, arrayLength(&outlets));
        var available = 0.;
        var centroid = vec2f(0.);
        var head = 0.;
        for (var k = j; k < end; k++) {
            var depth = 0.;
            for (var z = 4u; z < u32(wax.depth); z++) {
                depth += liquid(result[outlets[k] + z * area()]);
            }
            available += depth;
            centroid += vec2f(location(outlets[k])) * depth;
            head = max(head, depth / wax.initial_mass);
        }
        let mass = 0.71 * wax.initial_mass;
        if available < mass {
            continue;
        }
        let p = normalize(centroid);
        let r = radius(mass);
        let birth = vec3f((0.412 + r) * p, 1.37 + r);
        var blocked = false;
        for (var k = 0u; k < arrayLength(&drops); k++) {
            let other = drops[k].position;
            if other.w == 0. {
                break;
            }
            if distance(other.xyz, birth) < 1.75 * r {
                blocked = true;
                break;
            }
        }
        if blocked {
            continue;
        }
        while slot < arrayLength(&drops) && drops[slot].position.w > 0. {
            slot++;
        }
        if slot == arrayLength(&drops) {
            return;
        }
        var energy = 0.;
        for (var k = j; k < end; k++) {
            for (var z = 4u; z < u32(wax.depth); z++) {
                let i = outlets[k] + z * area();
                let c = result[i];
                let draw = liquid(c) * (mass / available);
                let heat = draw * max(MELTED, specific(c));
                result[i] = vec4f(c.x - draw, max(0., c.y - heat), c.zw);
                energy += heat;
            }
        }
        // Only the excess head above the capillary barrier launches
        // free drops. Below it the drop wets the outside of the wall.
        let speed = sqrt(2. * 9.81 * 0.075 * max(0., head - 0.55));
        drops[slot].position = vec4f(birth, mass);
        drops[slot].motion = vec4f(p * speed, 0., energy);
        slot++;
    }
}

// A short-range cohesive and viscous particle model outside the grid.
// Wall wetting competes with inertia. Cooled parcels remain as deposits.
@compute @workgroup_size(256)
fn runoff(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&old_drops) {
        return;
    }
    let d = old_drops[i];
    let mass = d.position.w;
    if mass == 0. {
        drops[i] = d;
        return;
    }
    let dt = gas.dt;
    let r = radius(mass);
    let c = vec4f(mass, d.motion.w, 0., 0.);
    let fluid = liquid(c) / mass;
    var p = d.position.xyz;
    var v = d.motion.xyz;
    var force = vec3f(0., 0., -9.81);
    var drag = 0.6;
    let radial = normalize(p.xy);
    let gap = length(p.xy) - (0.413 + 0.016 * saturate((1.32 - p.z) / 1.18) + r);
    if gap < 1.4 * r {
        force -= vec3f(radial * (3. * saturate(gap / r) + 0.7), 0.);
        let friction = 30. * (1. - smoothstep(0.4 * r, 1.4 * r, gap));
        v.z /= 1. + dt * friction;
    }
    for (var j = 0u; j < arrayLength(&old_drops); j++) {
        let b = old_drops[j];
        if j == i || b.position.w == 0. {
            continue;
        }
        let delta = b.position.xyz - p;
        let distance = length(delta);
        let q = distance / (r + radius(b.position.w));
        if q < 1.6 {
            let w = 1. - smoothstep(0.85, 1.6, q);
            let normal = delta / max(1e-6, distance);
            force += w * (normal * (35. * (q - 0.93)) + 6. * (b.motion.xyz - v));
        }
    }
    v = (v + dt * force) / (1. + dt * (drag + 130. * (1. - fluid)));
    v *= smoothstep(0., 0.24, fluid);
    p += v * dt;
    let wall = 0.413 + 0.016 * saturate((1.32 - p.z) / 1.18) + r * 0.79;
    if length(p.xy) < wall {
        let n = vec3f(normalize(p.xy), 0.);
        p += n * (wall - length(p.xy));
        v -= n * min(dot(n, v), 0.);
    }
    let floor_z = select(0., 0.135, length(p.xy) < 0.99);
    if p.z < floor_z + r {
        p.z = floor_z + r;
        v = vec3f(v.xy * 0.7, 0.);
    }
    let loss = min(c.y, dt * mass * above_ambient(c) * select(0.95, 2.1, gap < r));
    drops[i].position = vec4f(p, mass);
    drops[i].motion = vec4f(v, c.y - loss);
    drops[i].loss = d.loss + vec4f(loss, 0., 0., 0.);
}

@compute @workgroup_size(256)
fn reconstruct(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= area() || !inside(location(i)) {
        return;
    }
    var total = vec3f(0.);
    for (var z = 0u; z < u32(wax.depth); z++) {
        let c = layer[i + area() * z];
        total += vec3f(c.xy, liquid(c));
    }
    let offset = 0.075 * ((total.x + 0.105 * total.z) / wax.initial_mass - 1.);
    surface[i] = vec4f(total, offset);
}


// Thin deposits on the cold cylindrical wall. One ordered scatter avoids
// races between neighbouring parcels without float atomics. Records hold
// deposited mass, heat conducted into the cold wall and radial thickness.
@group(0) @binding(10) var<storage, read_write> coating: array<vec4f>;

@compute @workgroup_size(256)
fn deposit(@builtin(global_invocation_id) id: vec3u) {
    if id.x != 0u {
        return;
    }
    let tau = 6.283185307;
    let cols = 192u;
    let rows = arrayLength(&coating) / cols;
    for (var i = 0u; i < arrayLength(&drops); i++) {
        let d = drops[i];
        let mass = d.position.w;
        if mass == 0. {
            break;
        }
        let p = d.position.xyz;
        let wall = 0.413 + 0.016 * saturate((1.32 - p.z) / 1.18);
        let gap = (length(p.xy) - wall) / radius(mass);
        drops[i].loss.y = (1. - smoothstep(1., 1.6, gap))
            * smoothstep(0.17, 0.21, p.z) * (1. - smoothstep(1.32, 1.37, p.z));
        if p.z < 0.17 || p.z > 1.37 || length(p.xy) > wall + 1.1 * radius(mass) {
            continue;
        }
        let c = vec4f(mass, d.motion.w, 0., 0.);
        let fraction = min(0.15, 1.8 * gas.dt * length(d.motion.xyz)) * liquid(c) / mass;
        let amount = mass * fraction;
        let heat = amount * max(MELTED, specific(c));
        drops[i].position.w -= amount;
        drops[i].motion.w -= heat;
        let angle = fract(atan2(p.y, p.x) / tau + 1.);
        let u = angle * f32(cols);
        let v = (p.z - 0.16) * f32(rows) / 1.24;
        let cell_area = tau * wall * 1.24 / f32(rows * cols);
        let thickness = amount * wax.pitch * wax.pitch * 0.075 / (wax.initial_mass * cell_area);
        let increment = vec4f(amount, heat, thickness, 0.);
        for (var k = 0u; k < 4u; k++) {
            let offset = vec2u(k & 1u, k >> 1u);
            let w = select(1. - fract(vec2f(u, v)), fract(vec2f(u, v)), offset != vec2u(0));
            let col = (u32(u) + offset.x) % cols;
            let row = min(u32(v) + offset.y, rows - 1u);
            coating[col + cols * row] += increment * w.x * w.y;
        }
    }
}


// Reconstruct the wetted part of each moving meniscus into the wall skin.
// This fourth channel is geometric only. Mass remains in the parcel.
@compute @workgroup_size(256)
fn meniscus(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&coating) {
        return;
    }
    let tau = 6.283185307;
    let theta = tau * f32(i % 192u) / 192.;
    let z = 0.16 + 1.24 * f32(i / 192u) / f32(arrayLength(&coating) / 192u);
    let radial = vec2f(cos(theta), sin(theta));
    var height = 0.;
    for (var j = 0u; j < arrayLength(&drops); j++) {
        let d = drops[j];
        if d.position.w <= 0. {
            break;
        }
        if d.loss.y <= 0. || abs(d.position.z - z) > 0.1 {
            continue;
        }
        let r = radius(d.position.w);
        let width = max(0.011, r * 0.84);
        let length_z = max(0.015, r * 1.45);
        let offset = (radial - normalize(d.position.xy)) * 0.42 / width;
        let dz = (z - d.position.z) / length_z;
        let volume = d.position.w * wax.pitch * wax.pitch * 0.075 / wax.initial_mass;
        height += d.loss.y * volume * exp(-0.5 * (dot(offset, offset) + dz * dz))
            / (tau * width * length_z);
    }
    coating[i].w = height;
}
