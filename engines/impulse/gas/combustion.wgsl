// Unit domain parameters are supplied by the application. Velocity is
// stored on positive cell faces, scalar quantities at cell centres.
struct Cell {
    velocity: vec4f,
    // Smoke, heat above ambient, fuel, depleted oxygen.
    scalar: vec4f,
}

struct Inputs {
    size: vec3u,
    dt: f32,
    spacing: vec3f,
    confinement: f32,
    source: vec3f,
    radius: f32,
    wind: vec3f,
    fuel: f32,
    forcing: vec4f,
    jet: vec4f,
    kinetics: vec4f,
    wake: vec4f,
}

@group(0) @binding(0) var<uniform> model: Inputs;
@group(0) @binding(1) var<storage, read> cells: array<Cell>;
@group(0) @binding(2) var<storage, read_write> output_cells: array<Cell>;
@group(0) @binding(3) var<storage, read> pressure: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> pressure_out: array<vec2f>;
@group(0) @binding(5) var<storage, read_write> curls: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> predicted: array<vec4f>;

// Optional condensed phase. The ordinary burner binds a zeroed record.
struct Feed {
    source: vec4f,
    wick: vec4f,
    transfer: vec4f,
    thermal: vec4f,
    ledger: vec4f,
    // Retained, vented and oxidized optical tracer, ember response.
    residue: vec4f,
}
@group(0) @binding(7) var<storage, read> condensed: Feed;

// Pending heat recovered from radiative/convective cooling, cumulative
// escaping heat, unburned fuel outflow and reaction extent in gas units.
@group(0) @binding(8) var<storage, read_write> exhaust: array<vec4f>;

// Conservative open-boundary face fluxes for heat and vapor. Bound each
// outgoing Courant number to keep all six donor contributions positive.
fn transported(i: u32, p: vec3i) -> vec4f {
    let s = cells[i].scalar.yz;
    var retained = s;
    var escaped = vec2f(0.);
    for (var k = 0u; k < 3u; k++) {
        var e = vec3i(0);
        e[k] = 1;
        for (var sign = -1; sign <= 1; sign += 2) {
            let q = p + sign * e;
            let v = velocity(min(p, q))[k] * f32(sign);
            let fraction = clamp(model.dt * v / model.spacing[k], -0.165, 0.165);
            let outgoing = max(fraction, 0.) * s;
            retained -= outgoing;
            if q[k] < 0 || q[k] >= i32(model.size[k]) {
                escaped += outgoing;
            } else {
                retained += max(-fraction, 0.) * cells[index(q)].scalar.yz;
            }
        }
    }
    return vec4f(retained, escaped);
}

// A shutter sample interpolates the rates from the same two steps as
// the gas field. Keep the divergence diagnostic in velocity.w intact.
@group(0) @binding(9) var<storage, read_write> rates: array<vec2f>;
@group(0) @binding(10) var<storage, read_write> drift: array<vec4f>;

fn burn_vapor(i: u32, s: vec4f, emitter: f32, h: f32, escaped: vec2f) -> vec4f {
    let injected = h * emitter * condensed.source.x;
    let fuel = s.z + injected;
    let ambient = condensed.source.z;
    let oxygen = max(0., ambient - s.w);
    // Heat is normalized above ambient. A hot wick can ignite the first
    // mixed cells, while cold vapor advects without spontaneously reacting.
    let pilot = condensed.source.y * sqrt(emitter);
    // Sustaining a burning mixture takes less heat than igniting a
    // parcel of cooling vapor without a pilot.
    // Without a pilot, ignition must overcome dilution by the gust.
    // Otherwise a concentrated plume of warm, unburned vapor can
    // ignite again when it reaches fresh oxygen above the wick.
    let threshold = mix(0.63, 0.035, condensed.source.y);
    let ignition = smoothstep(threshold, threshold + 0.125, max(s.y, pilot));
    // Crossflow shortens mixing time and strips heat from the exposed
    // reaction zone. Near the wick the pilot shelters the flame root.
    let draft = smoothstep(0.32, 1.42, length(model.wind.xy));
    let height = (f32(position(i).z) + 0.5) * model.spacing.z - model.source.z - condensed.thermal.x;
    let exposure = smoothstep(0., 5. * model.radius, height);
    let exposed = draft * (1. - pilot) * (0.22 + 0.78 * exposure);
    let tip_loss = draft * exposure * exposure;
    // Closure for a small wick whose thin flame front is under-resolved.
    // Dilution by the surrounding air reduces the flammable fraction as
    // the jet spreads. Unburned fuel stays in the transported mass budget.
    var flammable = 1.;
    if model.kinetics.z > 0. {
        // Crossflow entrains air along the shear layer before it cools
        // the wick. Shorten the diffusion zone continuously with strain.
        let stretch = length(model.wind.xy) / model.radius;
        let length_scale = mix(1., 0.19, smoothstep(1.0, 5.2, stretch));
        let rise = max(0., height) / (model.kinetics.z * length_scale);
        flammable = 1. - smoothstep(0.54, 1., rise);
    }
    let extent = 1. - exp(-h * model.forcing.x * ignition * oxygen * flammable * (1. - 0.68 * exposed));
    let burned = min(oxygen, fuel * extent);
    // The thin blue reaction sheet is sensitive to stretch. Estimate
    // its emissive fraction from crossflow strain across the burner.
    // Soot retains the energy of products that continue to oxidize.
    let strain = length(model.wind.xy) / model.radius;
    let emissive = 1. - smoothstep(4.5, 12., strain);
    rates[i] = vec2f(rates[i].y, emissive * burned / h);
    let temperature = s.y + 1.72 * burned;
    // Ambient air mixes into the exposed tip even without a crosswind.
    // Its cooling leaves with the exhaust, outside the wick heat budget.
    let mixing = 3.2 * exposure * exposure;
    let cooled = temperature * exp(-h * (3.8 + 3.4 * temperature * temperature * temperature));
    // Once the pilot fails, entrained cold air also mixes into the
    // formerly sheltered core. This cools detached products continuously.
    let entrainment = draft * (1. - condensed.source.y);
    let heat = cooled * exp(-h * (mixing + 4.7 * exposed + 6. * tip_loss + 17. * entrainment));
    let lost = temperature - heat;
    // Heat swept away by the gust cannot be recovered by the wick.
    let captured = (temperature - cooled) * 0.84 * pow(emitter, 0.065);
    let old = exhaust[i];
    exhaust[i] = vec4f(captured, old.y + (lost - captured + escaped.x),
        old.z + escaped.y, old.w + burned);
    let rich = fuel / max(fuel + oxygen, 1e-6);
    // The vent is narrower than the premixed gas source. Condensed
    // particles enter the smoke field without adding reaction heat.
    let core = emitter * emitter * emitter * emitter;
    let vent = core * core * core * core;
    let soot = s.x + model.kinetics.y * burned * (0.006 + 0.14 * rich * rich)
        + vent * h * condensed.transfer.w;
    let oxidized = min(max(0., oxygen - burned), soot * (1. - exp(-h * model.kinetics.x * heat * oxygen)));
    let depleted = (s.w + burned + oxidized) * exp(-h * 5.);
    return vec4f((soot - oxidized) * exp(-h * 0.42), heat, fuel - burned, depleted);
}

const EX = vec3i(1, 0, 0);
const EY = vec3i(0, 1, 0);
const EZ = vec3i(0, 0, 1);

fn position(id: u32) -> vec3i {
    let n = model.size;
    return vec3i(vec3u(id % n.x, (id / n.x) % n.y, id / (n.x * n.y)));
}

fn index(p: vec3i) -> u32 {
    let q = vec3u(clamp(p, vec3i(0), vec3i(model.size) - 1));
    return q.x + model.size.x * (q.y + q.z * model.size.y);
}

fn velocity(p: vec3i) -> vec3f {
    return cells[index(p)].velocity.xyz;
}

fn center(p: vec3i) -> vec3f {
    return 0.5 * (velocity(p) + vec3f(velocity(p - EX).x, velocity(p - EY).y, velocity(p - EZ).z));
}

@compute @workgroup_size(256)
fn curl(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cells) {
        return;
    }
    let p = position(id.x);
    let dx = (velocity(p + EX) - velocity(p - EX)) / (2. * model.spacing.x);
    let dy = (velocity(p + EY) - velocity(p - EY)) / (2. * model.spacing.y);
    let dz = (velocity(p + EZ) - velocity(p - EZ)) / (2. * model.spacing.z);
    let omega = vec3f(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
    curls[id.x] = vec4f(omega, length(omega));
}

fn interpolate(p: vec3f, scalar: bool) -> vec4f {
    let q = vec3i(floor(p));
    let f = fract(p);
    var value = vec4f(0.);
    for (var i = 0u; i < 8u; i++) {
        let offset = vec3i(vec3u(i, i >> 1u, i >> 2u) & vec3u(1u));
        let weight = select(1. - f, f, offset != vec3i(0));
        let c = cells[index(q + offset)];
        value += weight.x * weight.y * weight.z * select(c.velocity, c.scalar, scalar);
    }
    return value;
}

fn displacement(p: vec3i) -> vec3f {
    let dt_dx = model.dt / model.spacing;
    let mid = vec3f(p) - 0.5 * dt_dx * center(p);
    let v = vec3f(
        interpolate(mid - vec3f(0.5, 0., 0.), false).x,
        interpolate(mid - vec3f(0., 0.5, 0.), false).y,
        interpolate(mid - vec3f(0., 0., 0.5), false).z
    );
    return dt_dx * v;
}

// Smagorinsky viscosity in domain units squared per second. Central
// differences on the staggered velocity components approximate the strain
// tensor. The stability cap bounds the sum of explicit diffusion weights.
fn eddy_viscosity(p: vec3i) -> f32 {
    let h = model.spacing;
    let u = (velocity(p + EX) - velocity(p - EX)) / (2. * h.x);
    let v = (velocity(p + EY) - velocity(p - EY)) / (2. * h.y);
    let w = (velocity(p + EZ) - velocity(p - EZ)) / (2. * h.z);
    let normal = vec3f(u.x, v.y, w.z);
    let shear = vec3f(u.y + v.x, v.z + w.y, w.x + u.z);
    let rate = sqrt(2. * dot(normal, normal) + dot(shear, shear));
    let width = model.wake.x * pow(h.x * h.y * h.z, 1. / 3.);
    let bound = 0.44 / (model.dt * dot(1. / h, 1. / h));
    return min(bound, width * width * rate);
}

// Symmetric face fluxes on the predicted velocity, before projection.
// Clamp indices at open boundaries to impose zero diffusive flux.
fn exchange_momentum(p: vec3i) -> vec3f {
    let a = drift[index(p)];
    var delta = vec3f(0.);
    for (var k = 0u; k < 3u; k++) {
        var axis = vec3i(0);
        axis[k] = 1;
        let b = drift[index(p + axis)];
        let c = drift[index(p - axis)];
        let scale = 0.5 * model.dt / (model.spacing[k] * model.spacing[k]);
        delta += scale * ((a.w + b.w) * (b.xyz - a.xyz) + (a.w + c.w) * (c.xyz - a.xyz));
    }
    return delta;
}

@compute @workgroup_size(256)
fn predict(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cells) {
        return;
    }
    let p = position(id.x);
    let delta = displacement(p);
    predicted[id.x] = interpolate(vec3f(p) - delta, true);
    if model.jet.w > 0. {
        var viscosity = 0.;
        if model.wake.x > 0. {
            viscosity = eddy_viscosity(p);
        }
        drift[id.x] = vec4f(interpolate(vec3f(p) - delta, false).xyz, viscosity);
    }
}

// MacCormack error correction with bounds from the original departure stencil.
fn corrected(i: u32, forward: vec3f, back: vec3f) -> vec4f {
    let f = fract(forward);
    var reversed = vec4f(0.);
    var lo = vec4f(1e9);
    var hi = vec4f(0.);
    for (var j = 0u; j < 8u; j++) {
        let offset = vec3i(vec3u(j, j >> 1u, j >> 2u) & vec3u(1u));
        let weight = select(1. - f, f, offset != vec3i(0));
        reversed += weight.x * weight.y * weight.z * predicted[index(vec3i(floor(forward)) + offset)];
        let original = cells[index(vec3i(floor(back)) + offset)].scalar;
        lo = min(lo, original);
        hi = max(hi, original);
    }
    return clamp(predicted[i] + 0.5 * (cells[i].scalar - reversed), lo, hi);
}

// Recover momentum lost to repeated trilinear interpolation in the jet
// shear layer. Enforce component bounds before the pressure projection.
fn advected_velocity(i: u32, forward: vec3f, back: vec3f) -> vec3f {
    let f = fract(forward);
    var reversed = vec3f(0.);
    var lo = vec3f(1e9);
    var hi = vec3f(-1e9);
    for (var j = 0u; j < 8u; j++) {
        let corner = vec3i(vec3u(j, j >> 1u, j >> 2u) & vec3u(1u));
        let weight = select(1. - f, f, corner != vec3i(0));
        let sample = drift[index(vec3i(floor(forward)) + corner)].xyz;
        reversed += weight.x * weight.y * weight.z * sample;
        let original = velocity(vec3i(floor(back)) + corner);
        lo = min(lo, original);
        hi = max(hi, original);
    }
    let corrected_v = drift[i].xyz + 0.5 * (cells[i].velocity.xyz - reversed);
    // Retain a dissipative fraction at grid scale to suppress ringing.
    return mix(drift[i].xyz, clamp(corrected_v, lo, hi), 0.90);
}

@compute @workgroup_size(256)
fn transport(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&cells) {
        return;
    }
    let q = position(i);
    let p = vec3f(q);
    let h = model.dt;
    let dx = model.spacing;
    let delta = displacement(q);
    let back = p - delta;
    var scalars = corrected(i, p + delta, back);
    if any(back < vec3f(-0.5)) || any(back > vec3f(model.size) - 0.5) {
        scalars = vec4f(0.);
    }
    let relative = ((p + 0.5) * dx - model.source - vec3f(0., 0., condensed.thermal.x)) / model.radius;
    let emitter = exp(-dot(relative, relative));
    // Rates use normalized reactant concentrations and seconds. Burn
    // only mixed fuel. Hot products consume oxygen and cool radiatively.
    let supplied = emitter * h * model.fuel;
    let fuel = min(1., scalars.z + supplied);
    let oxygen = saturate(1. - scalars.w);
    let reaction = min(min(fuel, oxygen), fuel * oxygen * (1. - exp(-h * model.forcing.x)));
    let heat = min(1.5, (scalars.y + 1.65 * reaction) * exp(-h * (3. + 3. * scalars.y)));
    let depleted = (scalars.w + reaction) * exp(-h * 5.);
    let generated = 0.045 * reaction * scalars.w + h * model.forcing.y * emitter;
    let smoke = min(1.5, (scalars.x + generated) * exp(-h * (0.64 + 7. * heat)));
    var products = vec4f(smoke, heat, fuel - reaction, depleted);
    if condensed.source.w > 0. {
        let advected = transported(i, q);
        scalars.y = advected.x;
        scalars.z = advected.y;
        products = burn_vapor(i, scalars, emitter, h, advected.zw);
    }
    output_cells[i].scalar = products;

    let gradient = vec3f(
        curls[index(q + EX)].w - curls[index(q - EX)].w,
        curls[index(q + EY)].w - curls[index(q - EY)].w,
        curls[index(q + EZ)].w - curls[index(q - EZ)].w
    ) / (2. * dx);
    let n = gradient / max(length(gradient), 1e-6);
    // Recover small vortices lost to numerical dissipation only in
    // the cooling plume. Limit the impulse by the local face speed.
    let cold = 1. - smoothstep(0.08, 0.42, products.y);
    let plume = condensed.source.w * cold * smoothstep(0.001, 0.06, products.x);
    let confinement = model.confinement * min(dx.x, min(dx.y, dx.z)) * cross(n, curls[i].xyz);
    let gain = 6.;
    let cap = select(0.12, 0.05, model.jet.w > 0.);
    let boost = min(gain * plume, cap * length(center(q)) / max(h * length(confinement), 1e-6));
    var lift = model.forcing.z * heat + model.forcing.w * smoke;
    if condensed.source.w > 0. {
        // Relative thermal expansion saturates at high temperature.
        lift = model.forcing.z * products.y / (0.62 + products.y) - model.forcing.w * products.x;
    }
    let buoyancy = vec3f(0., 0., lift);
    var flow = interpolate(p - h * cells[i].velocity.xyz / dx, false).xyz;
    // A finite breath produces transverse shear. Apply it to momentum
    // before projection, so the resolved wake transports every species.
    var draft = model.wind;
    if model.jet.w > 0. {
        flow = advected_velocity(i, p + delta, back);
        let axis = model.jet.xyz / max(length(model.jet.xyz), 1e-8);
        var offset = relative * model.radius;
        var radius = model.jet.w;
        var response = 3.;
        var amplitude = 1.;
        if model.wake.x > 0. {
            flow += exchange_momentum(q);
            // Spread the round inlet and taper the imposed momentum downstream.
            // Force its core locally. Downstream roll-up and lateral
            // entrainment evolve on the projected MAC faces.
            offset.z -= model.wake.w;
            let distance = max(0., dot(axis, offset));
            radius += model.wake.z * distance;
            amplitude = model.jet.w / radius * exp(-distance / (3.2 * model.jet.w));
            response += model.wake.y * exp(-distance / (1.75 * model.jet.w));
        }
        let radial = (offset - axis * dot(axis, offset)) / radius;
        let profile = exp(-dot(radial, radial));
        draft -= model.jet.xyz * (1. - amplitude * profile);
        flow = mix(flow, draft, 1. - exp(-h * (3. + (response - 3.) * profile)));
    } else {
        flow = mix(flow, draft, 1. - exp(-h * 3.));
    }
    flow += h * (buoyancy + (1. + boost) * confinement);
    // Open domain with a sponge layer at the sides and a fresh gas inlet.
    let edge = min(p, vec3f(model.size) - 1. - p);
    let interior = smoothstep(0., 3., min(edge.x, min(edge.y, p.z)));
    flow = mix(draft, flow, interior);
    output_cells[i].velocity = vec4f(flow, 0.);
}

fn divergence(p: vec3i) -> f32 {
    let negative = vec3f(velocity(p - EX).x, velocity(p - EY).y, velocity(p - EZ).z);
    return dot(velocity(p) - negative, 1. / model.spacing);
}

@compute @workgroup_size(256)
fn rhs(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&cells) {
        return;
    }
    pressure_out[id.x] = vec2f(pressure[id.x].x, divergence(position(id.x)));
}

fn potential(p: vec3i) -> f32 {
    if any(p < vec3i(0)) || any(p >= vec3i(model.size)) {
        return 0.;
    }
    return pressure[index(p)].x;
}

@compute @workgroup_size(256)
fn relax(@builtin(global_invocation_id) id: vec3u) {
    if id.x >= arrayLength(&pressure) {
        return;
    }
    let p = position(id.x);
    let neighbours = vec3f(
        potential(p + EX) + potential(p - EX),
        potential(p + EY) + potential(p - EY),
        potential(p + EZ) + potential(p - EZ)
    );
    let metric = 1. / (model.spacing * model.spacing);
    let div = pressure[id.x].y;
    let solution = (dot(neighbours, metric) - div) / dot(vec3f(2.), metric);
    // Damping avoids the alternating checkerboard mode when the previous
    // tick pressure is reused as the initial estimate.
    pressure_out[id.x] = vec2f(mix(pressure[id.x].x, solution, 0.75), div);
}

@compute @workgroup_size(256)
fn project(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if i >= arrayLength(&cells) {
        return;
    }
    let p = position(i);
    let adjacent = vec3f(potential(p + EX), potential(p + EY), potential(p + EZ));
    let gradient = (adjacent - pressure[i].x) / model.spacing;
    output_cells[i].velocity = vec4f(velocity(p) - gradient, pressure[i].y);
    output_cells[i].scalar = cells[i].scalar;
}
