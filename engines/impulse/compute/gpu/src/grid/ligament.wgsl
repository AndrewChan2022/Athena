// One persistent neck per terminal marker. A zero anchor means detached.
// Tension acts on both endpoints via a linked list per anchor. No readback
// of either the spatial index or the neck history is required.
struct Midspan {
    // Persistent material IDs plus one. The two ends drain independently.
    ends: vec2u,
    lengths: vec2f,
    radii: vec2f,
    support: f32,
}

struct Neck {
    anchor: u32,
    span: f32,
    radius: f32,
    next: u32,
    impulse: vec3f,
    cut: u32,
    bead: Midspan,
}

struct Section {
    tip: vec4f,
    root: vec4f,
}

struct BreakRecord {
    position: vec3f,
    index: u32,
    velocity: vec3f,
    radius: f32,
    curl: vec3f,
    source: u32,
}

@group(0) @binding(9) var<storage, read_write> sections: array<Section>;
@group(0) @binding(10) var<storage, read_write> necks: array<Neck>;
@group(0) @binding(11) var<storage, read_write> heads: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> events: array<BreakRecord>;
@group(0) @binding(13) var<storage, read_write> pool: array<Marker>;
@group(0) @binding(14) var<storage, read_write> counters: array<atomic<u32>>;

@group(0) @binding(15) var<storage, read_write> claims: array<atomic<u32>>;

const pi = 3.14159265;

// Interpolate between inertial and viscous neck-thinning times.
// Axial viscous stress scales with 3 nu. A drained side of an interior
// bead stays at zero while its other side continues to thin.
fn mobility(radius: f32) -> f32 {
    if sim.law.z <= 0. {
        return 1.;
    }
    let scale = sqrt(sim.material.x * max(radius, 0.));
    return scale / (scale + 3. * sim.law.z);
}

// Control volume of a stretching cylinder. Estimate inward flux through
// its moving base from *live* upstream markers in a one-sided kernel.
// Their actual mass and momentum already advect on the grid. Update only
// the subgrid cross-section here, never create or copy particle volume.
fn replenish(root: Marker, tip: Marker, radius: f32, full: f32) -> f32 {
    if sim.law.w == 0. || radius <= 0. || radius >= full {
        return radius;
    }
    let x = tip.pos.xyz - root.pos.xyz;
    let span = length(x);
    let axis = x / span;
    let stretch = dot(tip.vel.xyz - root.vel.xyz, axis);
    if stretch <= 0. {
        return radius;
    }
    let s = sim.law.x;
    let depth = min(2. * s, bins.lower_pitch.w);
    let width = min(max(full, s), bins.lower_pitch.w);
    let center = bin_at(root.pos.xyz);
    var flux = 0.;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var j = run.x; j < run.y; j++) {
            let q = points[ids[j]];
            let dx = root.pos.xyz - q.pos.xyz;
            let along = dot(dx, axis);
            let lateral = dx - along * axis;
            if q.pos.w <= 0. || along <= 0. || along >= depth || dot(lateral, lateral) >= width * width {
                continue;
            }
            let approach = dot(q.vel.xyz - root.vel.xyz, axis);
            flux += clamp(approach, 0., stretch) * (1. - along / depth);
        }
    }
    if flux <= 0. {
        return radius;
    }
    // Integrate Q dt / (pi L). The triangular kernel integrates to depth/2.
    // Limit the estimate to the inlet area and the undrained local support.
    let rate = min(pi * width * width * stretch, 2. * flux * s * s * s / depth);
    let area = radius * radius + sim.gravity_dt.w * rate / (pi * span);
    atomicAdd(&counters[5], 1u);
    return min(full, sqrt(area));
}

// Slender-jet dispersion in the linear regime. Long waves grow slowly.
// Once a neck has lost half its radius, local inertial thinning dominates.
fn growth(kr: f32, radius: f32, full: f32) -> f32 {
    let band = sqrt(max(0., 1. - kr * kr));
    if sim.material.z <= 0. {
        return band;
    }
    let linear = smoothstep(0.50, 0.95, radius / full);
    return band * mix(1., 2. * kr, linear);
}

// A secondary drop is a real marker between two slender, extending
// links. Reserve half the volume in the bead and apportion the
// remaining half between its two bridges. No mass leaves the grid
// until both links have failed.
// Both ends are constrained, giving k = pi/L instead of the free-tip
// quarter wave. The grid already applies surface tension to this fluid.
fn midspan(i: u32, ends: vec2u, old: Midspan, support: f32) -> bool {
    let p = points[i];
    let a = points[ends.x - 1u];
    let b = points[ends.y - 1u];
    let s = sim.law.x;
    let da = a.pos.xyz - p.pos.xyz;
    let db = b.pos.xyz - p.pos.xyz;
    let spans = vec2f(length(da), length(db));
    if min(a.pos.w, b.pos.w) <= 0. || any(spans <= vec2f(s)) {
        return false;
    }
    if dot(da, db) > -0.75 * spans.x * spans.y {
        return false;
    }
    let extension = vec2f(dot(da, a.vel.xyz - p.vel.xyz), dot(db, b.vel.xyz - p.vel.xyz));
    let mass = select(support, old.support, all(old.ends == ends));
    let full = sqrt(vec2f(0.25 * mass * s * s * s / pi) / spans);
    var r = full;
    if all(old.ends == ends) {
        // Stretch the same material. Losing neighbors as a jet extends
        // must not remove volume from an already tracked neck.
        r = old.radii * sqrt(old.lengths / spans);
        if sim.law.w > 0. {
            r.x = replenish(a, p, r.x, full.x);
            r.y = replenish(b, p, r.y, full.y);
        }
    } else if any(extension <= vec2f(0.)) {
        return false;
    }
    let kr = pi * r / spans;
    if any(kr >= vec2f(1.)) {
        return false;
    }
    let instability = vec2f(growth(kr.x, r.x, full.x), growth(kr.y, r.y, full.y));
    let rate = 0.5 * sim.gravity_dt.w * sqrt(sim.material.x) * instability;
    let left = max(vec2f(0.), r * sqrt(r) - rate * vec2f(mobility(r.x), mobility(r.y)));
    r = pow(left, vec2f(2. / 3.));
    // Publish both physical radii, even if one side has drained first.
    // The surface must lose its connection before the slot is released.
    let section = atomicAdd(&counters[1], 2u);
    atomicAdd(&counters[2], 2u);
    sections[section] = Section(vec4f(p.pos.xyz, r.x), vec4f(a.pos.xyz, full.x));
    sections[section + 1u] = Section(vec4f(p.pos.xyz, r.y), vec4f(b.pos.xyz, full.y));
    if all(r <= vec2f(0.08 * s)) {
        necks[i].cut = 1u;
        necks[i].bead = Midspan(ends, spans, r, mass);
        atomicAdd(&counters[3], 1u);
    } else {
        atomicAdd(&counters[4], 1u);
        necks[i].bead = Midspan(ends, spans, r, mass);
    }
    return true;
}

@compute @workgroup_size(256)
fn thin(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    let old = necks[i];
    necks[i] = Neck();
    let p = points[i];
    let s = sim.law.x;
    let sigma = sim.material.x;
    if p.pos.w <= 0. || sigma <= 0. {
        return;
    }
    let center = bin_at(p.pos.xyz);
    let reach = min(3.5 * s, bins.lower_pitch.w);
    var direction = vec3f(0.);
    var count = 0u;
    var moment = mat3x3f();
    var extension = 0.;
    // Resolve the whole cross-section. Nearest-marker spacing by itself
    // mostly measures transverse packing, even in strongly extending jets.
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var j = run.x; j < run.y; j++) {
            let id = ids[j];
            if id == i || points[id].pos.w <= 0. {
                continue;
            }
            let dx = p.pos.xyz - points[id].pos.xyz;
            let rr = dot(dx, dx);
            if rr >= reach * reach || rr <= 1e-10 * s * s {
                continue;
            }
            if sim.law.y > 0. || sim.law.w > 0. {
                moment += mat3x3f(dx * dx.x, dx * dx.y, dx * dx.z);
            }
            count++;
            if count > 32u {
                return;
            }
            let axis = dx * inverseSqrt(rr);
            direction += axis;
            extension += dot(p.vel.xyz - points[id].vel.xyz, axis);
        }
    }
    // Resolve longitudinal support, not transverse nearest-neighbor
    // distances in the terminal lobes. Keep both endpoint identities
    // during thinning. A flat sheet or a compact cluster has no axis.
    if sim.law.y > 0. && count <= 32u {
        let prior = old.bead;
        if count < 2u && prior.ends.x != 0u {
            if midspan(i, prior.ends, prior, 1.) {
                return;
            }
        } else if count >= 2u && (prior.ends.x != 0u || extension > 0.) {
            let trace = moment[0].x + moment[1].y + moment[2].z;
            var axis = moment[0];
            if moment[1].y > moment[0].x {
                axis = moment[1];
            }
            if moment[2].z > max(moment[0].x, moment[1].y) {
                axis = moment[2];
            }
            for (var step = 0; step < 3; step++) {
                axis = normalize(moment * axis);
            }
            // A broad fan or sheet edge can have a dominant axis without
            // being a cylinder. Require a slender cross-section to start a
            // new neck and use hysteresis to follow one already stretching.
            var alignment = 0.66;
            if sim.law.w > 0. {
                alignment = select(0.84, 0.74, prior.ends.x != 0u);
            }
            if dot(axis, moment * axis) > alignment * trace {
                var pair = prior.ends;
                if pair.x == 0u {
                    var bounds = vec2f(s);
                    for (var k = 0; k < 9; k++) {
                        let run = interval(center, k);
                        for (var j = run.x; j < run.y; j++) {
                            let id = ids[j];
                            let dx = points[id].pos.xyz - p.pos.xyz;
                            if points[id].pos.w <= 0. || dot(dx, dx) >= reach * reach {
                                continue;
                            }
                            let distance = dot(axis, dx);
                            let side = select(0u, 1u, distance > 0.);
                            let along = abs(distance);
                            if along > bounds[side] || (along == bounds[side] && id + 1u < pair[side]) {
                                bounds[side] = along;
                                pair[side] = id + 1u;
                            }
                        }
                    }
                }
                if all(pair != vec2u(0u)) && midspan(i, pair, prior, f32(count + 1u)) {
                    return;
                }
            }
        }
    }
    var anchor = 0u;
    let tracked = old.anchor != 0u;
    if count == 0u && tracked {
        anchor = old.anchor - 1u;
        if points[anchor].pos.w <= 0. {
            return;
        }
    } else {
        let coherence = select(0.74, 0.63, tracked);
        if count == 0u || length(direction) < coherence * f32(count) {
            return;
        }
        if !tracked && (count < 2u || extension <= 0.) {
            return;
        }
        // A free end has one outward-facing extremum. Use the material
        // point farthest down its axis to measure longitudinal stretch.
        let axis = normalize(direction);
        if sim.law.w > 0. {
            let trace = moment[0].x + moment[1].y + moment[2].z;
            let axial = dot(axis, moment * axis);
            if axial < select(0.84, 0.74, tracked) * trace {
                return;
            }
        }
        var longest = 0.;
        for (var k = 0; k < 9; k++) {
            let run = interval(center, k);
            for (var j = run.x; j < run.y; j++) {
                let id = ids[j];
                let dx = p.pos.xyz - points[id].pos.xyz;
                if points[id].pos.w <= 0. || dot(dx, dx) >= reach * reach {
                    continue;
                }
                let along = dot(dx, axis);
                if along < -0.05 * s {
                    return;
                }
                if along > longest || (along == longest && id < anchor) {
                    longest = along;
                    anchor = id;
                }
            }
        }
        if longest <= s {
            return;
        }
    }
    let delta = p.pos.xyz - points[anchor].pos.xyz;
    let span = length(delta);
    // A tracked pair may coalesce between two accepted intervals.
    if span <= s {
        return;
    }
    let axis = delta / span;
    // The subgrid section contains the sampled volume over the axial span.
    // With a fixed root and a free end the lowest mode spans a quarter
    // wavelength. Drainage advances only in the unstable band k r < 1.
    let volume = s * s * s;
    let dt = sim.gravity_dt.w;
    let support = max(f32(count), 1.);
    let full = sqrt(support * volume / (pi * span));
    var radius = full;
    if tracked {
        radius = min(radius, old.radius * sqrt(old.span / span));
        radius = replenish(points[anchor], p, radius, full);
    }
    let kr = 0.5 * pi * radius / span;
    let unstable = growth(kr, radius, full);
    let drain = 0.5 * dt * sqrt(sigma) * unstable;
    let remaining = max(0., radius * sqrt(radius) - drain * mobility(radius));
    radius = pow(remaining, 2. / 3.);
    if radius <= 0.08 * s {
        necks[i].cut = 1u;
        necks[i].bead.support = support;
        necks[i].bead.ends.x = anchor + 1u;
        return;
    }
    // Resultant axial tension in a cylindrical bridge is pi sigma r
    // after subtracting the pressure thrust. Limit unresolved retraction.
    let dv = min(pi * sigma * radius * dt / (volume * support), 0.2 * span / dt);
    let previous_head = atomicExchange(&heads[anchor], i + 1u);
    necks[i] = Neck(anchor + 1u, span, radius, previous_head, -axis * dv, 0u, Midspan());
    let index = atomicAdd(&counters[1], 1u);
    sections[index] = Section(vec4f(p.pos.xyz, radius), vec4f(points[anchor].pos.xyz, full));
    if unstable > 0. {
        atomicAdd(&counters[2], 1u);
    }
}

// Resolve the bead volume against actual material neighbors before
// invalidating any slots. A normalized distance key breaks ties by ID.
// A cut cannot claim the other side of its own failed link or a new cut.
@compute @workgroup_size(256)
fn gather_bead(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] || necks[i].cut == 0u {
        return;
    }
    let bead = necks[i].bead;
    let s = sim.law.x;
    let p = points[i];
    let center = bin_at(p.pos.xyz);
    let volume = max(1., 0.5 * bead.support);
    let radius = s * pow(0.75 * volume / pi, 1. / 3.);
    let reach = min(radius + 0.5 * s, bins.lower_pitch.w);
    // Compare relative kinetic energy per unit mass with capillary
    // energy per unit mass. Fast satellites retain independent motion.
    let limit = 2. * sim.material.x / radius;
    for (var k = 0; k < 9; k++) {
        let run = interval(center, k);
        for (var j = run.x; j < run.y; j++) {
            let id = ids[j];
            let q = points[id];
            if q.pos.w <= 0. || necks[id].cut != 0u || any(bead.ends == vec2u(id + 1u)) {
                continue;
            }
            let delta = p.pos.xyz - q.pos.xyz;
            // A cut must leave the upstream half of each bridge on the rim.
            // Claims are resolved against the live marker IDs before release.
            if sim.law.w > 0. {
                let first = p.pos.xyz - points[bead.ends.x - 1u].pos.xyz;
                if dot(delta, first) > 0.5 * dot(first, first) {
                    continue;
                }
                if bead.ends.y > 0u {
                    let second = p.pos.xyz - points[bead.ends.y - 1u].pos.xyz;
                    if dot(delta, second) > 0.5 * dot(second, second) {
                        continue;
                    }
                }
            }
            let rr = dot(delta, delta) / (reach * reach);
            let dv = p.vel.xyz - q.vel.xyz;
            if rr >= 1. || dot(dv, dv) > limit {
                continue;
            }
            let priority = 4095u - u32(4094. * rr);
            atomicMax(&claims[id], (priority << 20u) | i);
        }
    }
}

@compute @workgroup_size(256)
fn separate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw[1] {
        return;
    }
    let p = pool[i];
    if p.pos.w <= 0. {
        return;
    }
    var impulse = necks[i].impulse;
    var link = atomicLoad(&heads[i]);
    while link != 0u {
        let neck = necks[link - 1u];
        impulse -= neck.impulse;
        link = neck.next;
    }
    let velocity = p.vel.xyz + impulse;
    let claim = atomicLoad(&claims[i]);
    if necks[i].cut == 0u && claim == 0u {
        pool[i].vel = vec4f(velocity, p.vel.w);
        return;
    }
    let a = history[i].affine;
    let curl = vec3f(a[1].z - a[2].y, a[2].x - a[0].z, a[0].y - a[1].x);
    let slot = atomicAdd(&counters[0], 1u);
    let source = select(i, claim & 1048575u, claim != 0u);
    events[slot] = BreakRecord(p.pos.xyz, i, velocity, p.pos.w, curl, source);
    history[i].affine = mat3x3f();
    pool[i].pos.w = -p.pos.w;
    pool[i].vel = vec4f(0., 0., 0., p.vel.w);
}
