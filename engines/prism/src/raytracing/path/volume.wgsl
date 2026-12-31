// Cell-centred trilinear interpolation with clamped edges.
@group(0) @binding(9) var<storage, read> voxels: array<vec4f>;

fn tracking_rate() -> f32 {
    if (frame.grid_size.w != 0u) {
        return clamp(voxels[frame.grid_size.w].x, 0.0, frame.grid_min.w);
    }
    return frame.grid_min.w;
}

fn brick_index(q: vec3u) -> u32 {
    let n = (frame.grid_size.xyz + 7u) / 8u;
    return q.x + n.x * (q.y + n.y * q.z);
}

fn cell_at(q: vec3u) -> vec4f {
    if frame.grid_inverse.w > 0. {
        let start = bitcast<u32>(voxels[brick_index(q / 8u)].x);
        if start == 0u {
            return vec4f(0.);
        }
        let local = q % 8u;
        return voxels[start + local.x + 8u * (local.y + 8u * local.z)];
    }
    let n = frame.grid_size.xyz;
    return voxels[q.x + n.x * (q.y + n.y * q.z)];
}

fn volume_slice(a: vec3u, b: vec3u, z: u32, u: vec2f) -> vec4f {
    let lo = mix(cell_at(vec3u(a.xy, z)), cell_at(vec3u(b.x, a.y, z)), u.x);
    let hi = mix(cell_at(vec3u(a.x, b.y, z)), cell_at(vec3u(b.xy, z)), u.x);
    return mix(lo, hi, u.y);
}

fn coefficients(p: vec3f) -> vec4f {
    let n = frame.grid_size.xyz;
    let uvw = (p - frame.grid_min.xyz) * frame.grid_inverse.xyz;
    let q = clamp(uvw * vec3f(n) - 0.5, vec3f(0.0), vec3f(n - 1u));
    let a = vec3u(q);
    let b = min(a + 1u, n - 1u);
    let u = fract(q);
    return mix(volume_slice(a, b, a.z, u.xy), volume_slice(a, b, b.z, u.xy), u.z);
}

fn volume_interval(o: vec3f, d: vec3f, limit: f32) -> vec2f {
    let base = frame.grid_min.xyz - o;
    let extent = 1.0 / frame.grid_inverse.xyz;
    let inv = 1.0 / select(d, vec3f(1e-30), abs(d) < vec3f(1e-30));
    let a = base * inv;
    let b = (base + extent) * inv;
    let lo = min(a, b);
    let hi = max(a, b);
    return vec2f(max(0.0, max(lo.x, max(lo.y, lo.z))), min(limit, min(hi.x, min(hi.y, hi.z))));
}

// Walk brick faces in ray parameter space. A dense volume without a
// rate table takes a single interval. All estimators use identical bounds.
struct Traversal {
    brick: vec3i,
    step: vec3i,
    next: vec3f,
    stride: vec3f,
}

fn traversal(o: vec3f, d: vec3f, t: f32) -> Traversal {
    var walk: Traversal;
    walk.next = vec3f(FAR);
    if frame.grid_inverse.w == 0. {
        return walk;
    }
    let scale = frame.grid_inverse.xyz * vec3f(frame.grid_size.xyz) / 8.;
    let at = (o + d * t - frame.grid_min.xyz) * scale;
    let v = d * scale;
    let last = vec3i((frame.grid_size.xyz - 1u) / 8u);
    walk.brick = clamp(vec3i(floor(at)), vec3i(0), last);
    walk.step = select(vec3i(-1), vec3i(1), v > vec3f(0.));
    let edge = vec3f(walk.brick) + select(vec3f(0.), vec3f(1.), v > vec3f(0.));
    walk.stride = 1. / max(abs(v), vec3f(1e-30));
    let distance = abs(edge - at) * walk.stride;
    walk.next = select(vec3f(FAR), t + distance, abs(v) > vec3f(1e-30));
    return walk;
}

fn brick_segment(w: ptr<function, Traversal>, end: f32, global: f32) -> vec2f {
    if frame.grid_inverse.w == 0. {
        return vec2f(end, global);
    }
    let last = vec3i((frame.grid_size.xyz - 1u) / 8u);
    let page = brick_index(vec3u(clamp((*w).brick, vec3i(0), last)));
    let base = select(0u, frame.grid_size.w + 1u, frame.grid_inverse.w < 0.);
    let rate = clamp(voxels[base + page].y, 0., global);
    let next = (*w).next;
    let exit = min(next.x, min(next.y, next.z));
    let cross_axis = next <= vec3f(exit);
    (*w).brick += select(vec3i(0), (*w).step, cross_axis);
    (*w).next += select(vec3f(0.), (*w).stride, cross_axis);
    return vec2f(min(exit, end), rate);
}

// Restart exponential tracking at every majorant change. A zero rate is
// safe only when the entire trilinear footprint is empty.
fn visibility(o: vec3f, d: vec3f, limit: f32, rng: ptr<function, u32>) -> f32 {
    return ratio_visibility(o, d, limit, rng, 1.);
}

// More frequent, lower-weight null collisions reduce shadow variance.
fn ratio_visibility(o: vec3f, d: vec3f, limit: f32, rng: ptr<function, u32>, scale: f32) -> f32 {
    let global = tracking_rate();
    if global == 0. {
        return 1.;
    }
    let segment = volume_interval(o, d, limit);
    var start = segment.x;
    var walk = traversal(o, d, start);
    var weight = 1.;
    while start < segment.y && weight > 0. {
        let interval = brick_segment(&walk, segment.y, global);
        var t = start;
        start = interval.x;
        let rate = interval.y * scale;
        while rate > 0. && t < start && weight > 0. {
            t -= log(random(rng)) / rate;
            if t < start {
                weight *= saturate(1. - coefficients(o + d * t).w / rate);
            }
        }
    }
    return weight;
}

struct Flight {
    distance: f32,
    emission: vec3f,
}

fn flight(o: vec3f, d: vec3f, limit: f32, sigma: vec3f, rng: ptr<function, u32>) -> Flight {
    let global = tracking_rate();
    let segment = volume_interval(o, d, limit);
    var start = segment.x;
    var walk = traversal(o, d, start);
    var emitted = vec3f(0.);
    while start < segment.y {
        let interval = brick_segment(&walk, segment.y, global);
        var t = start;
        start = interval.x;
        while interval.y > 0. && t < start {
            t -= log(random(rng)) / interval.y;
            if t < start {
                let cell = coefficients(o + d * t);
                emitted += transmittance(sigma, t) * (cell.rgb / interval.y);
                if random(rng) * interval.y < cell.w {
                    return Flight(t, emitted);
                }
            }
        }
    }
    return Flight(-1., emitted);
}

const PHASE_PDF = 0.25 / PI;

fn isotropic(u: vec2f) -> vec3f {
    let z = 2.0 * u.x - 1.0;
    let r = sqrt(max(0.0, 1.0 - z * z));
    return vec3f(r * cos(TAU * u.y), r * sin(TAU * u.y), z);
}

// Both directions point along photon travel (or its reciprocal).
fn phase_pdf(incoming: vec3f, outgoing: vec3f, g: f32) -> f32 {
    let mu = clamp(dot(incoming, outgoing), -1., 1.);
    let d = 1. + g * g - 2. * g * mu;
    return PHASE_PDF * (1. - g * g) / (d * sqrt(d));
}

fn scatter_direction(incoming: vec3f, g: f32, u: vec2f) -> vec3f {
    if g == 0. {
        return isotropic(u);
    }
    // Algebraically cancel the division by g in the inverse CDF so
    // very small nonzero anisotropy remains well conditioned.
    let x = 2. * u.x - 1.;
    let d = 1. + g * x;
    let mu = clamp((2. * x + g * (3. + x * x + g * (2. * x + g * (x * x - 1.))))
                    / (2. * d * d), -1., 1.);
    let r = sqrt(max(0., 1. - mu * mu));
    return basis(incoming) * vec3f(r * cos(TAU * u.y), r * sin(TAU * u.y), mu);
}

// One connection per source gives N trials against one phase sample.
// Use the same effective mixture density on a subsequent panel or sky hit.
const ALL_LIGHTS = 0x80000000u;

fn direct_scatter(o: vec3f, incoming: vec3f, g: f32, sigma: vec3f, current: u32,
    rng: ptr<function, u32>, key: SampleKey) -> vec3f {
    // At thermal collisions on the first two path segments, stratify the discrete light
    // choice too. The original mixture PDF and complementary phase MIS
    // weight still apply. For a power-weighted rig, multiply each
    // conditional sample by the selection probability included in its PDF.
    let limit = select(6u, 16u, thermal_grid());
    if use_halton(key) && sources() <= limit && (thermal_grid() || !power_weighted_panels()) {
        var sum = vec3f(0.);
        for (var i = 0u; i < sources(); i++) {
            // Keep source coordinates independent of null-collision counts.
            let salt = hash(i + 0xb38f12adu);
            let sample = SampleKey(key.pixel ^ salt, key.ordinal, key.depth);
            let first = sample.depth == 0u;
            let uv = vec2f(halton(sample, select(29u, 5u, first)), halton(sample, select(31u, 19u, first)));
            var light: LightSample;
            if i == frame.panels {
                light = sample_environment(halton(sample, select(61u, 23u, first)), uv);
            } else {
                light = sample_panel(o, i, uv);
            }
            var relative = 1.;
            if power_weighted_panels() && i < frame.panels {
                relative = panels[i].emission.w * f32(frame.panels);
            }
            if relative > 0. {
                sum += relative * scatter_connection(o, incoming, g, sigma, current, light, rng, first);
            }
        }
        return sum / f32(sources());
    }
    let light = surface_light(o, rng, key);
    return scatter_connection(o, incoming, g, sigma, current, light, rng, false);
}

fn scatter_connection(o: vec3f, incoming: vec3f, g: f32, sigma: vec3f, current: u32,
    light: LightSample, rng: ptr<function, u32>, resolve: bool) -> vec3f {
    let limit = light.distance * 0.99998;
    if (light.pdf <= 0.0 || nearest_panel(o, light.dir, limit).distance < limit) {
        return vec3f(0.0);
    }
    if (shadow_hit(o, light.dir, limit, current, 4u).t >= 0.0) {
        return vec3f(0.0);
    }
    let pdf = phase_pdf(incoming, light.dir, g);
    let trials = select(1., f32(sources()), resolve && thermal_grid());
    let weight = power_weight(trials * light.pdf, pdf) * pdf / light.pdf;
    let transmission = ratio_visibility(o, light.dir, limit, rng, select(1., 4., resolve));
    let atten = transmittance(sigma, light.distance) * transmission;
    return light.emission * atten * weight;
}

fn thermal_grid() -> bool {
    return frame.grid_inverse.w == -2.;
}

// Interpolate coefficients before division to avoid bright scattering
// fringes at the boundary between dense smoke and an empty voxel.
fn local_optics(p: vec3f) -> vec4f {
    let n = frame.grid_size.xyz;
    let q = clamp((p - frame.grid_min.xyz) * frame.grid_inverse.xyz * vec3f(n) - 0.5,
        vec3f(0.), vec3f(n - 1u));
    let a = vec3u(q);
    let b = min(a + 1u, n - 1u);
    let f = fract(q);
    let start = arrayLength(&voxels) - frame.grid_size.w - 1u;
    var optical = vec4f(0.);
    var extinction = 0.;
    for (var i = 0u; i < 8u; i++) {
        let high = (vec3u(i, i >> 1u, i >> 2u) & vec3u(1u)) != vec3u(0u);
        let v = select(a, b, high);
        let u = select(1. - f, f, high);
        let index = v.x + n.x * (v.y + n.y * v.z);
        let w = u.x * u.y * u.z;
        optical += voxels[start + index] * w;
        extinction += voxels[index].w * w;
    }
    let result = optical / max(extinction, 1e-20);
    return vec4f(saturate(result.xyz), clamp(result.w, -0.99, 0.99));
}

// Along a ray the trilinear extinction inside a single interpolation
// cell is cubic. Two-point Gauss integration gives its optical depth.
fn segment_depth(o: vec3f, d: vec3f, a: f32, b: f32) -> f32 {
    let mid = 0.5 * (a + b);
    let radius = (b - a) * 0.28867513459;
    let lo = coefficients(o + d * (mid - radius)).w;
    let hi = coefficients(o + d * (mid + radius)).w;
    return 0.5 * (b - a) * (lo + hi);
}

// Follow a single exponential variate through resolved smoke. Split at
// voxel centres, including the two half cells against the grid boundary.
// Return the first collision, or a negative distance and unspent depth.
// A negative budget requests integration only, returning depth consumed.
fn invert_smoke(o: vec3f, d: vec3f, a: f32, b: f32, budget: f32) -> vec2f {
    let scale = frame.grid_inverse.xyz * vec3f(frame.grid_size.xyz);
    let velocity = d * scale;
    let cell = (o + d * a - frame.grid_min.xyz) * scale - 0.5;
    let stride = 1. / max(abs(velocity), vec3f(1e-30));
    let edge = floor(cell) + select(vec3f(0.), vec3f(1.), velocity > vec3f(0.));
    var next = select(vec3f(FAR), a + abs(edge - cell) * stride, abs(velocity) > vec3f(1e-30));
    var start = a;
    var depth = max(0., budget);
    while start < b {
        let stop = min(b, min(next.x, min(next.y, next.z)));
        let thickness = segment_depth(o, d, start, stop);
        if budget >= 0. && depth < thickness {
            var lo = start;
            var hi = stop;
            for (var i = 0u; i < 9u; i++) {
                let mid = 0.5 * (lo + hi);
                if segment_depth(o, d, start, mid) < depth {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return vec2f(0.5 * (lo + hi), 0.);
        }
        depth -= thickness;
        next += select(vec3f(0.), stride, next <= vec3f(stop));
        start = stop;
    }
    return vec2f(-1., select(depth, -depth, budget < 0.));
}

// Exact survival along a primary ray through the complete smoke grid.
// A luminous brick returns a sentinel to keep emission on the general path.
fn smoke_transmission(o: vec3f, d: vec3f, limit: f32) -> f32 {
    let segment = volume_interval(o, d, limit);
    var start = segment.x;
    var walk = traversal(o, d, start);
    var total = 0.;
    let global = tracking_rate();
    let last = vec3i((frame.grid_size.xyz - 1u) / 8u);
    while start < segment.y {
        let brick = brick_index(vec3u(clamp(walk.brick, vec3i(0), last)));
        if voxels[frame.grid_size.w + 1u + brick].x > 0. {
            return -1.;
        }
        let interval = brick_segment(&walk, segment.y, global);
        if interval.y > 0. && interval.x > start {
            total += invert_smoke(o, d, start, interval.x, -1.).y;
        }
        start = interval.x;
    }
    return exp(-total);
}

// Strata integrate emission up to the sampled real collision. Survival
// through smoke is already accounted for by free flight. Applying its
// transmittance again would double-count absorption and self-shadowing.
fn luminous_flight(o: vec3f, d: vec3f, limit: f32, sigma: vec3f, first: f32, resolve: bool, conditioned: bool, rng: ptr<function, u32>) -> Flight {
    let segment = volume_interval(o, d, limit);
    var start = segment.x;
    var walk = traversal(o, d, start);
    // Carry the residual optical depth across brick boundaries. This
    // keeps first-event stratification intact through empty space.
    var depth = -log(first);
    let global = tracking_rate();
    let last = vec3i((frame.grid_size.xyz - 1u) / 8u);
    let resolution = length(d * frame.grid_inverse.xyz * vec3f(frame.grid_size.xyz));
    var emitted = vec3f(0.);
    while start < segment.y {
        let brick = brick_index(vec3u(clamp(walk.brick, vec3i(0), last)));
        let luminous = voxels[frame.grid_size.w + 1u + brick].x > 0.;
        let interval = brick_segment(&walk, segment.y, global);
        var stop = interval.x;
        var collision = false;
        var t = start;
        // Retain null tracking for thin intervals and later bounces.
        // Both estimators pass an exponential residual to the next brick.
        if resolve && !luminous && interval.y > 0. && (conditioned || (stop - start) * interval.y > 0.01) {
            let result = invert_smoke(o, d, start, stop, depth);
            if result.x >= 0. {
                return Flight(result.x, emitted);
            }
            depth = result.y;
            start = stop;
            continue;
        }
        while interval.y > 0. && t < stop {
            let thickness = (stop - t) * interval.y;
            if depth >= thickness {
                depth -= thickness;
                break;
            }
            t += depth / interval.y;
            if random(rng) * interval.y < coefficients(o + d * t).w {
                stop = t;
                collision = true;
                break;
            }
            depth = -log(random(rng));
        }
        if luminous && stop > start {
            let count = max(1u, u32(ceil((stop - start) * resolution * 0.55)));
            let step = (stop - start) / f32(count);
            let offset = random(rng);
            for (var i = 0u; i < count; i++) {
                let x = start + step * (f32(i) + offset);
                emitted += transmittance(sigma, x) * coefficients(o + d * x).rgb * step;
            }
        }
        if collision {
            return Flight(stop, emitted);
        }
        start = interval.x;
    }
    return Flight(-1., emitted);
}

// The proposal covers a cone towards the measured luminous region.
// Inside that region sample the full sphere. Outside the cone ordinary
// path continuation retains unit weight.
fn emission_cone(o: vec3f) -> vec4f {
    if !thermal_grid() || frame.mis == 0u {
        return vec4f(0.);
    }
    let bounds = voxels[arrayLength(&voxels) - 1u];
    if bounds.w <= 0. {
        return vec4f(0.);
    }
    let center = frame.grid_min.xyz + bounds.xyz;
    if distance(o, center) <= bounds.w {
        return vec4f(0., 0., 1., 2.);
    }
    return guide_axis(o, vec4f(center, bounds.w));
}

fn sample_cone_light(cone: vec4f, rng: ptr<function, u32>) -> vec3f {
    let u = pair(rng);
    let z = 1. - cone.w * u.x;
    let r = sqrt(max(0., 1. - z * z));
    return basis(cone.xyz) * vec3f(r * cos(TAU * u.y), r * sin(TAU * u.y), z);
}

fn competing_volume_pdf(cone: vec4f, d: vec3f) -> f32 {
    if cone.w <= 0. || dot(cone.xyz, d) < 1. - cone.w {
        return 0.;
    }
    return 1. / (TAU * cone.w);
}

// Sample distance along a direct light ray in the angular coordinate
// atan((t - center) / scale). The probability density has full support
// even when the flame splits. The directional MIS density is unchanged.
fn flame_connection(o: vec3f, d: vec3f, sigma: vec3f, current: u32,
                    rng: ptr<function, u32>) -> vec3f {
    let interval = volume_interval(o, d, FAR);
    if interval.x >= interval.y {
        return vec3f(0.);
    }
    let panel = nearest_panel(o, d, interval.y);
    let h = shadow_hit(o, d, panel.distance, current, 0u);
    let end = select(panel.distance, h.t, h.t >= 0.);
    if end <= interval.x {
        return vec3f(0.);
    }
    let bounds = voxels[arrayLength(&voxels) - 1u];
    let center = dot(frame.grid_min.xyz + bounds.xyz - o, d);
    let scale = max(0.4 * bounds.w, 0.00001);
    let angles = atan((vec2f(interval.x, end) - center) / scale);
    let step = (angles.y - angles.x) / 3.;
    let offset = random(rng);
    var light = vec3f(0.);
    // Shared ratio tracking up to successive sample distances. A small
    // optical depth needs only a few draws from the global majorant.
    let rate = tracking_rate();
    if rate <= 0. {
        return vec3f(0.);
    }
    var t = interval.x - log(random(rng)) / rate;
    var survival = 1.;
    for (var k = 0u; k < 3u; k++) {
        let slope = tan(angles.x + (f32(k) + offset) * step);
        let x = clamp(center + scale * slope, interval.x, end);
        let value = coefficients(o + d * x).rgb;
        if all(value == vec3f(0.)) {
            continue;
        }
        while t < x {
            survival *= saturate(1. - coefficients(o + d * t).w / rate);
            t -= log(random(rng)) / rate;
        }
        let jacobian = scale * (1. + slope * slope);
        light += transmittance(sigma, x) * value * (survival * jacobian * step);
    }
    return light;
}
