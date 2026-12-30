// One lane owns a complete 2x2x2 MAC block. Reclassify each tick. Only
// exposed parents construct child cells and solve a local pressure system.
// Shared exterior faces inherit the parent normal speed on all four subfaces,
// so restriction returns the exact coarse flux without a second global solve.
@group(0) @binding(10) var<storage, read_write> candidate: array<Marker>;
@group(0) @binding(11) var<storage, read_write> trial: array<History>;

fn exposed(q: vec3i) -> bool {
    if any(q <= vec3i(0)) || any(q + vec3i(1) >= vec3i(sim.cells)) {
        return false;
    }
    var faces = 0u;
    var opposite = false;
    for (var a = 0u; a < 3u; a++) {
        let lo = previous[address(q - axes[a])].w;
        let hi = previous[address(q + axes[a])].w;
        if lo < 0. || hi < 0. {
            return false;
        }
        faces += u32(lo == 0.) + u32(hi == 0.);
        opposite = opposite || (lo == 0. && hi == 0.);
    }
    return opposite || faces >= 3u;
}

fn child(local: vec3f) -> u32 {
    return dot(vec3u(local >= vec3f(0.5)), vec3u(1, 2, 4));
}


struct Patch {
    cell: vec3i,
    level: u32,
    bound: f32,
}

struct PatchResult {
    split: u32,
    bound: f32,
}

// Estimate the curvature of the marker colour isosurface directly on a
// refined face. For C = sum (1 - |d|^2)^3, use the tangential trace of
// -Hessian(C) / |gradient(C)|. Sample across patch and bin boundaries.
fn face_curvature(x: vec3f, width: f32, outward: vec3f) -> f32 {
    let center = bin_at(x);
    var g = vec3f(0.);
    var mass = 0.;
    var diagonal = vec3f(0.);
    var cross_terms = vec3f(0.);
    for (var row = 0; row < 9; row++) {
        let run = interval(center, row);
        for (var j = run.x; j < run.y; j++) {
            let marker = points[ids[j]].pos;
            let d = (x - marker.xyz) / width;
            let t = 1. - dot(d, d);
            if t <= 0. || marker.w <= 0. {
                continue;
            }
            mass += t * t;
            g += t * t * d;
            diagonal += t * d * d;
            cross_terms += t * d * d.yzx;
        }
    }
    let magnitude = length(g);
    if magnitude <= 0.04 * mass || dot(g, outward) <= 0. {
        return 0.;
    }
    let n = g / magnitude;
    let tangent = dot(diagonal, vec3f(1.) - n * n) - 2. * dot(cross_terms, n * n.yzx);
    return (2. * mass - 4. * tangent) / (magnitude * width);
}

// Linear projection is used separately for velocity detail and pressure
// jumps. A FLIP marker must receive the full force increment even at 100% FLIP.
fn patch_pressure(mask: u32, rhs: array<f32, 8>, squared: f32) -> array<f32, 8> {
    var residual = rhs;
    var direction = rhs;
    var pressure: array<f32, 8>;
    var rr = squared;
    // Empty children have zero pressure. With all children occupied the
    // closed block has a constant null mode and the paired fluxes sum to zero.
    let tolerance = max(1e-14, rr * 1e-12);
    for (var iter = 0u; iter < 8u && rr > tolerance; iter++) {
        var applied: array<f32, 8>;
        var dot_product = 0.;
        for (var k = 0u; k < 8u; k++) {
            if (mask & (1u << k)) != 0u {
                let value = 3. * direction[k] - direction[k ^ 1u]
                    - direction[k ^ 2u] - direction[k ^ 4u];
                applied[k] = value;
                dot_product += direction[k] * value;
            }
        }
        if dot_product <= 1e-16 {
            break;
        }
        let alpha = rr / dot_product;
        var next = 0.;
        for (var k = 0u; k < 8u; k++) {
            pressure[k] += alpha * direction[k];
            residual[k] -= alpha * applied[k];
            next += residual[k] * residual[k];
        }
        for (var k = 0u; k < 8u; k++) {
            direction[k] = residual[k] + (next / rr) * direction[k];
        }
        rr = next;
    }
    return pressure;
}

// Child patches inherit the parent face field. Project only the finer
// velocity variation with zero normal correction at every block boundary.
fn solve_patch(block: Patch, first: u32, end: u32) -> PatchResult {
    let scale = f32(1u << block.level);
    let h = spacing() / scale;
    let dt = sim.gravity_dt.w;
    var speed = 0.;
    var mass_velocity: array<vec4f, 8>;
    var total = vec4f(0);
    var mask = 0u;
    for (var s = first; s < end; s++) {
        let p = points[ids[s]];
        let cell = (p.pos.xyz - bins.lower_pitch.xyz) * scale / spacing();
        if p.pos.w < 0. || any(vec3i(floor(cell)) != block.cell) {
            continue;
        }
        speed = max(speed, length(candidate[ids[s]].pos.xyz - p.pos.xyz));
        let k = child(fract(cell));
        let value = vec4f(p.vel.xyz, 1.);
        mass_velocity[k] += value;
        total += value;
        mask |= 1u << k;
    }
    if countOneBits(mask) < 2u {
        return PatchResult(0u, 0.);
    }
    // Fade the detail before its local time step approaches the CFL limit.
    // Coarsening leaves the last admissible parent solution in place.
    let courant = 2. * speed / h;
    if courant >= 0.9 {
        return PatchResult(0u, 0.);
    }
    let dx = 0.5 * h;
    let strength = sim.material.x * sim.law.y;
    // Coarsen rather than exceed the explicit capillary time scale.
    if strength * dt * dt > 0.25 * dx * dx * dx {
        return PatchResult(0u, 0.);
    }
    let size = spacing() * pow(sim.law.x, 1. / 3.);
    let width = min(2. * spacing(), max(2.5 * dx, 1.8 * size));
    if block.level == 0u {
        atomicAdd(&status.refined, 1u);
    } else {
        atomicAdd(&status.deeper[block.level - 1u], 1u);
    }
    let fade = (1. - smoothstep(0.55, 0.90, courant)) / scale;
    let mean = total.xyz / total.w;
    var detail: array<vec3f, 8>;
    var residual: array<f32, 8>;
    var surface: array<vec3f, 8>;
    var surface_rhs: array<f32, 8>;
    var surface_rr = 0.;
    var rr = 0.;
    var peak = 0.;
    // The base interpolation is linear in the normal coordinate. Its
    // divergence equals the coarse divergence everywhere. Solve for the
    // missing variation on the twelve internal faces in velocity units.
    for (var k = 0u; k < 8u; k++) {
        if mass_velocity[k].w == 0. {
            continue;
        }
        var flux = 0.;
        let corner = vec3f(f32(k & 1u), f32((k >> 1u) & 1u), f32(k >> 2u));
        let center = bins.lower_pitch.xyz + (2. * vec3f(block.cell) + corner + 0.5) * dx;
        for (var a = 0u; a < 3u; a++) {
            let bit = 1u << a;
            let both = mass_velocity[k] + mass_velocity[k ^ bit];
            let value = fade * (both[a] / both.w - mean[a]);
            detail[k][a] = value;
            let sign = select(1., -1., (k & bit) != 0u);
            flux += sign * value;
            if strength > 0. && mass_velocity[k ^ bit].w == 0. {
                let outward = sign * vec3f(axes[a]);
                let kappa = face_curvature(center + 0.5 * dx * outward, width, outward);
                let jump = dt * strength * clamp(kappa, -2. / dx, 2. / dx) / dx;
                surface[k][a] = -sign * jump;
                surface_rhs[k] += jump;
            }
        }
        residual[k] = -flux;
        surface_rr += surface_rhs[k] * surface_rhs[k];
        peak = max(peak, abs(flux - surface_rhs[k]));
        rr += flux * flux;
    }
    atomicMax(&status.fine_before, bitcast<u32>(block.bound + 2. * peak / h));

    var pressure = patch_pressure(mask, residual, rr);
    var surface_pressure: array<f32, 8>;
    if surface_rr > 0. {
        surface_pressure = patch_pressure(mask, surface_rhs, surface_rr);
    }
    var active_surface = false;
    peak = 0.;
    for (var k = 0u; k < 8u; k++) {
        if mass_velocity[k].w == 0. {
            continue;
        }
        var flux = 0.;
        for (var a = 0u; a < 3u; a++) {
            let bit = 1u << a;
            let sign = select(1., -1., (k & bit) != 0u);
            detail[k][a] += sign * (pressure[k] - pressure[k ^ bit]);
            surface[k][a] += sign * (surface_pressure[k] - surface_pressure[k ^ bit]);
            active_surface = active_surface || abs(surface[k][a]) > 1e-7;
            detail[k][a] += surface[k][a];
            flux += sign * detail[k][a];
        }
        peak = max(peak, abs(flux));
    }
    if active_surface {
        atomicAdd(&status.capillary[block.level], 1u);
    }
    let bound = block.bound + 2. * peak / h;
    atomicMax(&status.fine_after, bitcast<u32>(bound));

    // Interpolate the internal faces back to markers. The normal correction
    // vanishes at either exterior face. FLIP retains its incremental component.
    // One scale factor for the whole block preserves the projected flux.
    var max_change = 0.;
    for (var k = 0u; k < 8u; k++) {
        max_change = max(max_change, length(detail[k]));
    }
    let limiter = min(1., (0.95 - courant) * h / (2. * dt * max(max_change, 1e-10)));
    for (var s = first; s < end; s++) {
        let j = ids[s];
        let p = points[j];
        let cell = (p.pos.xyz - bins.lower_pitch.xyz) * scale / spacing();
        if p.pos.w < 0. || any(vec3i(floor(cell)) != block.cell) {
            continue;
        }
        let local = fract(cell);
        let k = child(local);
        let shape = vec3f(1.) - abs(2. * local - vec3f(1.));
        let correction = limiter * shape * detail[k];
        let x = candidate[j].pos.xyz + dt * correction;
        let force = limiter * shape * surface[k];
        let v = candidate[j].vel.xyz + (1. - sim.material.w) * correction + sim.material.w * force;
        let local_cfl = 2. * length(x - p.pos.xyz) / h;
        if !all(abs(v) < vec3f(1e30)) || !(local_cfl < 1e30) {
            atomicOr(&status.failure, 8u);
            continue;
        }
        check_courant(local_cfl);
        candidate[j].pos = vec4f(x, p.pos.w);
        candidate[j].vel = vec4f(v, p.vel.w);
        if sim.mode == 2u {
            for (var a = 0u; a < 3u; a++) {
                let slope = select(2., -2., local[a] >= 0.5);
                trial[j].affine[a][a] += limiter * slope * detail[k][a] / h;
            }
        }
    }
    var split = 0u;
    if block.level + 1u < u32(sim.wall_velocity.w) {
        for (var k = 0u; k < 8u; k++) {
            // Refine only supported subcells on an exposed block. Marker
            // positions, not interpolated coarse values, drive the next P2G.
            if mass_velocity[k].w >= 2. && countOneBits(mask) < 8u {
                split |= 1u << k;
            }
        }
    }
    return PatchResult(split, bound);
}

@compute @workgroup_size(256)
fn refine(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let q = coord(i);
    if i >= arrayLength(&nodes) || previous[i].w <= 0. || !exposed(q) {
        return;
    }
    let h = spacing();
    let origin = bins.lower_pitch.xyz;
    let center = origin + (vec3f(q) + 0.5) * h;
    // Never overwrite the sphere boundary treatment or its reaction.
    if sim.sphere.w > 0. && distance(center, sim.sphere.xyz) < sim.sphere.w + 2.5 * h {
        return;
    }

    // Bins are aligned with pairs of coarse cells. Each particle has a
    // unique parent, even when a candidate crosses a face during this step.
    let bin = linear_bin(bin_at(center));
    let first = offsets[bin];
    let end = offsets[bin + 1u];
    let divergence = abs(nodes[address(q + axes[0])].x - nodes[i].x
        + nodes[address(q + axes[1])].y - nodes[i].y
        + nodes[address(q + axes[2])].z - nodes[i].z) / h;
    // Depth first traversal, at most 1 + 7 * (max_depth - 1) pending nodes.
    var stack: array<Patch, 15>;
    stack[0] = Patch(q, 0u, divergence);
    var pending = 1u;
    while pending != 0u {
        pending -= 1u;
        let block = stack[pending];
        let result = solve_patch(block, first, end);
        for (var k = 0u; k < 8u; k++) {
            if (result.split & (1u << k)) != 0u {
                let offset = vec3i(i32(k & 1u), i32((k >> 1u) & 1u), i32(k >> 2u));
                stack[pending] = Patch(2 * block.cell + offset, block.level + 1u, result.bound);
                pending += 1u;
            }
        }
    }
}
