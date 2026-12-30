struct Marker {
    pos: vec4f,
    vel: vec4f,
}

// Stable slots and equal particle masses. Only send markers inside the
// requested regions to the parcel allocator. Overlapping regions share a
// single record so no two parcels can withdraw the same volume.
struct Record {
    position: vec3f,
    index: u32,
    velocity: vec3f,
    radius: f32,
    curl: vec3f,
    source: u32,
}

// Same 112-byte layout as History in common.wgsl.
struct LiquidHistory {
    affine: mat3x3f,
    strain: mat3x3f,
    plastic: vec4f,
}

@group(0) @binding(0) var<storage, read_write> pool: array<Marker>;
@group(0) @binding(1) var<storage, read> draw_args: array<u32>;
@group(0) @binding(2) var<storage, read> regions: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> records: array<Record>;
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> history: array<LiquidHistory>;

@compute @workgroup_size(256)
fn neighbours(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw_args[1] || pool[i].pos.w <= 0. {
        return;
    }
    let p = pool[i];
    for (var j = 0u; j < arrayLength(&regions); j++) {
        let delta = p.pos.xyz - regions[j].xyz;
        if dot(delta, delta) <= regions[j].w * regions[j].w {
            let out = atomicAdd(&counts[0], 1u);
            let c = history[i].affine;
            let curl = vec3f(c[1].z - c[2].y, c[2].x - c[0].z, c[0].y - c[1].x);
            records[out] = Record(p.pos.xyz, i, p.vel.xyz, p.pos.w, curl, i);
            return;
        }
    }
}

@compute @workgroup_size(256)
fn contacts(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw_args[1] || pool[i].pos.w <= 0. {
        return;
    }
    for (var j = 0u; j < arrayLength(&regions); j++) {
        let delta = pool[i].pos.xyz - regions[j].xyz;
        if dot(delta, delta) <= regions[j].w * regions[j].w {
            atomicAdd(&counts[j], 1u);
        }
    }
}

// Each pair is the parcel end position and summed radii, followed by
// parcel displacement and step duration. Test relative motion over the
// accepted step. Markers are locally ballistic over this short interval.
@compute @workgroup_size(256)
fn swept_contacts(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= draw_args[1] || pool[i].pos.w <= 0. {
        return;
    }
    let p = pool[i];
    for (var j = 0u; j < arrayLength(&regions) / 2u; j++) {
        let end = regions[j * 2u];
        let motion = regions[j * 2u + 1u];
        let delta = p.pos.xyz - end.xyz;
        let relative = p.vel.xyz * motion.w - motion.xyz;
        let initial = delta - relative;
        let along = dot(initial, relative);
        // A pre-existing contact at pinch-off is not a new crossing.
        // Even without a crossing, fully immersed centers return to bulk.
        let radius2 = end.w * end.w;
        let embedded = dot(delta, delta) <= 0.25 * radius2;
        if !embedded && (along >= 0. || dot(initial, initial) < radius2) {
            continue;
        }
        let time = clamp(-along / max(dot(relative, relative), 1e-20), 0., 1.);
        let closest = initial + time * relative;
        if dot(closest, closest) <= radius2 {
            atomicAdd(&counts[j], 1u);
        }
    }
}

@compute @workgroup_size(256)
fn apply_records(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= arrayLength(&records) {
        return;
    }
    let r = records[gid.x];
    if r.radius < 0. {
        // The parcel now owns the affine moment, even on same-tick returns.
        history[r.index].affine = mat3x3f();
    }
    pool[r.index].pos = vec4f(r.position, r.radius);
    pool[r.index].vel = vec4f(r.velocity, pool[r.index].vel.w);
}
