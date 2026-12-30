struct Particle {
    position_radius: vec4f,
    velocity_life: vec4f,
}

struct Params {
    acceleration_dt: vec4f,
    surface: vec4f,
}

@group(0) @binding(0) var<storage,read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage,read_write> draw: array<u32>;
@group(0) @binding(2) var<storage,read_write> temporary: array<Particle>;
@group(0) @binding(3) var<storage,read_write> live: array<u32>;
@group(0) @binding(4) var<storage,read> offsets: array<u32>;
@group(0) @binding(5) var<uniform> params: Params;
@group(0) @binding(6) var<storage,read_write> slots: array<vec2u>;
@group(0) @binding(7) var<storage,read_write> old_slots: array<vec2u>;

@compute @workgroup_size(256)
fn spawn(@builtin(global_invocation_id) gid: vec3u) {
    let dst = draw[1]+gid.x;
    if gid.x < arrayLength(&temporary) && dst < arrayLength(&particles) {
        particles[dst] = temporary[gid.x];
        slots[dst].y += 1u;
    }
}

@compute @workgroup_size(256)
fn finish_spawn(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x == 0u {
        draw[1] = min(arrayLength(&particles),draw[1]+arrayLength(&temporary));
    }
}

@compute @workgroup_size(256)
fn integrate(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= arrayLength(&particles) {
        return;
    }
    old_slots[i] = slots[i];
    live[i] = 0u;
    if i >= draw[1] {
        return;
    }
    let p = particles[i];
    let dt = params.acceleration_dt.w;
    let lifetime = p.velocity_life.w-dt;
    if lifetime <= 0.0 {
        return;
    }
    let r = p.position_radius.w;
    var v = (p.velocity_life.xyz + params.acceleration_dt.xyz*dt)/(1.0+params.surface.x*dt);
    var x = p.position_radius.xyz + dt*v;
    if x.z < params.surface.y+r {
        x.z = params.surface.y+r;
        v = vec3f(v.xy*params.surface.w, max(v.z,-params.surface.z*v.z));
    }
    temporary[i] = Particle(vec4f(x,r),vec4f(v,lifetime));
    live[i] = 1u;
}

@compute @workgroup_size(256)
fn scatter(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    let n = arrayLength(&particles);
    if i >= n {
        return;
    }
    // Stable partition of the entire permutation keeps dead slots unique.
    let count = offsets[n - 1u] + live[n - 1u];
    let dst = select(count + (i - offsets[i]), offsets[i], live[i] != 0u);
    slots[dst] = old_slots[i];
    if live[i] != 0u {
        particles[offsets[i]] = temporary[i];
    }
    if i+1u == n {
        draw[1] = offsets[i]+live[i];
    }
}
