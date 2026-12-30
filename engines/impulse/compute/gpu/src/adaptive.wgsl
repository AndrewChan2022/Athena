@group(0) @binding(10) var<storage,read_write> peak: array<atomic<u32>,2>;
// Sphere and Marker share two vec4 rows.
@group(0) @binding(11) var<storage,read> solids: array<Marker>;
@group(0) @binding(12) var<uniform> body_count: vec4u;

@compute @workgroup_size(256)
fn liquid_speed(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i<draw[1] {
        atomicMax(&peak[0],bitcast<u32>(length(points[i].vel.xyz)));
    }
    if i<body_count.x {
        atomicMax(&peak[1],bitcast<u32>(length(solids[i].vel.xyz)));
    }
}

@compute @workgroup_size(256)
fn grid_speed(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i>=draw[1] {
        return;
    }
    var speed = length(points[i].vel.xyz);
    if sim.mode>=2u {
        let c = history[i].affine;
        let rate = sqrt(dot(c[0],c[0])+dot(c[1],c[1])+dot(c[2],c[2]));
        speed += spacing()*rate;
    }
    if sim.mode>=rubber {
        speed += sim.floor_data.w*sqrt(hardening(i));
    }
    atomicMax(&peak[0],bitcast<u32>(speed));
}
