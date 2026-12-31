// The panel buffer ends in a tree. u = (flux, parent, left, right),
// v = (object+1, lookup object+1, lookup leaf, unused).
fn emitter(index: u32) -> Panel {
    return panels[frame.panels + index];
}

fn importance(node: Panel, o: vec3f) -> f32 {
    let d = node.center - o;
    return node.u.x / max(1e-30, max(dot(d, d), node.area * node.area));
}

fn split_probability(node: Panel, o: vec3f) -> f32 {
    let a = importance(emitter(bitcast<u32>(node.u.z)), o);
    let b = importance(emitter(bitcast<u32>(node.u.w)), o);
    return clamp(a / max(a + b, 1e-30), 0.01, 0.99);
}

fn cone_pdf(o: vec3f, leaf: Panel) -> f32 {
    let delta = leaf.center - o;
    let r2 = leaf.area * leaf.area;
    let d2 = dot(delta, delta);
    if (d2 <= r2) {
        return PHASE_PDF;
    }
    let x = min(1.0, r2 / d2);
    let width = x / (1.0 + sqrt(1.0 - x));
    return 1.0 / (TAU * max(width, 1e-12));
}

// Recover the competing light density for a BSDF or phase-function hit.
fn mesh_pdf(o: vec3f, object: u32) -> f32 {
    var lo = 0u;
    var hi = frame.meshes;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (bitcast<u32>(emitter(mid).v.y) < object) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo == frame.meshes || bitcast<u32>(emitter(lo).v.y) != object) {
        return 0.0;
    }
    var index = bitcast<u32>(emitter(lo).v.z);
    var pdf = cone_pdf(o, emitter(index));
    while (index != 0u) {
        let parent = bitcast<u32>(emitter(index).u.y);
        let node = emitter(parent);
        let p = split_probability(node, o);
        pdf *= select(1.0 - p, p, index == bitcast<u32>(node.u.z));
        index = parent;
    }
    return pdf;
}

fn emitter_radiance(node: u32, s: Surface) -> vec3f {
    let color = optics[node].absorption.rgb;
    // The same modulation applies to camera hits and sampled light paths.
    if optics[node].model.z > 0. {
        return color * s.base;
    }
    if (node < frame.texture_nodes) {
        let address = atlas_word(node).x & 0x7fffffffu;
        if (address != 0u && atlas_word(address).x != 0u) {
            return color * s.base;
        }
    }
    return color;
}

fn sample_mesh(o: vec3f, sigma: vec3f, current: u32, rng: ptr<function, u32>) -> LightSample {
    return sample_mesh_boundary(o, sigma, sigma, vec3f(0.0), vec2u(current), rng);
}

fn sample_mesh_boundary(o: vec3f, incident: vec3f, opposite: vec3f, offset: vec3f,
                        owners: vec2u, rng: ptr<function, u32>) -> LightSample {
    let proposal = propose_mesh(o, rng);
    return resolve_mesh(proposal, o, incident, opposite, offset, owners, rng);
}

// Split tree traversal from visibility. DI can compare several directions
// and trace only the winner. The cone is a proposal, not a surface hit.
struct MeshProposal {
    light: LightSample,
    object: u32,
}

fn propose_mesh(o: vec3f, rng: ptr<function, u32>) -> MeshProposal {
    var leaf = emitter(0u);
    var mass = 1.0;
    while (bitcast<u32>(leaf.v.x) == 0u) {
        let p = split_probability(leaf, o);
        let left = random(rng) < p;
        mass *= select(1.0 - p, p, left);
        leaf = emitter(select(bitcast<u32>(leaf.u.w), bitcast<u32>(leaf.u.z), left));
    }
    let object = bitcast<u32>(leaf.v.x) - 1u;
    let delta = leaf.center - o;
    let pdf = cone_pdf(o, leaf);
    let uv = pair(rng);
    var dir = isotropic(uv);
    if (length(delta) > leaf.area) {
        let z = 1.0 - uv.x / (TAU * pdf);
        let r = sqrt(max(0.0, 1.0 - z * z));
        dir = basis(normalize(delta)) * vec3f(r * cos(TAU * uv.y), r * sin(TAU * uv.y), z);
    }
    let limit = length(delta) + leaf.area;
    let color = optics[object].absorption.rgb;
    return MeshProposal(LightSample(dir, limit, color, max(1e-30, mass * pdf)), object);
}

fn resolve_mesh(proposal: MeshProposal, o: vec3f, incident: vec3f, opposite: vec3f,
                offset: vec3f, owners: vec2u, rng: ptr<function, u32>) -> LightSample {
    let object = proposal.object;
    let dir = proposal.light.dir;
    let crosses = dot(dir, offset) < 0.0;
    let sigma = select(incident, opposite, crosses);
    let start = o + select(offset, -offset, crosses);
    let hit = shadow_hit(start, dir, proposal.light.distance, select(owners.x, owners.y, crosses), 0u);
    var emission = vec3f(0.0);
    if (hit.t >= 0.0 && instances[hit.index].node == object
        && nearest_panel(start, dir, hit.t).distance >= hit.t) {
        emission = emitter_radiance(object, mapped_surface(hit, start, dir))
            * transmittance(sigma, hit.t) * visibility(start, dir, hit.t, rng);
    }
    return LightSample(dir, hit.t, emission, proposal.light.pdf);
}
