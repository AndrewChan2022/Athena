// Conditional panel power distribution. The sky keeps its ordinary camera
// probability. Both NEE and BSDF-hit panel densities use the rounded mass.
fn focused() -> bool {
    return (u32(frame.transport.x) & 8u) != 0u;
}

fn power_weighted_panels() -> bool {
    return (frame.di.w & 64u) != 0u;
}

fn power_panel(u: f32) -> u32 {
    var lo = 0u;
    var hi = frame.panels - 1u;
    while lo < hi {
        let mid = (lo + hi) / 2u;
        if panels[mid].u.w <= u {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn pick_source(u: f32) -> u32 {
    let scaled = u * f32(sources());
    if power_weighted_panels() && scaled < f32(frame.panels) {
        return power_panel(min(scaled / f32(frame.panels), 0.99999994));
    }
    return min(u32(scaled), sources() - 1u);
}

const FOCUS_SHARE: f32 = 0.9;

// Sample the projections of individual moving interfaces on the sky launch
// plane. The full disk covers unselected objects. Count every overlapping
// projection in the density, including objects behind the first surface.
fn focused_sky(sky: LightSample, pick: f32, uv: vec2f, chance: f32) -> EmissionRay {
    let bound = frame.emission_bound;
    var total = 0.;
    for (var i = 0u; i < 8u; i++) {
        let r = frame.launch_targets[i].w;
        total += r * r;
    }
    let share = select(0., FOCUS_SHARE, total > 0.);
    var disk_bound = bound;
    if pick < share {
        var residual = pick * total / share;
        for (var i = 0u; i < 8u; i++) {
            let sphere = frame.launch_targets[i];
            residual -= sphere.w * sphere.w;
            if residual <= 0. && sphere.w > 0. {
                disk_bound = sphere;
                break;
            }
        }
    }
    let axes = basis(sky.dir);
    let relative = disk_bound.xyz - bound.xyz;
    let offset = vec2f(dot(relative, axes[0]), dot(relative, axes[1])) + disk(uv) * disk_bound.w;
    var covers = 0.;
    for (var i = 0u; i < 8u; i++) {
        let sphere = frame.launch_targets[i];
        if sphere.w == 0. {
            break;
        }
        let center = sphere.xyz - bound.xyz;
        let delta = offset - vec2f(dot(center, axes[0]), dot(center, axes[1]));
        if dot(delta, delta) <= sphere.w * sphere.w {
            covers += 1.;
        }
    }
    let density = ((1. - share) / (bound.w * bound.w) + share * covers / max(total, 1e-30)) / PI;
    let flux = sky.emission / max(1e-30, sky.pdf * f32(sources()) * chance * density);
    let origin = bound.xyz + axes * vec3f(offset, frame.transport.w);
    return EmissionRay(origin, -sky.dir, flux, 0u);
}

// Rotate the panel tangent into the cone without the polar seam of basis().
// Only forward-facing axes are selected, so the denominator stays >= 1.
fn focused_panel(light: Panel, point: vec2f, pick: f32, uv: vec2f, chance: f32) -> EmissionRay {
    let n = normalize(cross(light.u.xyz, light.v.xyz));
    let tangent = normalize(light.u.xyz);
    let o = light.center + light.u.xyz * (point.x - 0.5) + light.v.xyz * (point.y - 0.5)
        + n * (frame.radius * 0.000008);
    var cones: array<vec4f, 8>;
    var total = 0.;
    for (var i = 0u; i < 8u; i++) {
        let sphere = frame.launch_targets[i];
        if sphere.w == 0. {
            break;
        }
        let axis = guide_axis(o, sphere);
        if dot(axis.xyz, n) > 0. {
            cones[i] = axis;
            total += axis.w;
        }
    }
    let share = select(0., FOCUS_SHARE, total > 0.);
    var d = mat3x3f(tangent, cross(n, tangent), n) * vec3f(disk(uv), sqrt(1. - uv.x));
    if pick < share {
        var residual = pick * total / share;
        for (var i = 0u; i < 8u; i++) {
            let cone = cones[i];
            residual -= cone.w;
            if residual <= 0. && cone.w > 0. {
                let axis = cone.xyz;
                let t = tangent - (axis + n) * (dot(axis, tangent) / (1. + dot(axis, n)));
                let z = 1. - uv.x * cone.w;
                let xy = sqrt(max(0., 1. - z * z)) * vec2f(cos(TAU * uv.y), sin(TAU * uv.y));
                d = normalize(mat3x3f(t, cross(axis, t), axis) * vec3f(xy, z));
                break;
            }
        }
    }
    var covers = 0.;
    for (var i = 0u; i < 8u; i++) {
        let cone = cones[i];
        if cone.w > 0. && dot(d, cone.xyz) >= 1. - cone.w {
            covers += 1.;
        }
    }
    let cosine = max(0., dot(n, d));
    let pdf = (1. - share) * cosine / PI + share * covers / (TAU * max(total, 1e-30));
    let power = light.area * cosine / max(1e-30, chance * light.emission.w * pdf);
    return EmissionRay(o, d, light.emission.xyz * power, 1u);
}

// A new shifted Halton set per iteration. Reusing the seed across frames
// couples the launch coordinates without reusing any prior visibility or flux.
fn focused_launch(slot: u32) -> EmissionRay {
    let key = SampleKey(hash(0x53ac120bu ^ frame.start), slot, 0u);
    let choice = halton(key, 2u);
    let point = vec2f(halton(key, 3u), halton(key, 5u));
    let pick = halton(key, 7u);
    let uv = vec2f(halton(key, 11u), halton(key, 13u));
    var env = 0.;
    if frame.env_size.x > 0u && frame.emission_bound.w > 0. {
        env = select(0.2, 1., frame.panels == 0u);
    }
    if choice < env {
        return focused_sky(sample_environment(choice / env, point), pick, uv, env);
    }
    if frame.panels == 0u {
        return EmissionRay();
    }
    let index = power_panel(min((choice - env) / (1. - env), 0.99999994));
    return focused_panel(panels[index], point, pick, uv, 1. - env);
}
