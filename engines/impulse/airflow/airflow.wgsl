// Packed source layout matches airflow/source.rs. The two ends of the
// pulse are stationary. Advect its phase at the decaying centerline speed.
fn envelope(clock: f32, window: vec2f) -> f32 {
    if window.y <= 0. {
        return 1.;
    }
    let phase = saturate((clock - window.x) / window.y);
    return 0.5 - 0.5 * cos(6.2831853 * phase);
}

// Finite shear layer. No velocity profile is prescribed downstream.
// Mirror RoundInlet::velocity in inlet.rs, including the angular basis.
fn round_inlet(delta: vec3f, k: u32, axial: f32) -> vec3f {
    let radius = params.sources[k].w;
    let axis = params.sources[k + 1u];
    let spec = params.sources[k + 2u];
    let pulse = params.region.z - spec.z;
    let options = params.sources[k + 3u];
    if axial >= options.x || pulse <= 0. || pulse >= spec.w {
        return vec3f(0.);
    }
    let radial = delta - axial * axis.xyz;
    let r = length(radial);
    let q = (r - radius) / spec.y;
    if q > 6. {
        return vec3f(0.);
    }
    let profile = 0.5 * (1. - tanh(q));
    let taper = 1. - smoothstep(0.5 * options.x, options.x, axial);
    let gain = envelope(params.region.z, spec.zw);
    var shape = profile;
    if r > 1e-7 && options.y > 0. {
        let up = select(vec3f(0.,1.,0.), vec3f(0.,0.,1.), abs(axis.z) < 0.9);
        let e = normalize(cross(axis.xyz, up));
        let theta = atan2(dot(radial,cross(axis.xyz,e)), dot(radial,e));
        let phase = 6.2831853 * options.z * axis.w * pulse / (2. * radius);
        let waves = 0.5 * cos(theta - phase) + 0.32 * sin(2. * theta + 1.73 * phase)
            + 0.18 * cos(4. * theta - 2.41 * phase);
        let shear = 4. * profile * (1. - profile) * min(1., r / radius);
        shape *= 1. + options.y * shear * waves;
    }
    return axis.xyz * (axis.w * gain * taper * shape);
}

fn source_velocity(point: vec3f, k: u32) -> vec3f {
    let outlet = params.sources[k];
    let axis = params.sources[k + 1u];
    let spec = params.sources[k + 2u];
    let clock = params.region.z;
    if spec.x == 1. {
        return axis.xyz * envelope(clock, spec.zw);
    }
    if spec.x == 4. {
        let gain = envelope(clock, spec.zw);
        if gain <= 0. {
            return vec3f(0.);
        }
        let center = outlet.xyz + axis.xyz * (spec.y * (clock - spec.z));
        let relative = (point - center) / outlet.w;
        let s = dot(relative, axis.xyz);
        let normal = relative - s * axis.xyz;
        let through = 1. - 0.5 * dot(normal, normal);
        let shape = exp(-0.5 * dot(relative, relative));
        return axis.w * gain * shape * (through * axis.xyz + 0.5 * s * normal);
    }
    let delta = point - outlet.xyz;
    let axial = dot(delta, axis.xyz);
    if axial < 0. {
        return vec3f(0.);
    }
    if spec.x == 5. {
        return round_inlet(delta, k, axial);
    }
    let radius = outlet.w + spec.y * axial;
    let transit = axial * (1. + 0.5 * spec.y * axial / outlet.w) / axis.w;
    let speed = axis.w * outlet.w / radius * envelope(clock - transit, spec.zw);
    let radial = (delta - axial * axis.xyz) / radius;
    let r2 = dot(radial, radial);
    if spec.x == 3. {
        let fan = params.sources[k + 3u];
        let r = sqrt(r2);
        let gain = saturate((r - fan.y) / 0.12) * saturate((1. - r) / 0.12);
        return speed * gain * (axis.xyz + fan.x * cross(axis.xyz, radial));
    }
    let profile = exp(-0.5 * r2);
    let ratio = select((1. - profile) / max(r2, 1e-4), 0.5 - 0.125 * r2, r2 < 1e-4);
    return speed * (axis.xyz * profile + radial * (spec.y * (profile - ratio) * exp(-r2 / 64.)));
}

fn airflow(q: vec3f) -> vec4f {
    let h = params.step_data.xyz;
    let origin = vec3f(0., params.origin_y.x, params.region.x);
    let center = origin + (q + 0.5) * h;
    var value = vec4f(0.);
    for (var k = 0u; k < u32(params.region.w); k++) {
        let spec = params.sources[4u * k + 2u];
        if spec.x == 5. && params.region.z >= spec.z {
            // The fourth channel selects the longer shear-layer memory.
            value.w = max(value.w, params.sources[4u * k].w);
            if params.region.z >= spec.z + spec.w {
                continue;
            }
        }
        value.x += source_velocity(center + vec3f(0.5 * h.x, 0., 0.), 4u * k).x;
        value.y += source_velocity(center + vec3f(0., 0.5 * h.y, 0.), 4u * k).y;
        value.z += source_velocity(center + vec3f(0., 0., 0.5 * h.z), 4u * k).z;
    }
    return value;
}

// One shared open fraction for each positive face. The empty configuration
// uses a single all-open entry for compatibility with unbounded gas studies.
@group(0) @binding(8) var<storage, read> cuts: array<vec4f>;

fn wall(i: u32) -> vec4f {
    return cuts[min(i, arrayLength(&cuts) - 1u)];
}

fn minus_area(p: vec3i) -> vec3f {
    return vec3f(wall(index(p - X)).x, wall(index(p - Y)).y, wall(index(p - Z)).z);
}

fn constrain(i: u32, velocity: vec4f) -> vec4f {
    let aperture = wall(i);
    let u = select(vec3f(0.), velocity.xyz * aperture.w, aperture.xyz > vec3f(0.));
    return vec4f(u, select(0., velocity.w, aperture.w > 0.));
}
