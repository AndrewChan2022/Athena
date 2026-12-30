// Tea light. The four uniforms are elapsed time, extinction, draft and output width.
// Coordinates below use a 768 by 432 camera gate, with the wax center as origin.
@group(0) @binding(0) var<uniform> settings: vec4f;

@vertex
fn vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return vec4f(2.0 * corner - 1.0, 0.0, 1.0);
}

fn hash(p: vec2f) -> f32 {
    let v = fract(p.xyx * vec3f(0.1031, 0.1030, 0.0973));
    let q = v + dot(v, v.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let w = f * f * (3.0 - 2.0 * f);
    let a = mix(hash(i), hash(i + vec2f(1, 0)), w.x);
    let b = mix(hash(i + vec2f(0, 1)), hash(i + vec2f(1, 1)), w.x);
    return mix(a, b, w.y);
}

fn bell(x: f32) -> f32 {
    return exp(-x * x);
}

fn disc(v: vec2f, center: vec2f, radius: f32, blur: f32) -> f32 {
    let r = length(v - center);
    return 1.0 - smoothstep(radius - blur, radius + blur, r);
}

// Clipping the defocus disc against an offset pupil produces cat-eye highlights.
fn bokeh(p: vec2f, center: vec2f, size: f32, edge: f32) -> f32 {
    let d = p - center;
    let shift = (center - vec2f(384, 216)) * 0.115;
    let a = length(d - shift);
    let b = length(d + shift);
    let r = max(a, b) / size;
    let disk = 1.0 - smoothstep(1.0 - edge, 1.0 + edge, r);
    return disk * (0.87 + 0.19 * r * r) + 0.085 * bell((r - 0.97) * 38.0);
}

fn backdrop(p: vec2f) -> vec3f {
    var col = vec3f(0.025, 0.027, 0.013);
    col += vec3f(0.096, 0.06, 0.009) * bell(length(p - vec2f(580, 124)) / 358.0);
    col += vec3f(0.12, 0.104, 0.035) * bokeh(p, vec2f(486, 107), 107.0, 0.08);
    col += vec3f(0.075, 0.08, 0.037) * bokeh(p, vec2f(122, 302), 123.0, 0.1);
    col += vec3f(0.29, 0.26, 0.15) * bokeh(p, vec2f(832, 13), 136.0, 0.07);
    col += vec3f(0.13, 0.11, 0.043) * bokeh(p, vec2f(636, 388), 110.0, 0.06);
    col += vec3f(0.88, 0.88, 0.78) * bokeh(p, vec2f(624, 17), 119.0, 0.038);
    col += vec3f(0.16, 0.13, 0.035) * bell(length(p - vec2f(624, 17)) / 131.0);
    return col;
}

// The cylinder's front half maps the environment onto a brushed aluminum sleeve.
fn cup(p: vec2f, lit: f32, behind: vec3f) -> vec3f {
    let radius = 105.0 + min(0.0, p.y) * 0.04;
    let u = clamp(p.x / radius, -1.0, 1.0);
    let front = sqrt(max(0.0, 1.0 - u * u));
    let theta = asin(u);
    let base = p.y + 10.0 * front + 86.0;
    let lip = p.y + 14.0 * front;
    let edge = abs(p.x) - radius;
    let shape = max(edge, max(-base, lip));
    let stain = noise(vec2f(theta * 28.0, p.y * 0.21)) - 0.5;
    let brush = noise(vec2f(theta * 9.0, p.y * 2.8)) - 0.5;
    let angle = theta + 0.03 * stain + 0.006 * brush + 0.024 * sin(p.y * 0.053);
    var metal = vec3f(0.095, 0.099, 0.103);
    metal += vec3f(0.145, 0.133, 0.098) * bell((angle + 0.01) * 2.25);
    metal += vec3f(0.28, 0.28, 0.264) * bell((angle - 0.54) * 3.4);
    metal += vec3f(0.11, 0.12, 0.23) * bell((angle - 1.17) * 5.5);
    metal += vec3f(0.16, 0.098, 0.035) * bell((angle + 1.32) * 8.0);
    metal += vec3f(0.09, 0.10, 0.14) * bell((angle + 0.88) * 14.0);
    metal *= 0.82 + 0.18 * smoothstep(0.0, 85.0, base) + 0.07 * brush + 0.12 * stain;
    metal += vec3f(0.085, 0.044, 0.014) * lit * bell(lip / 16.0);
    let roll = bell((base - 4.0) / 5.0);
    metal = mix(metal, vec3f(0.083, 0.055, 0.028), roll * 0.84);
    metal += vec3f(0.29, 0.213, 0.103) * bell((base - 2.2) / 1.2) * (0.34 + 0.66 * bell((u + 0.55) * 3.0));
    metal += vec3f(0.19, 0.17, 0.15) * bell((lip + 2.2) / 1.1);
    var col = mix(behind, metal, 1.0 - smoothstep(-1.0, 1.0, shape));
    let waxRadius = length(p * vec2f(1.0 / 104.5, 1.0 / 14.0));
    let waxLight = 0.88 + 0.08 * u - 0.14 * waxRadius * waxRadius;
    var wax = vec3f(0.94, 0.86, 0.71) * waxLight;
    wax += vec3f(0.13, 0.148, 0.194) * bell((u + 0.84) * 3.0);
    wax += vec3f(0.22, 0.22, 0.18) * bell((u - 0.35) * 11.0);
    wax += vec3f(0.77, 0.61, 0.46) * lit * (1.0 - 0.4 * waxRadius);
    wax -= vec3f(0.23, 0.21, 0.16) * bell(length(p * vec2f(0.21, 0.31)));
    let rim = bell((waxRadius - 0.972) * 33.0);
    wax += rim * vec3f(0.28, 0.18, 0.078);
    col = mix(col, wax, 1.0 - smoothstep(0.94, 1.05, waxRadius));
    return col;
}

fn table(p: vec2f, lit: f32) -> vec3f {
    let dust = hash(floor(p));
    let grain = noise(p * vec2f(0.025, 0.31));
    let metal = cup(vec2f(p.x + grain * 2.5, -96.0 - (96.0 + p.y) * 0.85), lit, vec3f(0.028));
    var c = vec3f(0.041, 0.036, 0.023) + metal * 0.56;
    c += vec3f(0.165, 0.115, 0.05) * bell((p.x - 153.0) / 89.0);
    c += vec3f(0.13, 0.107, 0.061) * lit * bell((p.x + 6.0) / 35.0);
    c *= 0.89 + 0.14 * grain + 0.03 * dust;
    let contact = max(0.0, -p.y - 94.0);
    c *= 1.0 - 0.78 * bell(contact / 4.4) * bell(p.x / 109.0);
    c += vec3f(0.064, 0.054, 0.04) * smoothstep(0.985, 1.0, dust) * grain;
    return c;
}

fn fire(p: vec2f, t: f32, power: f32) -> vec3f {
    let height = (62.0 + 1.7 * sin(4.3 * t) + 1.4 * sin(7.6 * t)) * power;
    let f = (p.y - 15.0) / max(height, 0.01);
    let y = clamp(f, 0.0, 1.0);
    let sway = 2.4 * sin(2.2 * t) + 1.8 * sin(3.9 * t) - 2.0;
    let x = p.x - y * y * sway + (1.0 - power) * 26.0 * y;
    let profile = 14.4 * sqrt(max(0.0, 4.0 * y * (1.0 - y))) * (1.36 - y) * sqrt(power);
    let axial = max(-f, f - 1.0) * height;
    let dist = max(abs(x) - profile, axial) + smoothstep(0.87, 1.0, y) * 0.35 * abs(x);
    let blue = vec3f(0.075, 0.21, 0.97) * bell((dist + 0.45) / 3.4) * bell((y - 0.085) * 7.0);
    let halo = bell((abs(x) - profile * 0.57) / 8.7) * bell(axial * 0.008);
    let shell = vec3f(0.66, 0.36, 0.205) * halo;
    let white = vec3f(1.54, 1.42, 1.39) * (1.0 - smoothstep(-2.0, 2.0, dist));
    let heat = vec3f(0.24, 0.135, 0.06) * bell(length(vec2f(x, p.y - 44.0)) / 44.0);
    let guard = smoothstep(11.0, 22.0, p.y) * (1.0 - smoothstep(13.0 + height, 22.0 + height, p.y));
    return power * (heat + guard * (blue + shell * smoothstep(0.1, 0.56, y) + white * smoothstep(0.045, 0.24, y)));
}

// Integrate a thin, curled sheet along the view axis. Flow coordinates follow
// the draft. Front and rear folds attenuate each other by Beer transmittance.
fn plume(p: vec2f, t: f32, draft: f32) -> f32 {
    let distance = -p.x;
    if (distance < -2.0 || distance > 380.0 || p.y < -70.0 || p.y > 260.0) {
        return 0.0;
    }
    let x = max(0.0, distance) / draft;
    let width = 1.4 + 0.212 * x;
    let phase = 0.048 * x - 2.4 * t;
    let drift = 23.0 + x * 0.29 + width * (0.4 * sin(phase * 0.84) + 0.13 * sin(phase * 1.79));
    let v = (p.y - drift) / width;
    if (abs(v) > 3.5) {
        return 0.0;
    }
    let flow = vec2f(phase, v);
    let bend = (noise(flow * 0.93) - 0.5) * 0.6 + (noise(flow * 2.05) - 0.5) * 0.23;
    let flutter = (noise(flow * 4.7) - 0.5) * 0.12;
    var transmittance = 1.0;
    for (var i = 0; i < 24; i += 1) {
        let z = (f32(i) + 0.5) / 6.0 - 2.0;
        let wave = 0.87 * sin(phase * 0.85 + 2.9 * z) + 0.35 * sin(3.7 * z - phase);
        let fold = v - wave - bend - flutter - 0.32 * sin(v * 3.2 + z + phase);
        let sheet = bell(5.8 * fold) + 0.34 * bell(2.3 * fold);
        let density = bell(z * 0.94) * sheet;
        transmittance *= exp(-0.119 * density);
    }
    return (1.0 - transmittance) * smoothstep(-1.0, 7.0, x) * exp(-x / 219.0) * (1.0 - smoothstep(190.0, 330.0, x));
}

@fragment
fn pixel(@builtin(position) coord: vec4f) -> @location(0) vec4f {
    let t = settings.x;
    let out = settings.y;
    let lit = 1.0 - smoothstep(0.02, 0.22, out);
    let gate = coord.xy * 768.0 / settings.w;
    let p = (gate - mix(vec2f(391, 250), vec2f(401, 268), out)) * vec2f(1, -1);
    var col = backdrop(gate - vec2f(10, 19) * out);
    let horizon = p.y + 57.0 + p.x * 0.018;
    if (horizon < 2.0) {
        col = mix(table(p, lit), col, smoothstep(-2.0, 2.0, horizon));
    }
    col = cup(p, lit, col);
    let wick = max(abs(p.x + 0.6 * sin(p.y * 0.32)) - 3.1, abs(p.y - 12.0) - 12.0);
    let charcoal = mix(vec3f(0.71, 0.54, 0.36), vec3f(0.025, 0.018, 0.018), smoothstep(-2.0, 11.0, p.y));
    col = mix(col, charcoal, 1.0 - smoothstep(-0.7, 0.9, wick));
    col += fire(p, t, lit);
    let ember = vec3f(1.12, 0.46, 0.095) * bell(length(p - vec2f(0, 23.5)) / 4.0);
    col += ember + vec3f(1.0, 0.95, 0.68) * disc(p, vec2f(-1, 24), 1.72, 0.8);
    if (out > 0.15) {
        let reveal = 1.0 - smoothstep(out * 400.0 - 105.0, out * 400.0, -p.x);
        let opacity = plume(p, t, settings.z) * reveal * smoothstep(0.15, 0.32, out);
        col = mix(col, vec3f(0.83, 0.85, 0.92), opacity);
    }
    return vec4f(col, 1.0);
}
