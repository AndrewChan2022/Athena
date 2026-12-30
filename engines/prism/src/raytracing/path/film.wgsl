// Symmetric, nonabsorbing film between identical exterior media.
// Sum the internal reflections for each linear polarisation separately.
fn airy(r: f32, phase: vec3f) -> vec3f {
    let power = r * r;
    let numerator = 2.0 * power * (1.0 - cos(phase));
    return numerator / max(vec3f(1e-12), (1.0 - power) * (1.0 - power) + numerator);
}

fn film_reflectance(mu: f32, ior: f32, thickness: f32) -> vec3f {
    if (thickness <= 0.0 || ior == 1.0) {
        return vec3f(0.0);
    }
    let ct = sqrt(max(0.0, 1.0 - (1.0 - mu * mu) / (ior * ior)));
    let rs = (mu - ior * ct) / (mu + ior * ct);
    let rp = (ior * mu - ct) / (ior * mu + ct);
    let phase = (2.0 * TAU * ior * thickness * ct) / vec3f(650.0, 530.0, 460.0);
    return 0.5 * (airy(rs, phase) + airy(rp, phase));
}

fn film_cell(base: u32, i: u32) -> f32 {
    return optics[base + 1u + i / 4u].absorption[i % 4u];
}

fn film_thickness(film: Optics, p: vec3f) -> f32 {
    let size = film.absorption.xy;
    let base = u32(film.model.w);
    let width = u32(size.x);
    let poles = optics[base].absorption.xy;
    if dot(p.xy, p.xy) < 1e-16 {
        return select(poles.x, poles.y, p.z > 0.);
    }
    let n = normalize(p);
    let uv = vec2f(atan2(n.y, n.x) / TAU, n.z * 0.5) + 0.5;
    let cell = uv * size - 0.5;
    let x = u32(i32(floor(cell.x)) + i32(width)) % width;
    let next = (x + 1u) % width;
    let row = clamp(cell.y, 0., size.y - 1.);
    let a = u32(row) * width;
    let b = min(u32(row) + 1u, u32(size.y) - 1u) * width;
    let lo = mix(film_cell(base, a + x), film_cell(base, a + next), fract(cell.x));
    let hi = mix(film_cell(base, b + x), film_cell(base, b + next), fract(cell.x));
    let pole = select(poles.x, poles.y, n.z > 0.);
    return mix(mix(lo, hi, fract(row)), pole, saturate(2. * abs(cell.y - row)));
}

// The two components are the s and p intensities at one wavelength.
fn film_power(power: vec2f, denom: vec2f, phase: f32) -> vec2f {
    let numerator = 2. * power * (1. - cos(phase));
    return numerator / max(vec2f(1e-12), denom + numerator);
}

// Each Airy harmonic m is damped by exp(-m*m*sigma*sigma/2).
// Evaluate six terms with one cosine and exponential per wavelength.
// Narrow resonances near the rim can fall between quadrature nodes.
fn averaged_film(power: vec2f, denom: vec2f, angle: f32, sigma: f32) -> vec2f {
    if max(power.x, power.y) > 0.29 && sigma < 0.70 {
        // When the series converges slowly, the phase distribution is
        // narrow. Use five Gaussian quadrature nodes in this regime.
        let delta = sigma * vec2f(1.3556262, 2.8569700);
        let inner = film_power(power, denom, angle - delta.x)
            + film_power(power, denom, angle + delta.x);
        let outer = film_power(power, denom, angle - delta.y)
            + film_power(power, denom, angle + delta.y);
        return 0.53333333 * film_power(power, denom, angle)
            + 0.22207592 * inner + 0.01125741 * outer;
    }
    let c = cos(angle);
    let c2 = 2. * c * c - 1.;
    let c3 = 2. * c * c2 - c;
    let c4 = 2. * c * c3 - c2;
    let c5 = 2. * c * c4 - c3;
    let c6 = 2. * c * c5 - c4;
    let d = exp(-0.5 * sigma * sigma);
    let d2 = d * d;
    let d4 = d2 * d2;
    let d8 = d4 * d4;
    let d16 = d8 * d8;
    var terms = vec2f(c6 * d16 * d16 * d4);
    terms = vec2f(c5 * d16 * d8 * d) + power * terms;
    terms = vec2f(c4 * d16) + power * terms;
    terms = vec2f(c3 * d8 * d) + power * terms;
    terms = vec2f(c2 * d4) + power * terms;
    terms = vec2f(c * d) + power * terms;
    return 2. * power / (1. + power) * (1. - (1. - power) * terms);
}

// Integrate unpolarized Airy reflectance against D65 and the CIE observer.
// The rest of the transport remains RGB. Project to gamut after integration.
fn spectral_reflectance(mu: f32, ior: f32, thickness: f32, weights: u32) -> vec3f {
    if thickness <= 0. || ior == 1. {
        return vec3f(0.);
    }
    let ct = sqrt(max(0., 1. - (1. - mu * mu) / (ior * ior)));
    let a = vec2f(mu, ior * mu);
    let b = vec2f(ior * ct, ct);
    let r = (a - b) / (a + b);
    let power = r * r;
    let denom = (1. - power) * (1. - power);
    let phase = 2. * TAU * ior * thickness * ct;
    // An oblique ray samples a wider coating footprint. Bound the
    // effective RMS variation in nm so a draining cap stays transparent.
    let average = (frame.di.w & 4u) != 0u;
    let width = min(0.16 * thickness, 24. + 47. * (1. - mu) * (1. - mu));
    let spread = 2. * TAU * ior * width * ct;
    var rgb = vec3f(0.);
    for (var i = 0u; i < 81u; i++) {
        let w = optics[weights + i].absorption;
        let angle = phase * w.w;
        var reflectance: vec2f;
        if average {
            reflectance = averaged_film(power, denom, angle, spread * w.w);
        } else {
            reflectance = film_power(power, denom, angle);
        }
        rgb += w.rgb * (0.5 * (reflectance.x + reflectance.y));
    }
    if average {
        // Compress only out-of-gamut spectra toward equal-energy gray at
        // constant luminance. Independent clipping can shift the fringe hue.
        let y = saturate(dot(rgb, vec3f(0.2126, 0.7152, 0.0722)));
        let c = rgb - vec3f(y);
        let low = y / max(1e-6, -min(c.x, min(c.y, c.z)));
        let high = (1. - y) / max(1e-6, max(c.x, max(c.y, c.z)));
        rgb = vec3f(y) + c * min(1., min(low, high));
    }
    return saturate(rgb);
}

fn film_sample(s: Surface, v: vec3f, p: vec3f, film: Optics, choice: f32, residual: ptr<function, f32>) -> Scatter {
    let optical = film.model;
    let mu = saturate(dot(s.n, v));
    var f: vec3f;
    if optical.z < 0. {
        f = spectral_reflectance(mu, optical.y, film_thickness(film, p), u32(film.absorption.z));
    } else {
        let flow = 0.77 * p.z + 0.15 * sin(6.0 * p.x + 4.0 * p.z)
            + 0.08 * sin(13.0 * p.z - 5.0 * p.y);
        let thickness = optical.z - optical.w * clamp(flow, -1.0, 1.0);
        f = film_reflectance(mu, optical.y, thickness);
    }
    // Give dim reflections a larger share of samples under bright studio lights.
    let mean = saturate(dot(f, vec3f(1.0 / 3.0)));
    let probability = sqrt(mean) / (sqrt(mean) + sqrt(1.0 - mean));
    if (choice < probability || probability >= 1.) {
        // Conditional on either outcome, remap its CDF interval to [0,1).
        // A second sheet can then partition the same stratified coordinate.
        *residual = choice / probability;
        var reflected = reflect(-v, s.n);
        if (dot(reflected, s.face) <= 0.0) {
            reflected = reflect(-v, s.face);
        }
        return Scatter(reflected, f / probability, 0.0, false);
    }
    *residual = (choice - probability) / (1. - probability);
    // A sheet has no net change of medium. It never mutates the glass stack.
    return Scatter(-v, (1.0 - f) / (1.0 - probability), 0.0, false);
}

fn local_point(h: Hit) -> vec3f {
    let i = instances[h.index].first + 3u * h.triangle;
    return vertices[i].position * (1.0 - h.uv.x - h.uv.y)
        + vertices[i + 1u].position * h.uv.x + vertices[i + 2u].position * h.uv.y;
}

fn grain_hash(p: vec2f) -> f32 {
    var q = fract(p.xyx * vec3f(0.1031, 0.103, 0.0973));
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn grain_noise(p: vec2f) -> f32 {
    let q = floor(p);
    let f = smoothstep(vec2f(0.), vec2f(1.), fract(p));
    let a = mix(grain_hash(q), grain_hash(q + vec2f(1., 0.)), f.x);
    let b = mix(grain_hash(q + vec2f(0., 1.)), grain_hash(q + 1.), f.x);
    return mix(a, b, f.y);
}

fn figured_wood(p: vec3f, spacing: f32) -> vec3f {
    let x = p.x + 0.24 * p.y;
    let y = p.y - 0.24 * p.x;
    let bend = 0.09 * grain_noise(vec2f(1.3 * x, 2.8 * y)) + 0.024 * sin(4.7 * x + 2.3 * y);
    let flow = 0.32 * p.z / (0.38 + length(p.xy)) + 0.036 * sin(6. * y - 5. * p.z);
    let radius = length(vec2f(y + bend + flow, 0.28 + 0.25 * p.z + 0.078 * x));
    let r = radius / spacing;
    let growth = r + 0.83 * grain_noise(vec2f(x * 1.8, r * 0.59)) + 0.22 * grain_noise(vec2f(6. * x, r * 2.));
    let latewood = smoothstep(0.44, 0.985, cos(TAU * growth));
    let streak = grain_noise(vec2f(4. * x, 4.8 * growth));
    let fibre = grain_noise(vec2f(18. * x, 19. * growth));
    let pigment = 0.34 * latewood + 0.32 * streak + 0.34 * fibre;
    return mix(vec3f(1.45, 1.49, 1.38), vec3f(0.25, 0.12, 0.07), pigment)
        * (0.68 + 0.51 * grain_noise(vec2f(1.8 * x, r * 0.82)));
}

fn wood_grain(p: vec3f, params: vec2f) -> vec3f {
    let spacing = params.x;
    if params.y > 0. {
        return figured_wood(p, spacing);
    }
    let bend = 0.035 * sin(3.2 * p.x + 1.7 * p.y) + 0.012 * sin(8.0 * p.x - p.y);
    let radius = length(vec2f(p.y + bend, p.z + 0.64 + 0.05 * p.x));
    let ring = 0.5 + 0.5 * cos(TAU * radius / spacing);
    let fibre = sin(420.0 * (p.y + 0.23 * bend) + 2.0 * sin(6.0 * p.x));
    return mix(vec3f(1.32, 1.30, 1.22), vec3f(0.45, 0.29, 0.19), ring * ring)
        * (1.0 + 0.055 * fibre);
}


// Estimate the projected width of an oak ring, in cycles per pixel.
// Ray queries have no raster derivatives. Differentiate the linear triangle
// map and project its gradient along the camera ray onto the image plane.
fn ring_width(m: Instance, s: Surface, gradient: vec3f) -> f32 {
    let axis = frame.axis.xyz;
    let perspective = abs(frame.inverse[2].w) > 1e-6;
    let eye = axis * (3.6 * frame.radius);
    let depth = select(1., max(0., dot(eye - s.p, axis)), perspective);
    let ray = select(-axis, normalize(s.p - eye), perspective);
    let pixel = 2. * depth * length(frame.inverse[0].xyz) / f32(frame.width);
    let g = vec3f(dot(m.rows[0].xyz, gradient), dot(m.rows[1].xyz, gradient),
                  dot(m.rows[2].xyz, gradient));
    let facing = dot(s.face, ray);
    let denom = select(-1., 1., facing >= 0.) * max(abs(facing), 0.04);
    let projected = g - s.face * (dot(g, ray) / denom);
    return 29. * pixel * length(projected - axis * dot(projected, axis));
}

fn oak(uv: vec2f, width: f32) -> vec3f {
    let x = uv.x;
    let y = uv.y + 0.035 * x;
    let warp = 0.045 * grain_noise(vec2f(x * 0.83, y * 2.3))
        + 0.012 * grain_noise(vec2f(2.6 * x, y * 6.));
    let knots = vec2f(0.39 * (x + 0.87), y + 0.46);
    let curl = 0.049 * exp(-dot(knots, knots) * 41.);
    let r = (y + warp + curl) * 29.;
    let phase = r + 0.39 * grain_noise(vec2f(x * 1.6, r * 0.63));
    // Fade each octave to its mean as its support becomes subpixel.
    let rings = smoothstep(0.32, 0.99, cos(TAU * phase));
    let band = mix(rings, 0.266, smoothstep(0.12, 0.6, width));
    // Keep a coarser strand layer at oblique angles, where the pore
    // pattern is subpixel but the variation along a ring is still visible.
    let rays = mix(grain_noise(vec2f(x * 8., r * 3.1)), 0.5, smoothstep(0.5, 2., 3.1 * width));
    let grain = mix(grain_noise(vec2f(x * 19., r * 5.6)), 0.5, smoothstep(0.6, 2.4, 5.6 * width));
    let pits = smoothstep(0.62, 0.94, grain_noise(vec2f(x * 62., r * 7.3)));
    let pores = mix(pits, 0.11, smoothstep(0.55, 2.6, 7.3 * width));
    let dry = 0.39 * band + 0.34 * rays + 0.32 * grain + 0.44 * pores;
    let tone = 0.76 + 0.53 * grain_noise(vec2f(1.07 * x, r * 0.44));
    let edge = abs(fract((y + 0.015 * warp) / 3.17) - 0.5) * 3.17;
    let joint = 0.35 + 0.65 * smoothstep(0.002, 0.012, edge);
    return joint * tone * mix(vec3f(1.61, 1.59, 1.56), vec3f(0.19, 0.135, 0.08), saturate(dry));
}

fn wood_albedo(hit: Hit, s: Surface, params: vec2f) -> vec3f {
    let base = s.base;
    if params.y < 2. {
        return base * wood_grain(local_point(hit), params);
    }
    let m = instances[hit.index];
    let grain_axis = vec2f(0.035, 1.);
    if params.y == 2. {
        return base * oak(local_point(hit).xy, ring_width(m, s, vec3f(grain_axis, 0.)));
    }
    let i = m.first + 3u * hit.triangle;
    let a = unpack2x16snorm(vertices[i].color);
    let b = unpack2x16snorm(vertices[i + 1u].color);
    let c = unpack2x16snorm(vertices[i + 2u].color);
    let uv = a + (b - a) * hit.uv.x + (c - a) * hit.uv.y;
    let u = vertices[i + 1u].position - vertices[i].position;
    let v = vertices[i + 2u].position - vertices[i].position;
    let area = cross(u, v);
    let tangent = u * dot(c - a, grain_axis) - v * dot(b - a, grain_axis);
    let gradient = 2. * cross(area, tangent) / max(dot(area, area), 1e-24);
    // Blend the two sampled materials. Interpolating unrelated UVs here
    // sweeps every intermediate growth ring across a rising sheet.
    let fixed = vec3f(f32(vertices[i].pad), f32(vertices[i + 1u].pad), f32(vertices[i + 2u].pad));
    let weight = dot(fixed, vec3f(1. - hit.uv.x - hit.uv.y, hit.uv)) / 65535.;
    let moving = oak(2. * uv, ring_width(m, s, gradient));
    if weight <= 0. {
        return linear(m.color) * moving;
    }
    let anchored = oak(local_point(hit).xy, ring_width(m, s, vec3f(grain_axis, 0.)));
    return linear(m.color) * mix(moving, anchored, saturate(weight));
}
