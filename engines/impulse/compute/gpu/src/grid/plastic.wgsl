// Principal logarithmic strains of F F^T. Columns of frame are eigenvectors.
struct Spectral {
    frame: mat3x3f,
    strain: vec3f,
}

fn spectral(f: mat3x3f) -> Spectral {
    var a = f*transpose(f);
    var frame = unit;
    for (var sweep=0u; sweep<8u; sweep++) {
        var changed = false;
        for (var k=0u; k<3u; k++) {
            let i = k/2u;
            let j = min(k+1u,2u);
            let off = a[j][i];
            if abs(off)<=1e-7*(abs(a[i][i])+abs(a[j][j])) {
                continue;
            }
            let q = 0.5*(a[j][j]-a[i][i])/off;
            let t = select(-1.0,1.0,q>=0.0)/(abs(q)+sqrt(1.0+q*q));
            let c = inverseSqrt(1.0+t*t);
            var rotation = unit;
            rotation[i][i] = c;
            rotation[j][j] = c;
            rotation[i][j] = -c*t;
            rotation[j][i] = c*t;
            a = transpose(rotation)*a*rotation;
            frame = frame*rotation;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    let diagonal = vec3f(a[0].x,a[1].y,a[2].z);
    if !all(diagonal>vec3f(1e-12)) || !all(diagonal<vec3f(1e30)) {
        atomicOr(&status.failure,4u);
        return Spectral(unit,vec3f(0));
    }
    return Spectral(frame,0.5*log(diagonal));
}

fn tensor(frame: mat3x3f, values: vec3f) -> mat3x3f {
    return mat3x3f(frame[0]*values.x,frame[1]*values.y,frame[2]*values.z)*transpose(frame);
}

fn plastic_return(f: mat3x3f, old_j: f32, c: mat3x3f) -> History {
    let spectrum = spectral(f);
    let eps = spectrum.strain;
    let trace = eps.x+eps.y+eps.z;
    var projected = eps;
    if sim.mode == snow {
        projected = clamp(eps,vec3f(sim.law.x),vec3f(sim.law.y));
    } else {
        let mean = vec3f(trace/3.0);
        let dev = eps-mean;
        var radius = sim.law.x;
        if sim.mode == sand {
            radius = -trace*sim.law.x;
        }
        if sim.mode == sand && trace>=0.0 {
            projected = vec3f(0);
        } else if length(dev)>radius {
            projected = mean+dev*(radius/length(dev));
        }
    }
    let change = projected-eps;
    var next: History;
    next.affine = c;
    next.strain = f-unit;
    var jp = old_j;
    if any(abs(change)>vec3f(1e-7)) {
        // Apply only the increment to avoid accumulating frame roundoff.
        next.strain = (unit+tensor(spectrum.frame,exp(change)-vec3f(1)))*f-unit;
        jp *= exp(-change.x-change.y-change.z);
        atomicAdd(&status.yielded,1u);
    }
    if !(jp>1e-12 && jp<1e20 && determinant(unit+next.strain)>0.0) {
        atomicOr(&status.failure,4u);
    }
    next.plastic_j = jp;
    return next;
}

fn plastic_stress(f: mat3x3f, factor: f32) -> mat3x3f {
    let s = spectral(f);
    let trace = s.strain.x+s.strain.y+s.strain.z;
    let principal = 2.0*sim.material.y*s.strain+vec3f(sim.material.z*trace);
    return tensor(s.frame,factor*principal);
}

// Evaluate after plastic return so permanent strain is excluded.
fn degrade(trial_state: History, old: History) -> History {
    var next = trial_state;
    let f = unit+next.strain;
    let eps = spectral(f).strain;
    let peak = max(old.peak_strain,exp(max(eps.x,max(eps.y,eps.z)))-1.0);
    let a = sim.damage.x;
    let b = sim.damage.y;
    next.peak_strain = peak;
    next.degradation = old.degradation;
    next.released = old.released;
    if peak>a {
        let ratio = (1.0-a/min(peak,b))/(1.0-a/b);
        next.degradation = max(old.degradation,(1.0-sim.damage.z)*ratio);
        let tr = eps.x+eps.y+eps.z;
        var energy = sim.material.y*dot(eps,eps)+0.5*sim.material.z*tr*tr;
        if sim.mode==rubber {
            let norm = dot(f[0],f[0])+dot(f[1],f[1])+dot(f[2],f[2]);
            energy = sim.material.y*(0.5*(norm-3.0)-tr)+0.5*sim.material.z*tr*tr;
        } else if sim.mode==snow {
            energy *= exp(clamp(sim.law.z*(1.0-next.plastic_j),-4.0,4.0));
        }
        next.released += sim.material.x*max(0.0,energy)*(next.degradation-old.degradation);
        if !(next.released<1e30) {
            atomicOr(&status.failure,8u);
        }
    }
    return next;
}
