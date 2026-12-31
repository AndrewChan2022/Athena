"""Measure end-of-step gas, aerosol and optical fields for the tea-light shot."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

# Pixel bounds of the established smoke crop at 768 x 432.
X0, X1, Y0, Y1 = 100, 380, 110, 244
UPPER = 190 - Y0


def rows(folder, name, width):
    data = np.fromfile(folder / f"{name}.f32", dtype="<f4").reshape(-1, width)
    if not np.isfinite(data).all():
        raise ValueError(f"Nonfinite {name} samples in {folder}")
    return data


def table(path, data):
    if not data:
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def project(meta, points):
    delta = points - np.asarray(meta["eye"])
    factor = meta["focal"] / np.sum(delta * meta["forward"], axis=-1)
    x = 384 + factor * np.sum(delta * meta["right"], axis=-1)
    y = 216 - factor * np.sum(delta * meta["up"], axis=-1)
    return x, y


def face_velocity(field, points, base, h):
    """Trilinear interpolation with the MAC half-cell offset for each channel."""
    q = (points - base) / h - 0.5
    hi = np.array(field.shape[:3][::-1]) - 1
    velocity = np.zeros_like(q)
    for axis in range(3):
        local = q.copy()
        local[..., axis] -= 0.5
        local = np.clip(local, 0, hi)
        index = np.minimum(local.astype(int), hi - 1)
        fraction = local - index
        for k in range(8):
            bit = np.array([k & 1, k >> 1 & 1, k >> 2])
            x, y, z = np.moveaxis(index + bit, -1, 0)
            weight = np.prod(np.where(bit, fraction, 1 - fraction), axis=-1)
            velocity[..., axis] += weight * field[z, y, x, axis]
    return velocity


def circulation(points, velocity):
    following = np.roll(points, -1, axis=-2)
    average = 0.5 * (velocity + np.roll(velocity, -1, axis=-2))
    return np.sum(average * (following - points), axis=(-1, -2))


def contours(meta, samples, field, base, h):
    valid = np.all(samples[..., 3] > 0, axis=1)
    points = samples[valid, :, :3]
    if len(points) == 0:
        return []
    speeds = face_velocity(field, points, base, h)
    gamma = circulation(points, speeds)
    centers = points.mean(axis=1)
    px, py = project(meta, centers)
    gaps = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=-1)
    output = []
    for i, label in enumerate(np.flatnonzero(valid)):
        x, y, z = centers[i]
        u, v, w = speeds[i].mean(axis=0)
        output.append(dict(frame=meta["frame"], contour=label, x=x, y=y, z=z,
                           px=px[i], py=py[i], u=u, v=v, w=w, gamma=gamma[i],
                           perimeter=gaps[i].sum(), max_edge=gaps[i].max()))
    return output


def signed_swirl(u, w, dx, dz):
    """Imaginary eigenvalue magnitude in the XZ section, signed by planar curl."""
    uz, ux = np.gradient(u, dz, dx)
    wz, wx = np.gradient(w, dz, dx)
    swirl = np.sqrt(np.maximum(0, -0.25 * (ux - wz)**2 - uz * wx))
    return np.sign(wx - uz) * swirl


def cores(meta, field, base, h):
    # Collocate the velocities, then average a thin slab around the wick plane.
    slab = field[:, 36:44, :, :3].mean(axis=1)
    u = 0.5 * (slab[:, :, 0] + np.roll(slab[:, :, 0], 1, axis=1))
    w = 0.5 * (slab[:, :, 2] + np.roll(slab[:, :, 2], 1, axis=0))
    spin = signed_swirl(u, w, h[0], h[2])
    z, x = np.indices(spin.shape)
    xyz = np.stack(((x + 0.5) * h[0], np.full_like(x, 0.8, dtype=float),
                    base[2] + (z + 0.5) * h[2]), axis=-1)
    px, py = project(meta, xyz)
    interior = (x > 2) & (x < spin.shape[1] - 3) & (z > 2) & (z < spin.shape[0] - 3)
    interior &= (px >= X0) & (px < X1) & (py >= Y0) & (py < Y1)
    peaks = np.abs(spin)
    candidates = interior & (peaks >= 4)
    for axis in (0, 1):
        for offset in (-1, 1):
            candidates &= peaks >= np.roll(peaks, offset, axis=axis)
    candidates = np.argwhere(candidates)
    result = []
    for i, j in sorted(candidates, key=lambda ij: -peaks[tuple(ij)]):
        a, _, b = xyz[i, j]
        if any(np.hypot(a - p["x"], b - p["z"]) < 0.075 for p in result):
            continue
        result.append(dict(frame=meta["frame"], x=a, z=b, px=px[i, j], py=py[i, j],
                           u=u[i, j], w=w[i, j], swirl=spin[i, j]))
        if len(result) == 48:
            break
    return result, np.where(interior, spin, 0), px, py


def track(current, previous, next_id):
    # Short-lived 2-D feature tracks. Contour IDs above are material trajectories.
    pairs = []
    for i, p in enumerate(previous):
        for j, q in enumerate(current):
            if p["swirl"] * q["swirl"] > 0:
                distance = np.hypot(q["x"] - p["x"] - p["u"] / 24,
                                    q["z"] - p["z"] - p["w"] / 24)
                if distance < 0.12:
                    pairs.append((distance, i, j))
    used = set()
    for _, i, j in sorted(pairs):
        if i not in used and "track" not in current[j]:
            current[j]["track"] = previous[i]["track"]
            used.add(i)
    for q in current:
        if "track" not in q:
            q["track"] = next_id
            next_id += 1
        other = [p for p in current if p["swirl"] * q["swirl"] < 0]
        if other:
            neighbor = min(other, key=lambda p: np.hypot(p["x"] - q["x"], p["z"] - q["z"]))
            delta = np.array([neighbor["x"] - q["x"], neighbor["z"] - q["z"]])
            speed = np.array([neighbor["u"] - q["u"], neighbor["w"] - q["w"]])
            q["opposite_distance"] = np.linalg.norm(delta)
            q["closing_speed"] = -np.dot(delta, speed) / q["opposite_distance"]
        else:
            q["opposite_distance"] = None
            q["closing_speed"] = None
    return next_id

def integrate(meta, samples):
    """Integrate the deposited signal and extinction along the nominal pinhole rays."""
    nx, ny, nz = meta["shape"]
    grid = np.zeros((nz, ny, nx, 2), np.float32)
    grid.reshape(-1, 2)[samples[:, 0].astype(int)] = samples[:, 1:]
    y, x = np.mgrid[Y0:Y1, X0:X1]
    direction = (np.array(meta["forward"]) +
                 ((x[..., None] + 0.5 - 384) * meta["right"] +
                  (216 - y[..., None] - 0.5) * meta["up"]) / meta["focal"])
    slopes = direction / direction[..., 1:2]
    dx, dy, dz = np.array(meta["extent"]) / meta["shape"]
    eye = np.array(meta["eye"])
    result = np.zeros((*x.shape, 2))
    for j in range(ny):
        step = (j + 0.5) * dy - eye[1]
        qx = (eye[0] + step * slopes[..., 0]) / dx - 0.5
        qz = (eye[2] + step * slopes[..., 2]) / dz - 0.5
        valid = (qx >= -0.5) & (qx < nx - 0.5) & (qz >= -0.5) & (qz < nz - 0.5)
        qx = np.clip(qx, 0, nx - 1)
        qz = np.clip(qz, 0, nz - 1)
        i = np.minimum(qx.astype(int), nx - 2)
        k = np.minimum(qz.astype(int), nz - 2)
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            weight = valid * (1 - np.abs(qx - i - a)) * (1 - np.abs(qz - k - b))
            result += grid[k + b, j, i + a] * weight[..., None]
    result *= (np.linalg.norm(slopes, axis=-1) * dy)[..., None]
    result[..., 1] *= meta["scale"]
    return result[..., 0], result[..., 1]


def width(values):
    mass = np.sum(values)
    if mass <= 0:
        return 0.
    x = np.arange(values.shape[1])
    center = np.sum(values * x) / mass
    return np.sqrt(np.sum(values * (x - center)**2) / mass)


def histogram(px, py, weights):
    return np.histogram2d(py, px, bins=(Y1 - Y0, X1 - X0),
                          range=((Y0, Y1), (X0, X1)), weights=weights)[0]


def analyze(folder, previous, next_id):
    meta = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
    if meta["version"] != 1 or meta["frame"] != int(folder.name):
        raise ValueError(f"Unexpected capture in {folder}")
    field = rows(folder, "wake", 4).reshape(int(meta["layers"]), 80, 256, 4)
    span = meta["extent"]
    base = np.array([0., span[1] / 4, meta["bottom"]])
    h = np.array([span[0] / 256, span[1] / 160, meta["dz"]])
    seeds = rows(folder, "contours", 4).reshape(-1, meta["ring"], 4)
    loops = contours(meta, seeds, field, base, h)
    peaks, spin, sx, sy = cores(meta, field, base, h)
    next_id = track(peaks, previous, next_id)
    markers = rows(folder, "markers", 11)
    mass = markers[:, 5].astype(np.float64)
    liquid = mass * markers[:, 6]
    drift2 = np.sum(markers[:, 8:11]**2, axis=1)
    px, py = project(meta, markers[:, 1:4])
    raw = histogram(px, py, mass)
    condensed = histogram(px, py, liquid)
    samples = rows(folder, "mist", 3)
    deposit, tau = integrate(meta, samples)
    upper = [q for q in peaks if q["py"] < Y0 + UPPER]
    gamma = [abs(p["gamma"]) for p in loops if p["max_edge"] < 0.08]
    stats = dict(frame=meta["frame"], contours=len(loops), resolved=len(gamma),
                 max_abs_gamma=max(gamma, default=0.), cores=len(peaks), upper_cores=len(upper),
                 markers=len(mass), mass=mass.sum(), liquid_mass=liquid.sum(),
                 liquid_fraction=liquid.sum() / max(mass.sum(), 1e-30),
                 rms_drift=np.sqrt(np.dot(mass, drift2) / max(mass.sum(), 1e-30)),
                 upper_mass=raw[:UPPER].sum(), upper_liquid=condensed[:UPPER].sum(),
                 upper_signal=deposit[:UPPER].sum(), upper_tau=tau[:UPPER].sum(),
                 sum_tau=tau.sum(), peak_tau=tau.max(), tau_width=width(tau),
                 raw_width=width(raw), liquid_width=width(condensed),
                 signal_width=width(deposit))
    for name in ("wick_k", "smoke_rate", "retained", "released", "oxidized"):
        stats[name] = meta.get(name)
    planes = {"raw": raw, "condensed": condensed, "signal": deposit, "tau": tau,
              "swirl": histogram(sx.ravel(), sy.ravel(), spin.ravel())}
    return stats, loops, peaks, next_id, planes


def backtrack(folder, first, last, output):
    """Follow the final upper-window cohort until birth, guarding slot reuse."""
    final = folder / f"{last:03}"
    meta = json.loads((final / "frame.json").read_text(encoding="utf-8"))
    markers = rows(final, "markers", 11)
    px, py = project(meta, markers[:, 1:4])
    selected = (X0 <= px) & (px < X1) & (Y0 <= py) & (py < Y0 + UPPER)
    cohort = markers[selected]
    if len(cohort) == 0:
        return
    path = []
    for frame in range(first, last + 1):
        directory = folder / f"{frame:03}"
        old = rows(directory, "markers", 11)
        expected = cohort[:, 4] - (last - frame) / 24
        ids = np.searchsorted(old[:, 0], cohort[:, 0])
        valid = (ids < len(old)) & (expected > 0.)
        ids = ids[valid]
        same = (old[ids, 0] == cohort[valid, 0]) & (np.abs(old[ids, 4] - expected[valid]) < 1e-4)
        active = old[ids[same]]
        if not len(active):
            continue
        header = json.loads((directory / "frame.json").read_text(encoding="utf-8"))
        x, y = project(header, active[:, 1:4])
        weight = active[:, 5].astype(float)
        total = weight.sum()
        if total <= 0:
            continue
        def mean(values):
            return (weight * values).sum() / total
        path.append(dict(frame=frame, count=len(active), mass=total, px=mean(x), py=mean(y),
                         age=mean(active[:, 4]), liquid=mean(active[:, 6]),
                         drift_x=mean(active[:, 8]), drift_z=mean(active[:, 10])))
    table(output / "cohort.csv", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=68)
    parser.add_argument("--last", type=int, default=95)
    args = parser.parse_args()
    if not 68 <= args.first <= args.last <= 95:
        parser.error("Expected an inclusive interval inside 68..95")
    args.output.mkdir(exist_ok=True, parents=True)
    history = []
    paths = []
    tracks = []
    previous = []
    next_id = 0
    for frame in range(args.first, args.last + 1):
        stats, loops, previous, next_id, planes = analyze(
            args.capture / f"{frame:03}", previous, next_id)
        np.savez_compressed(args.output / f"{frame:03}.npz", **planes)
        history.append(stats)
        paths.extend(loops)
        tracks.extend(previous)
    backtrack(args.capture, args.first, args.last, args.output)
    table(args.output / "history.csv", history)
    table(args.output / "contours.csv", paths)
    table(args.output / "cores.csv", tracks)


if __name__ == "__main__":
    main()
