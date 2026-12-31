"""Measure 3D shear-layer structure from recorded positive MAC faces."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def gradient(velocity, spacing, radius):
    # A common four-cell margin keeps all three bands on identical cells.
    slopes = []
    for axis, width in enumerate(spacing):
        plus = [slice(4, -4)] * 3
        minus = plus.copy()
        plus[2 - axis] = slice(4 + radius, -4 + radius or None)
        minus[2 - axis] = slice(4 - radius, -4 - radius)
        slopes.append((velocity[tuple(plus)] - velocity[tuple(minus)]) / (2 * radius * width))
    return np.stack(slopes, axis=-1)


def curl(g):
    return np.stack((
        g[..., 2, 1] - g[..., 1, 2],
        g[..., 0, 2] - g[..., 2, 0],
        g[..., 1, 0] - g[..., 0, 1],
    ), axis=-1)


def production(g):
    spin = curl(g)
    return np.einsum("...i,...ij,...j->...", spin, g, spin)


def measure(velocity, spacing):
    if not np.isfinite(velocity).all():
        raise ValueError("Nonfinite velocity")
    fine = gradient(velocity, spacing, 1)
    medium = gradient(velocity, spacing, 2)
    broad = gradient(velocity, spacing, 4)
    omega = curl(fine)
    squared = np.sum(omega**2, axis=-1)
    norm = max(float(squared.sum(dtype=float)), 1e-20)
    transverse = np.sum(omega[..., 0]**2 + omega[..., 2]**2, dtype=float)
    detail = np.sum(curl(fine - medium)**2, dtype=float)
    work = production(fine)
    cross = work - production(broad) - production(medium - broad) - production(fine - medium)
    return dict(
        mean_spin_squared=squared.mean(dtype=float),
        nonplanar_fraction=transverse / norm,
        short_wave_ratio=detail / norm,
        stretching_rate=work.sum(dtype=float) / norm,
        cross_band_rms=np.sqrt(np.mean(cross**2, dtype=float)),
        peak_speed=np.max(np.linalg.norm(velocity[4:-4, 4:-4, 4:-4], axis=-1)),
    )


def analyze(folder):
    meta = json.loads((folder / "frame.json").read_text(encoding="utf8"))
    spacing = np.array([meta["extent"][0] / 256, meta["extent"][1] / 160, meta["dz"]])
    field = np.memmap(folder / "wake.f32", mode="r", dtype="<f4",
                      shape=(meta["layers"], 80, 256, 4))
    # Interior of the tea-light wake, above the rim and away from the inlet.
    lo = int(np.ceil((0.62 - meta["bottom"]) / spacing[2]))
    hi = int(np.floor((1.50 - meta["bottom"]) / spacing[2]))
    if lo < 5 or hi + 4 > meta["layers"]:
        raise ValueError("Capture does not cover the measurement slab")
    block = field[lo - 5:hi + 4, 7:72, 75:220, :3]
    centers = 0.5 * (block[1:, 1:, 1:] + np.stack((
        block[1:, 1:, :-1, 0],
        block[1:, :-1, 1:, 1],
        block[:-1, 1:, 1:, 2],
    ), axis=-1))
    return dict(frame=meta["frame"], **measure(centers, spacing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="utf8", newline="") as stream:
        for frame in range(90, 96):
            row = analyze(args.capture / f"{frame:03}")
            if frame == 90:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()
