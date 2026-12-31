"""Fit low-dimensional wake forcing to the photographed tea-light shot."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

if __package__:
    from .tealight import decode
else:
    from tealight import decode


FRAMES = np.arange(68, 96)
TRAIN = FRAMES % 3 != 2
STEP = 0.55


def render(args, controls, index, *, local=False):
    folder = args.work / f"pilot-{index:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    coefficients = ",".join(f"{v:.6f}" for v in controls)
    env = dict(os.environ, PRISM_SHUTTER_TIMES="2")
    if local:
        env.pop("ATHENA_TEA_AIRFLOW", None)
        env["ATHENA_TEA_ROLLS"] = coefficients
    else:
        env["ATHENA_TEA_AIRFLOW"] = coefficients
        env["ATHENA_TEA_ROLLS"] = "0,0,0,0,0,0"
    command = [
        args.cinema, "study", "tealight", "68..96", "512", "192",
        str(folder), "halton", "120", "3.2", "auto",
    ]
    print(index, coefficients, flush=True)
    with (folder / "render.log").open("wb") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return folder


def probes():
    yield np.zeros(5)
    yield from np.eye(5) * STEP


def pilot_frames(folder, ffmpeg):
    command = [
        ffmpeg, "-v", "error", "-nostdin", "-start_number", "68",
        "-i", str(folder / "tealight-%03d.png"), "-vf", "scale=768:432",
        "-frames:v", str(len(FRAMES)), "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
    ]
    data = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(data, dtype=np.uint8).reshape(len(FRAMES), 432, 768, 3)


def observe(frames):
    # The cool plume separates from the warm backdrop in the blue channel.
    # A soft floor and a small prior keep almost empty early frames bounded.
    blue = frames[:, 120:238, 130:368, 2].astype(np.float64)
    weight = np.clip(blue - 10., 0., 85.)
    total = weight.sum(axis=(1, 2))
    weight[:, -1, -1] += 120.
    weight /= (total + 120.)[:, None, None]
    y, x = np.indices(weight.shape[1:])
    features = []
    for grid, scale in [(x, 27.), (y, 9.)]:
        center = (weight * grid).sum(axis=(1, 2))
        delta = grid - center[:, None, None]
        spread = np.sqrt((weight * delta ** 2).sum(axis=(1, 2)))
        features.extend([center / scale, spread / (0.68 * scale)])
    # Coarse spatial occupancy distinguishes a single drifting patch
    # from a detached roll plus a second filament near the wick.
    bins = weight.reshape(len(frames), 2, 59, 7, 34).sum(axis=(2, 4))
    return np.column_stack([*features, 1.7 * np.sqrt(bins.reshape(len(frames), -1))]), total


def residual(measured, reference, mask):
    observed, mass = reference
    error = measured[mask] - observed[mask]
    confidence = np.sqrt(mass[mask] / (mass[mask] + 3000.))[:, None]
    # Difference only within a partition. A validation frame cannot
    # contribute to either endpoint of a training velocity.
    dt = np.diff(FRAMES[mask])[:, None]
    velocity = np.diff(error[:, :2], axis=0) / dt
    velocity *= np.minimum(confidence[:-1], confidence[1:])
    return np.concatenate([(error * confidence).ravel(), 0.6 * velocity.ravel()])


def loss(r):
    # Pseudo-Huber loss limits leverage from brief disappearances.
    return float(np.sum(np.hypot(1., r) - 1.))


def step_at(origin, r, jacobian):
    # Box-constrained regularized least squares with a robust local metric.
    weight = 1. / np.hypot(1., r)
    normal = jacobian.T @ (jacobian * weight[:, None])
    gradient = jacobian.T @ (weight * r)
    normal += np.eye(len(origin)) * 0.18
    step = np.zeros_like(origin)
    for _ in range(24):
        for i in range(len(origin)):
            update = (normal[i] @ step + gradient[i]) / normal[i, i]
            step[i] = np.clip(step[i] - update, -1. - origin[i], 1. - origin[i])
    return np.round(origin + step, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--cinema", default="target/release/cinema")
    parser.add_argument("--work", type=Path, default=Path("target/tea/fit39v"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase39v/fit.json"))
    args = parser.parse_args()
    camera = decode(args.camera, args.ffmpeg, photographed=True)
    times = np.rint(FRAMES * (30000 / 1001) / 24).astype(int)
    reference = observe(camera[times])
    trials = []
    vectors = []

    def evaluate(point):
        index = len(trials)
        folder = render(args, point, index)
        measured, _ = observe(pilot_frames(folder, args.ffmpeg))
        training = residual(measured, reference, TRAIN)
        trial = {
            "controls": point.tolist(),
            "training": loss(training),
            "held_out": loss(residual(measured, reference, ~TRAIN)),
        }
        print(trial, flush=True)
        trials.append(trial)
        vectors.append(training)

    def winner():
        return min(range(len(trials)), key=lambda i: trials[i]["training"])

    for point in probes():
        evaluate(point)
    jacobian = np.column_stack([(v - vectors[0]) / STEP for v in vectors[1:]])
    index = 0
    for iteration in range(4):
        origin = np.array(trials[index]["controls"])
        predicted = step_at(origin, vectors[index], jacobian)
        if iteration >= 2:
            predicted = np.round((predicted + origin) / 2., 6)
        delta = predicted - origin
        if np.linalg.norm(delta) < 0.01:
            break
        evaluate(predicted)
        discrepancy = vectors[-1] - vectors[index] - jacobian @ delta
        jacobian += np.outer(discrepancy, delta) / (delta @ delta)
        index = winner()

    result = {
        "training_frames": FRAMES[TRAIN].tolist(),
        "held_out_frames": FRAMES[~TRAIN].tolist(),
        "trials": trials,
        "selected": winner(),
        "controls": trials[winner()]["controls"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
