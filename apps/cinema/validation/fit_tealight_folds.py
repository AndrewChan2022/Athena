"""Calibrate spatial wake circulation against measured smoke folds."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import fit_tealight as motion
    from . import tealight_folds as folds
else:
    import fit_tealight as motion
    import tealight_folds as folds


# Frame 95 is a design target for the closing still. Reserve the other
# nine interleaved frames for comparison, including the faint plume.
TRAIN = motion.TRAIN | (motion.FRAMES == 95)


def describe(frames):
    return motion.observe(frames), folds.geometry(frames)


def components(candidate, reference, mask):
    (positions, _), shapes = candidate
    observed, goal = reference
    result = {"motion": motion.residual(positions, observed, mask)}
    differences = folds.errors(shapes, goal, mask)
    weights = np.where(motion.FRAMES[mask] == 95, 2.5, 1.)[:, None]
    for name, scale in [("outline", 2.), ("curvature", 16.), ("ridge", 0.23)]:
        result[name] = (differences[name] * weights * scale).ravel()
    if mask[-1]:
        # Prevent losing the terminal loop to a better mean on earlier frames.
        delta = positions[-1, :4] - observed[0][-1, :4]
        result["closing"] = delta * [8., 11., 6., 6.]
    return result


def scores(candidate, reference, mask):
    return {
        key: motion.loss(error)
        for key, error in components(candidate, reference, mask).items()
    }


def calibrate(evaluate):
    # One-sided finite differences followed by measured secant updates.
    step = motion.STEP
    vectors = []
    points = []
    costs = []

    def sample(x):
        point = np.round(x, 6)
        points.append(point)
        residual = evaluate(point)
        vectors.append(residual)
        costs.append(motion.loss(residual))

    sample(np.zeros(6))
    for column in np.eye(6):
        sample(step * column)
    jacobian = np.column_stack([(r - vectors[0]) / step for r in vectors[1:]])
    index = 0
    for iteration in range(6):
        origin = points[index]
        prediction = motion.step_at(origin, vectors[index], jacobian)
        if iteration >= 3:
            prediction = 0.5 * (origin + prediction)
        if min(np.linalg.norm(prediction - p) for p in points) < 0.012:
            break
        sample(prediction)
        dx = points[-1] - origin
        update = vectors[-1] - vectors[index] - jacobian @ dx
        jacobian += np.outer(update, dx) / (dx @ dx)
        index = int(np.argmin(costs))
    # Contour displacements can decorrelate at large steps. Explore a
    # second direction using just the four terminal plume moments, then
    # compare these proposals using exactly the same full training loss.
    reduced = np.column_stack([(v[-4:] - vectors[0][-4:]) / step for v in vectors[1:7]])
    index = 0
    for _ in range(4):
        origin = points[index]
        prediction = motion.step_at(origin, vectors[index][-4:], reduced)
        if min(np.linalg.norm(prediction - p) for p in points) < 0.02:
            break
        sample(prediction)
        dx = points[-1] - origin
        change = vectors[-1][-4:] - vectors[index][-4:] - reduced @ dx
        reduced += np.outer(change, dx) / (dx @ dx)
        index = int(np.argmin([motion.loss(v[-4:]) for v in vectors]))
    return int(np.argmin(costs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--cinema", default="target/release/cinema")
    parser.add_argument("--work", type=Path, default=Path("target/tea/fit39x"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase39x/fit.json"))
    args = parser.parse_args()
    times = np.rint(motion.FRAMES * (30000 / 1001) / 24).astype(int)
    camera = motion.decode(args.camera, args.ffmpeg, photographed=True)
    reference = describe(camera[times])
    trials = []

    def evaluate(point):
        index = len(trials)
        folder = motion.render(args, point, index, local=True)
        candidate = describe(motion.pilot_frames(folder, args.ffmpeg))
        residuals = components(candidate, reference, TRAIN)
        trial = {
            "controls": point.tolist(),
            "training": scores(candidate, reference, TRAIN),
            "held_out": scores(candidate, reference, ~TRAIN),
        }
        trials.append(trial)
        print(index, sum(trial["training"].values()), trial["training"], flush=True)
        return np.concatenate(list(residuals.values()))

    best = calibrate(evaluate)
    result = {
        "training_frames": motion.FRAMES[TRAIN].tolist(),
        "held_out_frames": motion.FRAMES[~TRAIN].tolist(),
        "trials": trials,
        "selected": best,
        "controls": trials[best]["controls"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
