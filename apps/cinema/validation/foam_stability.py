"""Measure the fixed-camera six-bubble kitchen study on decoded 24 fps clips."""
import argparse
import json
from pathlib import Path

import numpy as np

from validation.soap_stability import decode, detail


# Seeds for both reflected windows on each bubble at 768 x 432, in row order.
SEEDS = [
    (228, 136), (312, 159), (380, 136), (454, 159), (535, 136), (599, 159),
    (150, 268), (239, 286), (305, 268), (384, 286), (460, 268), (528, 286),
]


def locate(clip, seed, scale):
    x, y = np.rint(np.array(seed) * scale).astype(int)
    dx, dy = round(19 * scale), round(30 * scale)
    block = clip[:, y-dy:y+dy+1, x-dx:x+dx+1].mean(axis=3)
    weights = np.maximum(block - 155, 0)
    energy = weights.sum(axis=(1, 2))
    if energy.min() < 1000 * scale ** 2:
        raise ValueError(f"Lost the window at {seed}, frame {energy.argmin()}")
    v, u = np.indices(block.shape[1:])
    cx = x - dx + (weights * u).sum(axis=(1, 2)) / energy
    cy = y - dy + (weights * v).sum(axis=(1, 2)) / energy
    return np.stack([cx, cy], axis=-1)


def sample(clip, path, scale):
    # Apply exactly the same fractional offsets to both versions.
    dx, dy = round(13 * scale), round(20 * scale)
    v, u = np.mgrid[-dy-1:dy+2, -dx-1:dx+2]
    t = np.arange(len(clip))[:, None, None]
    x = path[:, 0, None, None] + u
    y = path[:, 1, None, None] + v
    ix = np.floor(x).astype(int)
    iy = np.floor(y).astype(int)
    fx = (x - ix)[..., None]
    fy = (y - iy)[..., None]
    top = clip[t, iy, ix] * (1 - fx) + clip[t, iy, ix+1] * fx
    bottom = clip[t, iy+1, ix] * (1 - fx) + clip[t, iy+1, ix+1] * fx
    return top * (1 - fy) + bottom * fy


def measure(clip, path, scale):
    patch = sample(clip, path, scale)
    residual = patch[:, 1:-1, 1:-1] - 0.25 * (
        patch[:, :-2, 1:-1] + patch[:, 2:, 1:-1] +
        patch[:, 1:-1, :-2] + patch[:, 1:-1, 2:])
    change = np.diff(residual, axis=0)
    rms = np.sqrt(np.mean(change ** 2, axis=(1, 2, 3)))
    # Additional integer registration for comparison with the contact study.
    integer = detail(clip, np.rint(path).astype(int), (-13, -20, 14, 21), scale)
    gray = patch.mean(axis=3)
    gx = gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2]
    gy = gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]
    sharpness = np.percentile(np.hypot(gx, gy) * 0.5, 95)
    # A second difference rejects constant values and linear brightness ramps.
    # It still includes genuine changes in reflected light and film thickness.
    level = gray.mean(axis=(1, 2))
    # Split RGB variation into orthogonal equal-channel and color terms.
    # Keeping both exposes improvements from desaturation alone.
    neutral = change.mean(axis=3, keepdims=True)
    gray_rms = np.sqrt(np.mean(neutral ** 2, axis=(1, 2, 3)))
    color_rms = np.sqrt(np.mean((change - neutral) ** 2, axis=(1, 2, 3)))
    return rms, integer, sharpness, level, gray_rms, color_rms


def compare(pair):
    before, after = map(float, pair)
    reduction = 100 * (1 - after / before) if before > 0 else None
    return dict(before=before, after=after, reduction_pct=reduction)


def native_edges(control, candidate, paths, scale):
    # Use identical native pixel locations on the strongest control edges.
    # This cross-check cannot reward sharpening unrelated background noise.
    dx, dy = round(13 * scale), round(20 * scale)
    v, u = np.mgrid[-dy-1:dy+2, -dx-1:dx+2]
    t = np.arange(len(control))[:, None, None]
    pairs = []
    for path in paths:
        cx, cy = np.rint(path).astype(int).T
        x = cx[:, None, None] + u
        y = cy[:, None, None] + v
        gradients = []
        for clip in (control, candidate):
            gray = clip[t, y, x].mean(axis=3)
            gx = gray[:, 1:-1, 2:] - gray[:, 1:-1, :-2]
            gy = gray[:, 2:, 1:-1] - gray[:, :-2, 1:-1]
            gradients.append(np.hypot(gx, gy) * 0.5)
        mask = gradients[0] >= np.percentile(gradients[0], 95)
        pairs.append([values[mask].mean() for values in gradients])
    return np.asarray(pairs)


def compare_edges(control, candidate, paths, scale):
    return compare(native_edges(control, candidate, paths, scale).mean(axis=0))


def report(control, candidate, tracking=None, *, first=0):
    if len(control) < 3 or control.shape != candidate.shape or np.array_equal(control, candidate):
        raise ValueError("Expected two different matching clips")
    if not 0 <= first <= len(control) - 3:
        raise ValueError("Need at least three frames from the requested first frame")
    if tracking is not None:
        if tracking.shape != control.shape:
            raise ValueError("Tracking dimensions or frame count differ")
        tracking = tracking[first:]
    control = control[first:]
    candidate = candidate[first:]
    scale = control.shape[2] / 768
    pairs = (control, candidate)
    centers = np.array([[locate(clip, seed, scale) for seed in SEEDS] for clip in pairs])
    # A third, frozen clip can supply registration for an entire series
    # of comparisons. Never let the candidate choose its own sample grid.
    paths = centers[0]
    if tracking is not None:
        paths = np.array([locate(tracking, seed, scale) for seed in SEEDS])
    steps = np.linalg.norm(np.diff(paths, axis=1), axis=-1)
    if steps.max() > 14 * scale:
        raise ValueError(f"Suspicious tracking jump of {steps.max():.2f}px")
    drift = np.linalg.norm(centers[0] - centers[1], axis=-1)
    panes = [[measure(clip, path, scale) for path in paths] for clip in pairs]
    changes, integer, sharpness, brightness, neutral, color = [
        np.array([[values[i] for values in group] for group in panes]) for i in range(6)
    ]
    edges = native_edges(control, candidate, paths, scale)
    per_frame = np.sqrt(np.mean(changes ** 2, axis=1))
    per_pane = np.sqrt(np.mean(changes ** 2, axis=2))
    fastest = steps >= np.percentile(steps, 75)
    acceleration = np.diff(brightness, n=2, axis=2)
    step_squared = np.sum(np.diff(centers, axis=2) ** 2, axis=-1)
    indices = np.unravel_index(np.argmax(changes[1]), changes[1].shape)
    return {
        "frames": len(control),
        "first_frame": first,
        "channel_mean_rms": compare(np.sqrt(np.mean(neutral ** 2, axis=(1, 2)))),
        "chromatic_rms": compare(np.sqrt(np.mean(color ** 2, axis=(1, 2)))),
        "highlights": len(SEEDS),
        "rms": compare(np.sqrt(np.mean(changes ** 2, axis=(1, 2)))),
        "integer_rms": compare(np.sqrt(np.mean(integer ** 2, axis=(1, 2)))),
        "fastest_quartile_rms": compare(np.sqrt(np.mean(changes[:, fastest] ** 2, axis=1))),
        "worst_transition_rms": compare(per_frame.max(axis=1)),
        "worst_transition_to_frame": int(np.argmax(per_frame[1]) + 1 + first),
        "transitions_improved": int((per_frame[1] < per_frame[0]).sum()),
        "pane_transitions_improved": int((changes[1] < changes[0]).sum()),
        "gradient_p95": compare(sharpness.mean(axis=1)),
        "native_control_edges": compare(edges.mean(axis=0)),
        "per_pane_native_edges": [dict(seed=seed, **compare(pair)) for seed, pair in zip(SEEDS, edges)],
        "per_pane_integer_rms": [compare(pair) for pair in np.sqrt(np.mean(integer ** 2, axis=2)).T],
        "per_pane_brightness_rms": [compare(pair) for pair in np.sqrt(np.mean(acceleration ** 2, axis=2)).T],
        "per_pane_gradient_p95": [compare(pair) for pair in sharpness.T],
        "mean_level": compare(brightness.mean(axis=(1, 2))),
        "brightness_second_difference_rms": compare(np.sqrt(np.mean(acceleration ** 2, axis=(1, 2)))),
        "centroid_step_rms": compare(np.sqrt(step_squared.mean(axis=(1, 2)))),
        "worst_single_pane": {
            "seed": SEEDS[indices[0]],
            "to_frame": int(indices[1]) + 1 + first,
            "rms": compare(changes[:, indices[0], indices[1]]),
        },
        "maximum_tracking_step_px": float(steps.max()),
        "maximum_centroid_difference_px": float(drift.max()),
        "mean_centroid_difference_px": float(drift.mean()),
        "per_pane_rms": [dict(seed=seed, **compare(pair)) for seed, pair in zip(SEEDS, per_pane.T)],
        "per_transition_rms": per_frame.T.round(4).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--tracking", type=Path, help="Optional frozen reference clip for shared positions")
    parser.add_argument("--first", type=int, default=0, help="First zero-based frame to include in the report")
    args = parser.parse_args()
    tracking = decode(args.ffmpeg, args.tracking, args.width) if args.tracking else None
    result = report(decode(args.ffmpeg, args.control, args.width),
                    decode(args.ffmpeg, args.candidate, args.width), tracking, first=args.first)
    result["tracking"] = (args.tracking or args.control).name
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    result.pop("per_transition_rms")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
