"""Register diagnostic planes to decoded smoke and a synchronized reference."""
import argparse
from pathlib import Path

import numpy as np

from tealight import decode
from tealight_transport import UPPER, X0, X1, Y0, Y1, table


def overlap(a, b):
    """Intersection of two nonnegative distributions after unit-sum normalization."""
    if a.sum() == 0 or b.sum() == 0:
        return None
    return float(np.minimum(a / a.sum(), b / b.sum()).sum())


def centroid(a):
    total = a.sum()
    if total <= 0:
        return None
    return np.sum(a * (X0 + 0.5 + np.arange(a.shape[1]))) / total


def compare(frame, fields, rendered, camera):
    mask = camera > 16
    absent = mask & (rendered <= 16)
    result = []
    for title, region in [("window", slice(None)), ("upper", slice(UPPER))]:
        missing = absent[region]
        tau = fields["tau"][region]
        raw = fields["raw"][region]
        liquid = fields["condensed"][region]
        deposit = fields["signal"][region]
        photo = mask[region]
        simulated = rendered[region] > 16
        row = dict(frame=frame, region=title, reference=photo.sum(), visible=simulated.sum(),
                   x_raw=centroid(raw), x_condensed=centroid(liquid), x_signal=centroid(deposit),
                   x_tau=centroid(tau), x_render=centroid(simulated), x_camera=centroid(photo),
                   missed=missing.sum(), extra=(simulated & ~photo).sum(),
                   liquid_overlap=overlap(raw, liquid), extinction_overlap=overlap(deposit, tau),
                   missed_empty=(missing & (raw == 0)).sum(),
                   missed_clear=(missing & (tau == 0)).sum(),
                   tau_inside=tau[photo].sum(), total_tau=tau.sum(),
                   raw_inside=raw[photo].sum(), total_raw=raw.sum())
        for threshold in [0.001, 0.01, 0.05]:
            row[f"missed_below_{threshold}"] = (missing & (tau < threshold)).sum()
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rendered = decode(args.movie, args.ffmpeg)
    camera = decode(args.camera, args.ffmpeg, photographed=True)
    results = []
    for frame in range(68, 96):
        index = round(frame * (30000 / 1001) / 24)
        with np.load(args.fields / f"{frame:03}.npz") as fields:
            view = rendered[frame, Y0:Y1, X0:X1, 2]
            ref = camera[index, Y0:Y1, X0:X1, 2]
            results.extend(compare(frame, fields, view, ref))
    table(args.output, results)


if __name__ == "__main__":
    main()
