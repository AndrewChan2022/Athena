"""Compare projected smoke shapes. The camera supplies no velocity data."""
import argparse
from pathlib import Path

import numpy as np

from tealight import decode
from tealight_transport import X0, X1, Y0, Y1, UPPER, table


def statistics(mask, target):
    shared = np.count_nonzero(mask & target)
    union = np.count_nonzero(mask | target)
    y, x = np.nonzero(mask)
    return dict(
        area=x.size,
        shared=shared,
        iou=shared / union if union else None,
        center_x=X0 + 0.5 + x.mean() if x.size else None,
        center_y=Y0 + 0.5 + y.mean() if x.size else None,
        spread_x=x.std() if x.size else None,
        spread_y=y.std() if x.size else None,
    )


def compare(movies, photographed):
    rows = []
    for frame in range(68, 96):
        index = round(frame * 30000 / (1001 * 24))
        ref = photographed[index, Y0:Y1, X0:X1, 2]
        panels = {key: movie[frame, Y0:Y1, X0:X1, 2] for key, movie in movies.items()}
        panels["camera"] = ref
        for threshold in (10, 16, 25, 40):
            for region, height in [("upper", UPPER), ("whole", Y1 - Y0)]:
                target = ref[:height] > threshold
                for name, image in panels.items():
                    mask = image[:height] > threshold
                    stats = statistics(mask, target)
                    rows.append(dict(frame=frame, source=name, threshold=threshold, region=region, **stats))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("camera", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    movies = {
        "baseline": decode(args.baseline, args.ffmpeg),
        "candidate": decode(args.movie, args.ffmpeg),
    }
    camera = decode(args.camera, args.ffmpeg, photographed=True)
    table(args.output, compare(movies, camera))


if __name__ == "__main__":
    main()
