"""Audit tracer transfer across a fixed horizontal plane between gas snapshots."""
import argparse
from pathlib import Path

import numpy as np

from tealight_transport import rows, table


def transfer(before, after, plane):
    """Track surviving marker slots and account separately for recycled slots."""
    for samples in (before, after):
        if np.any(np.diff(samples[:, 0]) <= 0) or np.any(samples[:, 5] < 0):
            raise ValueError("Expected ordered unique marker slots and nonnegative mass")
    found = np.searchsorted(after[:, 0], before[:, 0])
    i = np.flatnonzero(found < len(after))
    j = found[i]
    age = after[j, 4] - before[i, 4]
    same = (before[i, 0] == after[j, 0]) & (abs(age - 1 / 24) < 1e-5)
    i = i[same]
    j = j[same]
    old = before[:, 5].astype(np.float64)
    new = after[:, 5].astype(np.float64)
    if np.any(old[i] != new[j]):
        raise ValueError("Mass changed on a surviving marker")
    above = before[:, 3] >= plane
    high = after[:, 3] >= plane
    up = old[i[~above[i] & high[j]]].sum()
    down = old[i[above[i] & ~high[j]]].sum()
    lost = above.copy()
    born = high.copy()
    lost[i] = False
    born[j] = False
    removed = old[lost].sum()
    added = new[born].sum()
    delta = new[high].sum() - old[above].sum()
    error = delta - (up - down + added - removed)
    if abs(error) > 1e-10 * max(old.sum(), new.sum(), 1e-30):
        raise ValueError("Upper tracer balance failed")
    return dict(plane=plane, upward=up, downward=down, entered=added, retired=removed,
                inventory=new[high].sum(), total=new.sum(), balance_error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plane", type=float, default=1.03)
    args = parser.parse_args()
    if not np.isfinite(args.plane):
        parser.error("Expected a finite height")
    frames = sorted(int(p.parent.name) for p in args.root.glob("*/markers.f32"))
    if len(frames) < 2 or np.any(np.diff(frames) != 1):
        parser.error("Need consecutive 24 fps captures")
    results = []
    previous = None
    for frame in frames:
        current = rows(args.root / f"{frame:03}", "markers", 11)
        if previous is not None:
            results.append(dict(frame=frame, **transfer(previous, current, args.plane)))
        previous = current
    table(args.output, results)


if __name__ == "__main__":
    main()
